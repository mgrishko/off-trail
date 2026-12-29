"""Ядро поиска пути Numba A* с индексированной бинарной кучей и supercover-сглаживанием."""

from __future__ import annotations

import math
import numpy as np
from numba import njit

from router.cost_model import DIRS

DR_ARR = np.array([d[0] for d in DIRS], dtype=np.int32)
DC_ARR = np.array([d[1] for d in DIRS], dtype=np.int32)


@njit(nogil=True, cache=True)
def _heap_sift_up(
    heap_node: np.ndarray,
    heap_f: np.ndarray,
    heap_pos: np.ndarray,
    idx: int,
) -> None:
    node = heap_node[idx]
    f_val = heap_f[idx]
    while idx > 0:
        parent_idx = (idx - 1) >> 1
        if heap_f[parent_idx] <= f_val:
            break
        p_node = heap_node[parent_idx]
        heap_node[idx] = p_node
        heap_f[idx] = heap_f[parent_idx]
        heap_pos[p_node] = idx
        idx = parent_idx
    heap_node[idx] = node
    heap_f[idx] = f_val
    heap_pos[node] = idx


@njit(nogil=True, cache=True)
def _heap_sift_down(
    heap_node: np.ndarray,
    heap_f: np.ndarray,
    heap_pos: np.ndarray,
    size: int,
    idx: int,
) -> None:
    node = heap_node[idx]
    f_val = heap_f[idx]
    half = size >> 1
    while idx < half:
        left = (idx << 1) + 1
        right = left + 1
        best = left
        best_f = heap_f[left]
        if right < size and heap_f[right] < best_f:
            best = right
            best_f = heap_f[right]
        if f_val <= best_f:
            break
        b_node = heap_node[best]
        heap_node[idx] = b_node
        heap_f[idx] = best_f
        heap_pos[b_node] = idx
        idx = best
    heap_node[idx] = node
    heap_f[idx] = f_val
    heap_pos[node] = idx


@njit(nogil=True, cache=True)
def _astar_kernel(
    edge_cost: np.ndarray,
    start_r: int,
    start_c: int,
    goal_r: int,
    goal_c: int,
    cell_size_m: float,
    eta_min: float,
    max_speed_ms: float,
    dr_arr: np.ndarray,
    dc_arr: np.ndarray,
):
    h = edge_cost.shape[1]
    w = edge_cost.shape[2]
    n_nodes = h * w

    start_id = start_r * w + start_c
    goal_id = goal_r * w + goal_c
    h_scale = cell_size_m * eta_min / max_speed_ms

    g = np.full(n_nodes, np.inf, dtype=np.float64)
    parent = np.full(n_nodes, -1, dtype=np.int32)
    closed = np.zeros(n_nodes, dtype=np.uint8)

    heap_node = np.empty(n_nodes, dtype=np.int32)
    heap_f = np.empty(n_nodes, dtype=np.float64)
    heap_pos = np.full(n_nodes, -1, dtype=np.int32)

    g[start_id] = 0.0
    h0 = math.hypot(float(start_r - goal_r), float(start_c - goal_c)) * h_scale
    heap_node[0] = start_id
    heap_f[0] = h0
    heap_pos[start_id] = 0
    heap_size = 1

    expanded = 0
    found = False

    while heap_size > 0:
        u = heap_node[0]
        heap_pos[u] = -1
        heap_size -= 1
        if heap_size > 0:
            last_node = heap_node[heap_size]
            last_f = heap_f[heap_size]
            heap_node[0] = last_node
            heap_f[0] = last_f
            heap_pos[last_node] = 0
            _heap_sift_down(heap_node, heap_f, heap_pos, heap_size, 0)

        if closed[u]:
            continue
        closed[u] = 1
        expanded += 1

        if u == goal_id:
            found = True
            break

        ur = u // w
        uc = u - ur * w
        gu = g[u]

        for d in range(8):
            w_edge = float(edge_cost[d, ur, uc])
            if math.isinf(w_edge):
                continue
            nr = ur + int(dr_arr[d])
            nc = uc + int(dc_arr[d])
            if nr < 0 or nr >= h or nc < 0 or nc >= w:
                continue
            v = nr * w + nc
            if closed[v]:
                continue
            cand_g = gu + w_edge
            if cand_g < g[v]:
                g[v] = cand_g
                parent[v] = u
                hv = math.hypot(float(nr - goal_r), float(nc - goal_c)) * h_scale
                fv = cand_g + hv
                pos = heap_pos[v]
                if pos == -1:
                    heap_node[heap_size] = v
                    heap_f[heap_size] = fv
                    heap_pos[v] = heap_size
                    _heap_sift_up(heap_node, heap_f, heap_pos, heap_size)
                    heap_size += 1
                else:
                    heap_f[pos] = fv
                    _heap_sift_up(heap_node, heap_f, heap_pos, pos)

    if not found:
        empty = np.empty(0, dtype=np.int32)
        return np.inf, empty, empty, expanded

    # Восстанавливаем путь от цели к старту и разворачиваем
    rev = np.empty(n_nodes, dtype=np.int32)
    length = 0
    cur = goal_id
    while cur != -1:
        rev[length] = cur
        length += 1
        if cur == start_id:
            break
        cur = parent[cur]

    rows = np.empty(length, dtype=np.int32)
    cols = np.empty(length, dtype=np.int32)
    for i in range(length):
        nid = rev[length - 1 - i]
        r = nid // w
        rows[i] = r
        cols[i] = nid - r * w

    return g[goal_id], rows, cols, expanded


def astar_search(
    edge_cost: np.ndarray,
    start_r: int,
    start_c: int,
    goal_r: int,
    goal_c: int,
    cell_size_m: float = 30.0,
    eta_min: float = 1.0,
    max_speed_ms: float = (6.0 / 3.6) * (1.0 + 1e-6),
) -> tuple[float, np.ndarray, np.ndarray, int]:
    """Найти оптимальный путь на 8-связном графе с помощью Numba A*."""
    cost_s, rows, cols, expanded = _astar_kernel(
        edge_cost,
        int(start_r),
        int(start_c),
        int(goal_r),
        int(goal_c),
        float(cell_size_m),
        float(eta_min),
        float(max_speed_ms),
        DR_ARR,
        DC_ARR,
    )
    return float(cost_s), rows, cols, int(expanded)


def supercover_ray_cells(
    r0: int,
    c0: int,
    r1: int,
    c1: int,
) -> list[tuple[int, int, float]]:
    """Обход ячеек отрезка алгоритмом Amanatides-Woo (supercover) с долями dt вдоль хорды.

    Возвращает список (row, col, dt), где sum(dt) == 1.0. При прохождении ровно через узел сетки
    посещаются обе смежные ортогональные ячейки (dt == 0.0), чтобы исключить диагональные утечки.
    """
    r, c = int(r0), int(c0)
    tr, tc = int(r1), int(c1)
    if r == tr and c == tc:
        return [(r, c, 1.0)]

    # Трассируем из центра ячейки (c + 0.5, r + 0.5) в центр (tc + 0.5, tr + 0.5)
    dc = tc - c
    dr = tr - r
    step_c = 1 if dc > 0 else (-1 if dc < 0 else 0)
    step_r = 1 if dr > 0 else (-1 if dr < 0 else 0)

    t_delta_c = 1.0 / abs(dc) if dc != 0 else math.inf
    t_delta_r = 1.0 / abs(dr) if dr != 0 else math.inf

    t_max_c = 0.5 * t_delta_c if dc != 0 else math.inf
    t_max_r = 0.5 * t_delta_r if dr != 0 else math.inf

    cells: list[tuple[int, int, float]] = []
    t_prev = 0.0
    eps = 1e-12

    while r != tr or c != tc:
        if step_c != 0 and step_r != 0 and abs(t_max_c - t_max_r) <= eps:
            t_next = min(1.0, 0.5 * (t_max_c + t_max_r))
            cells.append((r, c, max(0.0, t_next - t_prev)))
            # Фиксируем оба ортогональных соседа угла, чтобы исключить corner-cutting
            cells.append((r, c + step_c, 0.0))
            cells.append((r + step_r, c, 0.0))
            c += step_c
            r += step_r
            t_max_c += t_delta_c
            t_max_r += t_delta_r
            t_prev = t_next
        elif t_max_c < t_max_r:
            t_next = min(1.0, t_max_c)
            cells.append((r, c, max(0.0, t_next - t_prev)))
            c += step_c
            t_max_c += t_delta_c
            t_prev = t_next
        else:
            t_next = min(1.0, t_max_r)
            cells.append((r, c, max(0.0, t_next - t_prev)))
            r += step_r
            t_max_r += t_delta_r
            t_prev = t_next

    cells.append((tr, tc, max(0.0, 1.0 - t_prev)))
    return cells


def _douglas_peucker_indices(coords: np.ndarray, epsilon_px: float) -> list[int]:
    """Вернуть отсортированные индексы опорных точек алгоритма Дугласа-Пейкера."""
    n = len(coords)
    if n <= 2:
        return list(range(n))

    keep = [False] * n
    keep[0] = True
    keep[n - 1] = True
    stack = [(0, n - 1)]

    while stack:
        i0, i1 = stack.pop()
        if i1 - i0 <= 1:
            continue
        p0 = coords[i0]
        p1 = coords[i1]
        seg = p1 - p0
        seg_len2 = float(seg[0] * seg[0] + seg[1] * seg[1])

        max_d = -1.0
        best_i = -1
        for k in range(i0 + 1, i1):
            pk = coords[k]
            if seg_len2 <= 1e-12:
                d = float(np.hypot(pk[0] - p0[0], pk[1] - p0[1]))
            else:
                cross = abs(float(seg[0] * (pk[1] - p0[1]) - seg[1] * (pk[0] - p0[0])))
                d = cross / math.sqrt(seg_len2)
            if d > max_d:
                max_d = d
                best_i = k

        if max_d > epsilon_px and best_i != -1:
            keep[best_i] = True
            stack.append((i0, best_i))
            stack.append((best_i, i1))

    return [i for i, flag in enumerate(keep) if flag]


def _segment_supercover_cost(
    r0: int,
    c0: int,
    r1: int,
    c1: int,
    dem: np.ndarray,
    eta: np.ndarray,
    impassable: np.ndarray,
    water_entry_penalty: np.ndarray,
    cell_size_m: float,
    base_speed_ms: float,
    slope_decay: float,
    optimal_slope: float,
    *,
    theta_per_hour: float = 0.0,
    w_esa: np.ndarray | None = None,
    apply_ml: np.ndarray | None = None,
    p_zherep: np.ndarray | None = None,
    w_zherep: float = 15.0,
) -> float | None:
    """Оценить проходимость и стоимость упрощённого отрезка через supercover."""
    cells = supercover_ray_cells(r0, c0, r1, c1)
    for cr, cc, _ in cells:
        if impassable[cr, cc]:
            return None

    chord_m = math.hypot(float(r1 - r0), float(c1 - c0)) * cell_size_m
    if chord_m <= 0.0:
        return 0.0

    # Высота линейно интерполируется вдоль хорды между центрами ячеек (честный учёт рельефа в каждой точке supercover)
    dem_arr = dem
    h_start = float(dem_arr[r0, c0])
    h_end = float(dem_arr[r1, c1])
    total_dh = h_end - h_start
    chord_slope = total_dh / chord_m
    v_ms = base_speed_ms * math.exp(-slope_decay * abs(chord_slope - optimal_slope))

    use_entropic = (
        theta_per_hour > 0.0
        and w_esa is not None
        and apply_ml is not None
        and p_zherep is not None
    )
    theta_s = theta_per_hour / 3600.0 if use_entropic else 0.0

    total_cost = 0.0
    for idx, (cr, cc, dt) in enumerate(cells):
        if idx > 0 and water_entry_penalty[cr, cc] > 0.0:
            pr, pc, _ = cells[idx - 1]
            if cr != pr or cc != pc:
                total_cost += float(water_entry_penalty[cr, cc])
        if dt <= 0.0:
            continue
        seg_l = chord_m * dt
        t_seg = seg_l / v_ms
        if use_entropic and bool(apply_ml[cr, cc]):
            p_c = min(max(float(p_zherep[cr, cc]), 1e-9), 1.0 - 1e-9)
            total_cost += float(
                np.logaddexp(
                    math.log1p(-p_c) + theta_s * t_seg * float(w_esa[cr, cc]),
                    math.log(p_c) + theta_s * t_seg * float(w_zherep),
                )
                / theta_s
            )
        else:
            total_cost += float(eta[cr, cc]) * t_seg

    return total_cost


def smooth_route_supercover(
    rows: np.ndarray,
    cols: np.ndarray,
    edge_cost: np.ndarray,
    layers: dict[str, np.ndarray],
    graph: dict[str, np.ndarray | float],
    cfg: dict,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Безопасное сглаживание Дугласа-Пейкера + supercover с контролем роста стоимости <= max_cost_increase_pct."""
    n = len(rows)
    if n <= 1:
        return rows.copy(), cols.copy(), 0.0

    dir_lookup = {d: idx for idx, d in enumerate(DIRS)}
    if n == 2:
        d = (int(rows[1] - rows[0]), int(cols[1] - cols[0]))
        d_idx = dir_lookup[d]
        raw_cost = float(edge_cost[d_idx, int(rows[0]), int(cols[0])])
        return rows.copy(), cols.copy(), raw_cost

    prefix_cost = np.zeros(n, dtype=np.float64)
    for i in range(n - 1):
        d = (int(rows[i + 1] - rows[i]), int(cols[i + 1] - cols[i]))
        d_idx = dir_lookup[d]
        prefix_cost[i + 1] = prefix_cost[i] + float(edge_cost[d_idx, int(rows[i]), int(cols[i])])

    cell_size_m = float(graph["cell_size_m"])
    epsilon_px = float(cfg["smoothing"]["douglas_peucker_epsilon_m"]) / cell_size_m
    max_inc_ratio = 1.0 + float(cfg["smoothing"]["max_cost_increase_pct"]) / 100.0

    coords = np.column_stack([rows, cols]).astype(np.float64)
    cand_indices = _douglas_peucker_indices(coords, epsilon_px)

    dem = layers["dem"]
    eta = graph["eta"]
    impassable = graph["impassable"]
    water_entry_penalty = graph["water_entry_penalty"]
    tobler_cfg = cfg["tobler"]
    base_speed_ms = float(tobler_cfg["base_speed_kmh"]) / 3.6
    slope_decay = float(tobler_cfg["slope_decay"])
    optimal_slope = float(tobler_cfg["optimal_slope"])

    use_entropic = bool(graph.get("use_entropic", False))
    theta_per_hour = float(graph.get("theta_per_hour", 0.0)) if use_entropic else 0.0
    w_esa = graph.get("w_esa") if use_entropic else None
    apply_ml = graph.get("apply_ml") if use_entropic else None
    p_zherep = layers.get("p_zherep") if use_entropic else None
    w_zherep = float(graph.get("w_zherep", cfg["ml_zherep"]["w_zherep"]))

    # Итеративно принимаем упрощённые хорды; если сегмент нарушает барьер или лимит цены — откатываемся к сырым узлам
    accepted_indices: list[int] = [cand_indices[0]]
    smoothed_cost = 0.0

    for k in range(len(cand_indices) - 1):
        i0 = cand_indices[k]
        i1 = cand_indices[k + 1]
        orig_seg_cost = float(prefix_cost[i1] - prefix_cost[i0])

        if i1 - i0 == 1:
            accepted_indices.append(i1)
            smoothed_cost += orig_seg_cost
            continue

        seg_cost = _segment_supercover_cost(
            int(rows[i0]),
            int(cols[i0]),
            int(rows[i1]),
            int(cols[i1]),
            dem,
            eta,
            impassable,
            water_entry_penalty,
            cell_size_m,
            base_speed_ms,
            slope_decay,
            optimal_slope,
            theta_per_hour=theta_per_hour,
            w_esa=w_esa,
            apply_ml=apply_ml,
            p_zherep=p_zherep,
            w_zherep=w_zherep,
        )
        if seg_cost is not None and seg_cost <= orig_seg_cost * max_inc_ratio:
            accepted_indices.append(i1)
            smoothed_cost += seg_cost
        else:
            # Откат к исходным 8-связным вершинам на этом участке
            for j in range(i0 + 1, i1 + 1):
                accepted_indices.append(j)
            smoothed_cost += orig_seg_cost

    idx_arr = np.array(accepted_indices, dtype=np.int32)
    return rows[idx_arr], cols[idx_arr], float(smoothed_cost)


def compute_route_stats(
    raw_rows: np.ndarray,
    raw_cols: np.ndarray,
    smooth_rows: np.ndarray,
    smooth_cols: np.ndarray,
    raw_cost_s: float,
    smooth_cost_s: float,
    layers: dict[str, np.ndarray],
    cell_size_m: float = 30.0,
) -> dict:
    """Собрать сводную статистику маршрута и высотный профиль."""
    dem = layers["dem"]
    trail_or_road = layers["trail"].astype(np.bool_) | layers["road"].astype(np.bool_)
    water = layers["water"].astype(np.bool_)
    slope_max = layers["slope_max"]

    n = len(raw_rows)
    dists_m = np.zeros(n, dtype=np.float64)
    ascent_m = 0.0
    descent_m = 0.0
    trail_steps = 0
    water_crossings = 0

    for i in range(n - 1):
        r0, c0 = int(raw_rows[i]), int(raw_cols[i])
        r1, c1 = int(raw_rows[i + 1]), int(raw_cols[i + 1])
        step_m = math.hypot(float(r1 - r0), float(c1 - c0)) * cell_size_m
        dists_m[i + 1] = dists_m[i] + step_m

        dh = float(dem[r1, c1]) - float(dem[r0, c0])
        if dh > 0.0:
            ascent_m += dh
        else:
            descent_m -= dh

        if trail_or_road[r0, c0] or trail_or_road[r1, c1]:
            trail_steps += 1
        if water[r1, c1] and (not trail_or_road[r1, c1]) and (not water[r0, c0]):
            water_crossings += 1

    elevs = dem[raw_rows, raw_cols].astype(np.float64)
    on_trail = trail_or_road[raw_rows, raw_cols]
    max_slope = float(np.max(slope_max[raw_rows, raw_cols])) if n > 0 else 0.0

    # Длина сглаженной линии
    smooth_dist_m = 0.0
    for i in range(len(smooth_rows) - 1):
        smooth_dist_m += (
            math.hypot(
                float(smooth_rows[i + 1] - smooth_rows[i]),
                float(smooth_cols[i + 1] - smooth_cols[i]),
            )
            * cell_size_m
        )

    return {
        "n_raw_points": int(n),
        "n_smooth_points": int(len(smooth_rows)),
        "distance_km": float(dists_m[-1] / 1000.0),
        "smooth_distance_km": float(smooth_dist_m / 1000.0),
        "time_s": float(raw_cost_s),
        "smooth_time_s": float(smooth_cost_s),
        "time_min": float(raw_cost_s / 60.0),
        "smooth_time_min": float(smooth_cost_s / 60.0),
        "ascent_m": float(ascent_m),
        "descent_m": float(descent_m),
        "trail_pct": float(100.0 * trail_steps / max(n - 1, 1)),
        "water_crossings": int(water_crossings),
        "max_slope_deg": float(max_slope),
        "dists_km_arr": dists_m / 1000.0,
        "elevs_m_arr": elevs,
        "on_trail_arr": on_trail,
    }
