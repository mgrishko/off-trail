"""Topologically safe smoothing (Douglas-Peucker + Amanatides-Woo supercover) and route analytics.

[RU] Безопасное сглаживание (Douglas-Peucker + Amanatides-Woo supercover) и аналитика маршрутов.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from router.cost_model import entropic_bernoulli_cost, tobler_speed_ms
from router.schemas import DIRS, CostConfig, RasterLayers, RoutingGraph, SegmentKind

_DIR_LOOKUP: dict[tuple[int, int], int] = {d: idx for idx, d in enumerate(DIRS)}


def supercover_ray_cells(
    r0: int,
    c0: int,
    r1: int,
    c1: int,
) -> list[tuple[int, int, float]]:
    """Traverse grid cells along a chord using Amanatides-Woo supercover with fractional lengths dt.

    Returns a list of (row, col, dt) tuples where sum(dt) == 1.0. When the ray passes exactly
    through a grid vertex, both orthogonally adjacent cells are emitted with dt == 0.0 to
    prevent diagonal corner-cutting.

    [RU]
    Обход ячеек отрезка алгоритмом Amanatides-Woo (supercover) с долями dt вдоль хорды.

    Возвращает список (row, col, dt), где sum(dt) == 1.0. При прохождении ровно через узел сетки
    посещаются обе смежные ортогональные ячейки (dt == 0.0), чтобы исключить диагональные утечки.
    """
    r, c = int(r0), int(c0)
    tr, tc = int(r1), int(c1)
    if r == tr and c == tc:
        return [(r, c, 1.0)]

    # Trace from cell center (c + 0.5, r + 0.5) to target center (tc + 0.5, tr + 0.5).
    # [RU] Трассируем из центра ячейки (c + 0.5, r + 0.5) в центр (tc + 0.5, tr + 0.5).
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
            # Record both orthogonal corner neighbors to prevent diagonal corner-cutting.
            # [RU] Фиксируем оба ортогональных соседа угла, чтобы исключить corner-cutting.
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
    """Return sorted keypoint indices produced by the Douglas-Peucker algorithm.

    [RU] Вернуть отсортированные индексы опорных точек алгоритма Дугласа-Пейкера.
    """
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
    """Evaluate passability and traversal cost of a simplified chord via supercover.

    [RU] Оценить проходимость и стоимость упрощённого отрезка через supercover.
    """
    cells = supercover_ray_cells(r0, c0, r1, c1)
    for cr, cc, _ in cells:
        if impassable[cr, cc]:
            return None

    chord_m = math.hypot(float(r1 - r0), float(c1 - c0)) * cell_size_m
    if chord_m <= 0.0:
        return 0.0

    # Elevation is linearly interpolated along the chord between cell centers.
    # [RU] Высота линейно интерполируется вдоль хорды между центрами ячеек.
    chord_slope = (float(dem[r1, c1]) - float(dem[r0, c0])) / chord_m
    v_ms = tobler_speed_ms(chord_slope, base_speed_ms, slope_decay, optimal_slope)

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
        t_seg = (chord_m * dt) / v_ms
        if use_entropic and apply_ml is not None and w_esa is not None and p_zherep is not None and bool(apply_ml[cr, cc]):
            total_cost += float(
                entropic_bernoulli_cost(
                    t_seg,
                    float(p_zherep[cr, cc]),
                    float(w_esa[cr, cc]),
                    float(w_zherep),
                    theta_s,
                )
            )
        else:
            total_cost += float(eta[cr, cc]) * t_seg

    return total_cost


def smooth_route_supercover(
    rows: np.ndarray,
    cols: np.ndarray,
    edge_cost: np.ndarray,
    layers: RasterLayers | Mapping[str, np.ndarray],
    graph: RoutingGraph | Mapping[str, Any],
    cfg: CostConfig | Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Safe Douglas-Peucker + supercover smoothing bounded by max_cost_increase_pct.

    [RU] Безопасное сглаживание Дугласа-Пейкера + supercover с контролем роста стоимости
    <= max_cost_increase_pct.
    """
    n = len(rows)
    if n <= 1:
        return rows.copy(), cols.copy(), 0.0

    if n == 2:
        d = (int(rows[1] - rows[0]), int(cols[1] - cols[0]))
        raw_cost = float(edge_cost[_DIR_LOOKUP[d], int(rows[0]), int(cols[0])])
        return rows.copy(), cols.copy(), raw_cost

    prefix_cost = np.zeros(n, dtype=np.float64)
    for i in range(n - 1):
        d = (int(rows[i + 1] - rows[i]), int(cols[i + 1] - cols[i]))
        prefix_cost[i + 1] = prefix_cost[i] + float(edge_cost[_DIR_LOOKUP[d], int(rows[i]), int(cols[i])])

    parsed_cfg = CostConfig.ensure(cfg)
    cell_size_m = float(graph["cell_size_m"])
    epsilon_px = parsed_cfg.smoothing.douglas_peucker_epsilon_m / cell_size_m
    max_inc_ratio = 1.0 + parsed_cfg.smoothing.max_cost_increase_pct / 100.0

    coords = np.column_stack([rows, cols]).astype(np.float64)
    cand_indices = _douglas_peucker_indices(coords, epsilon_px)

    dem = layers["dem"]
    eta = graph["eta"]
    impassable = graph["impassable"]
    water_entry_penalty = graph["water_entry_penalty"]
    base_speed_ms = parsed_cfg.tobler.base_speed_ms
    slope_decay = parsed_cfg.tobler.slope_decay
    optimal_slope = parsed_cfg.tobler.optimal_slope

    use_entropic = bool(graph.get("use_entropic", False))
    theta_per_hour = float(graph.get("theta_per_hour", 0.0)) if use_entropic else 0.0
    w_esa = graph.get("w_esa") if use_entropic else None
    apply_ml = graph.get("apply_ml") if use_entropic else None
    p_zherep = layers.get("p_zherep") if use_entropic else None
    w_zherep = float(graph.get("w_zherep", parsed_cfg.ml_zherep.w_zherep))

    # Iteratively accept simplified chords; revert to raw grid nodes on barrier hit or cost overrun.
    # [RU] Итеративно принимаем упрощённые хорды; при нарушении барьера или лимита цены
    # [RU] откатываемся к сырым узлам.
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
            accepted_indices.extend(range(i0 + 1, i1 + 1))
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
    layers: RasterLayers | Mapping[str, np.ndarray],
    cell_size_m: float = 30.0,
) -> dict[str, Any]:
    """Vectorized computation of summary route statistics and elevation profile.

    [RU] Векторизованно собрать сводную статистику маршрута и высотный профиль.
    """
    dem = layers["dem"]
    trail_or_road = layers["trail"].astype(np.bool_) | layers["road"].astype(np.bool_)
    water = layers["water"].astype(np.bool_)
    slope_max = layers["slope_max"]

    n = len(raw_rows)
    if n == 0:
        empty_f = np.empty(0, dtype=np.float64)
        empty_b = np.empty(0, dtype=np.bool_)
        return {
            "n_raw_points": 0,
            "n_smooth_points": int(len(smooth_rows)),
            "distance_km": 0.0,
            "smooth_distance_km": 0.0,
            "time_s": float(raw_cost_s),
            "smooth_time_s": float(smooth_cost_s),
            "time_min": float(raw_cost_s / 60.0),
            "smooth_time_min": float(smooth_cost_s / 60.0),
            "ascent_m": 0.0,
            "descent_m": 0.0,
            "trail_pct": 0.0,
            "water_crossings": 0,
            "max_slope_deg": 0.0,
            "dists_km_arr": empty_f,
            "elevs_m_arr": empty_f,
            "on_trail_arr": empty_b,
        }

    elevs = dem[raw_rows, raw_cols].astype(np.float64)
    on_trail = trail_or_road[raw_rows, raw_cols]
    max_slope = float(np.max(slope_max[raw_rows, raw_cols]))

    if n > 1:
        dr = np.diff(raw_rows).astype(np.float64)
        dc = np.diff(raw_cols).astype(np.float64)
        steps_m = np.hypot(dr, dc) * cell_size_m
        dists_m = np.concatenate(([0.0], np.cumsum(steps_m)))

        dh = np.diff(elevs)
        ascent_m = float(np.sum(dh[dh > 0.0]))
        descent_m = float(-np.sum(dh[dh < 0.0]))

        trail_steps = int(np.sum(on_trail[:-1] | on_trail[1:]))
        w_arr = water[raw_rows, raw_cols]
        water_crossings = int(np.sum(w_arr[1:] & (~on_trail[1:]) & (~w_arr[:-1])))
    else:
        dists_m = np.zeros(1, dtype=np.float64)
        ascent_m = 0.0
        descent_m = 0.0
        trail_steps = 0
        water_crossings = 0

    if len(smooth_rows) > 1:
        sm_steps = (
            np.hypot(
                np.diff(smooth_rows).astype(np.float64),
                np.diff(smooth_cols).astype(np.float64),
            )
            * cell_size_m
        )
        smooth_dist_m = float(np.sum(sm_steps))
    else:
        smooth_dist_m = 0.0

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


def compute_zherep_exposure(
    rows: np.ndarray,
    cols: np.ndarray,
    layers: RasterLayers | Mapping[str, np.ndarray],
    cell_size_m: float = 30.0,
    threshold: float = 0.5,
) -> tuple[float, float]:
    """Mean effective P_zherep and off-trail subalpine length (m) where P_zherep >= threshold.

    [RU] Средняя эффективная P_zherep и длина (м) участков P_zherep >= threshold
    вне троп в субальпике.
    """
    n = len(rows)
    if n == 0:
        return 0.0, 0.0

    trail_or_road = layers["trail"][rows, cols].astype(np.bool_) | layers["road"][rows, cols].astype(np.bool_)
    subalpine = layers["subalpine"][rows, cols].astype(np.bool_)
    eff_p = np.where(subalpine & (~trail_or_road), layers["p_zherep"][rows, cols].astype(np.float64), 0.0)
    mean_p = float(np.mean(eff_p))

    if n == 1:
        return mean_p, 0.0

    steps_m = np.hypot(np.diff(rows).astype(np.float64), np.diff(cols).astype(np.float64)) * cell_size_m
    p_mid = 0.5 * (eff_p[:-1] + eff_p[1:])
    zh_len_m = float(np.sum(steps_m[p_mid >= threshold]))
    return mean_p, zh_len_m


def classify_route_segments(
    rows: np.ndarray,
    cols: np.ndarray,
    layers: RasterLayers | Mapping[str, np.ndarray],
    *,
    cell_size_m: float = 30.0,
    high_unc_threshold: float = 0.15,
    steep_deg_threshold: float = 25.0,
    zherep_threshold: float = 0.5,
) -> tuple[list[SegmentKind], dict[str, float]]:
    """Classify each route step by risk priority and accumulate segment lengths (m).

    [RU] Классифицировать каждый шаг маршрута по приоритету рисков и подсчитать длины (м).
    """
    n = len(rows)
    if n <= 1:
        return [], {"zherep_p50_m": 0.0, "high_unc_m": 0.0, "steep_gt25_m": 0.0}

    trail_road = layers["trail"][rows, cols].astype(np.bool_) | layers["road"][rows, cols].astype(np.bool_)
    subalp = layers["subalpine"][rows, cols].astype(np.bool_)
    water = layers["water"][rows, cols].astype(np.bool_)
    slope_max = layers["slope_max"][rows, cols].astype(np.float64)

    eff_mask = subalp & (~trail_road)
    eff_p = np.where(eff_mask, layers["p_zherep"][rows, cols].astype(np.float64), 0.0)
    eff_u = np.where(eff_mask, layers["unc_ens"][rows, cols].astype(np.float64), 0.0)

    steps_m = np.hypot(np.diff(rows).astype(np.float64), np.diff(cols).astype(np.float64)) * cell_size_m
    is_tr = trail_road[:-1] | trail_road[1:]
    p_mid = 0.5 * (eff_p[:-1] + eff_p[1:])
    u_mid = 0.5 * (eff_u[:-1] + eff_u[1:])
    sl_mid = np.maximum(slope_max[:-1], slope_max[1:])
    is_w = (water[:-1] | water[1:]) & (~is_tr)

    summary = {
        "zherep_p50_m": float(np.sum(steps_m[p_mid >= zherep_threshold])),
        "high_unc_m": float(np.sum(steps_m[u_mid >= high_unc_threshold])),
        "steep_gt25_m": float(np.sum(steps_m[(sl_mid > steep_deg_threshold) & (~is_tr)])),
    }

    kinds: list[SegmentKind] = []
    for i in range(n - 1):
        if is_tr[i]:
            kinds.append(SegmentKind.TRAIL)
        elif p_mid[i] >= zherep_threshold:
            kinds.append(SegmentKind.ZHEREP)
        elif u_mid[i] >= high_unc_threshold:
            kinds.append(SegmentKind.HIGH_UNC)
        elif is_w[i]:
            kinds.append(SegmentKind.WATER)
        elif sl_mid[i] > steep_deg_threshold:
            kinds.append(SegmentKind.STEEP)
        else:
            kinds.append(SegmentKind.OFFTRAIL)

    return kinds, summary


def format_duration_hm(time_min: float) -> str:
    """Format duration in minutes as 'Xh YYm', carrying 60 rounded minutes into the next hour.

    [RU] Отформатировать длительность в минутах как 'Xh YYm' с переносом 60 минут в час.
    """
    hrs = int(time_min // 60)
    mins = int(round(time_min % 60))
    if mins == 60:
        hrs += 1
        mins = 0
    return f"{hrs}h {mins:02d}m"
