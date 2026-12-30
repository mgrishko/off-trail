"""Numba A* pathfinding kernel with an indexed binary heap.

[RU] Ядро поиска пути Numba A* с индексированной бинарной кучей.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from router.schemas import DIRS
from router.smoothing import (
    _douglas_peucker_indices,
    _segment_supercover_cost,
    compute_route_stats,
    smooth_route_supercover,
    supercover_ray_cells,
)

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

    # Reconstruct the path from goal back to start and reverse it.
    # [RU] Восстанавливаем путь от цели к старту и разворачиваем.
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
    """Find the optimal path on an 8-connected directed graph using Numba A*.

    [RU] Найти оптимальный путь на 8-связном графе с помощью Numba A*.
    """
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


__all__ = [
    "DR_ARR",
    "DC_ARR",
    "astar_search",
    "supercover_ray_cells",
    "_douglas_peucker_indices",
    "_segment_supercover_cost",
    "smooth_route_supercover",
    "compute_route_stats",
]
