"""Unit and regression tests for router/astar.py (Numba A*, supercover, smoothing, statistics).

[RU] Модульные и регрессионные тесты для router/astar.py (Numba A*, supercover, сглаживание, статистика).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.sparse.csgraph import dijkstra

from router.astar import (
    _douglas_peucker_indices,
    _segment_supercover_cost,
    astar_search,
    compute_route_stats,
    smooth_route_supercover,
    supercover_ray_cells,
)
from router.cost_model import DIRS, build_graph
from tests.conftest import build_csr_graph, recompute_components

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# astar_search: basic, boundary, maze, decrease-key, and unreachability cases
# [RU] astar_search: базовые, граничные, лабиринт, decrease-key, недостижимость
# ---------------------------------------------------------------------------


def test_astar_start_equals_goal(layers_factory, base_cost_config) -> None:
    layers = layers_factory(h=6, w=6)
    g = build_graph(layers, base_cost_config, mode="esa")

    cost, rows, cols, expanded = astar_search(
        g["edge_cost"], 3, 3, 3, 3, g["cell_size_m"], g["eta_min"], g["max_speed_ms"]
    )
    assert cost == pytest.approx(0.0)
    assert rows.tolist() == [3]
    assert cols.tolist() == [3]
    assert expanded == 1


def test_astar_single_step_orthogonal_and_diagonal(layers_factory, base_cost_config) -> None:
    layers = layers_factory(h=6, w=6)
    g = build_graph(layers, base_cost_config, mode="esa")
    ec = g["edge_cost"]

    c_orth, r_o, col_o, _ = astar_search(ec, 2, 2, 2, 3, g["cell_size_m"], g["eta_min"], g["max_speed_ms"])
    assert c_orth == pytest.approx(float(ec[DIRS.index((0, 1)), 2, 2]), rel=1e-6)
    assert list(zip(r_o.tolist(), col_o.tolist())) == [(2, 2), (2, 3)]

    c_diag, r_d, col_d, _ = astar_search(ec, 2, 2, 3, 3, g["cell_size_m"], g["eta_min"], g["max_speed_ms"])
    assert c_diag == pytest.approx(float(ec[DIRS.index((1, 1)), 2, 2]), rel=1e-6)
    assert list(zip(r_d.tolist(), col_d.tolist())) == [(2, 2), (3, 3)]


def test_astar_blocks_diagonal_leak_and_matches_dijkstra_in_maze(layers_factory, base_cost_config) -> None:
    layers = layers_factory(h=10, w=10)
    # Cliff wall with checkerboard corner contacts — no diagonal corner-cutting allowed.
    # [RU] Диагональная стена обрывов от (0, 5) до (5, 0) с «шахматными» стыками — утечка запрещена!
    for k in range(1, 8):
        layers["cliff"][k, 5] = True
    # Passage only at the bottom (8, 5) and (9, 5), but block the diagonal corner with another cliff.
    # [RU] Проход только внизу (8, 5) и (9, 5), но перекроем диагональный угол ещё одним обрывом
    layers["cliff"][0, 5] = True
    layers["cliff"][8, 4] = True
    layers["cliff"][9, 5] = True
    recompute_components(layers, base_cost_config)

    g = build_graph(layers, base_cost_config, mode="esa")
    ec = g["edge_cost"]
    csr = build_csr_graph(ec)

    # From (2, 2) to (2, 8): passage at (8, 5) is corner-blocked by (8, 4)+(9, 5) -> unreachable.
    # [RU] Из (2, 2) в (2, 8): проход в (8, 5) блокирован с угла (8, 4)+(9, 5) -> целиком недостижимо!
    cost_inf, r_inf, c_inf, _ = astar_search(ec, 2, 2, 2, 8, g["cell_size_m"], g["eta_min"], g["max_speed_ms"])
    d_inf = float(dijkstra(csr, directed=True, indices=2 * 10 + 2, return_predecessors=False)[2 * 10 + 8])
    assert math.isinf(cost_inf) and math.isinf(d_inf)
    assert len(r_inf) == 0 and len(c_inf) == 0

    # Unblock (9, 5) -> a bottom detour now exists and matches reference Dijkstra.
    # [RU] Открываем (9, 5) -> теперь путь существует в обход снизу и совпадает с Дейкстрой
    layers["cliff"][9, 5] = False
    g2 = build_graph(layers, base_cost_config, mode="esa")
    ec2 = g2["edge_cost"]
    csr2 = build_csr_graph(ec2)

    cost_a, rows, cols, _ = astar_search(ec2, 2, 2, 2, 8, g2["cell_size_m"], g2["eta_min"], g2["max_speed_ms"])
    cost_d = float(dijkstra(csr2, directed=True, indices=2 * 10 + 2, return_predecessors=False)[2 * 10 + 8])
    assert abs(cost_a - cost_d) / cost_d <= 1e-6
    assert not np.any(g2["impassable"][rows, cols])


def test_astar_triggers_heap_decrease_key_and_sift_operations(layers_factory, base_cost_config) -> None:
    """Test heap decrease-key when a costly direct dwarf pine (zherep) step is improved via a trail detour.

    [RU] Граф, где узел сначала попадает в кучу дорогим прямым шагом (жереп),
    а затем улучшается обходом по тропе.
    """
    layers = layers_factory(h=9, w=12, default_esa_class=30)
    # Straight line along row=4 — dense dwarf pine (zherep, w=15).
    # [RU] Прямая линия row=4 — плотный жереп (w=15)
    layers["p_zherep"][4, 2:10] = 1.0
    # Detour trail just above (row=2, w=1.0).
    # [RU] Обходная тропа чуть выше (row=2, w=1.0)
    layers["trail"][2:5, 1] = True
    layers["trail"][2, 1:11] = True
    layers["trail"][2:5, 10] = True

    g = build_graph(layers, base_cost_config, mode="ml")
    ec = g["edge_cost"]
    csr = build_csr_graph(ec)

    cost_a, rows, cols, expanded = astar_search(ec, 4, 1, 4, 10, g["cell_size_m"], g["eta_min"], g["max_speed_ms"])
    cost_d = float(dijkstra(csr, directed=True, indices=4 * 12 + 1, return_predecessors=False)[4 * 12 + 10])
    assert abs(cost_a - cost_d) / cost_d <= 1e-6
    assert expanded > 5
    # Route detours around dwarf pine (zherep) along the trail (row=2).
    # [RU] Маршрут действительно обходит жереп по тропе (row=2)
    assert 2 in rows.tolist()


def test_astar_asymmetric_slope_matches_dijkstra_both_directions(layers_factory, base_cost_config) -> None:
    layers = layers_factory(h=8, w=8)
    # Steep uniform slope rising from west to east (+4 m per cell).
    # [RU] Крутой равномерный уклон с запада на восток (+4 м на ячейку)
    for c in range(8):
        layers["dem"][:, c] = 1400.0 + 4.0 * c

    g = build_graph(layers, base_cost_config, mode="esa")
    ec = g["edge_cost"]
    csr = build_csr_graph(ec)

    c_up, _, _, _ = astar_search(ec, 4, 0, 4, 7, g["cell_size_m"], g["eta_min"], g["max_speed_ms"])
    c_dn, _, _, _ = astar_search(ec, 4, 7, 4, 0, g["cell_size_m"], g["eta_min"], g["max_speed_ms"])
    d_up = float(dijkstra(csr, directed=True, indices=4 * 8 + 0, return_predecessors=False)[4 * 8 + 7])
    d_dn = float(dijkstra(csr, directed=True, indices=4 * 8 + 7, return_predecessors=False)[4 * 8 + 0])

    assert abs(c_up - d_up) / d_up <= 1e-6
    assert abs(c_dn - d_dn) / d_dn <= 1e-6
    assert c_up > c_dn


# ---------------------------------------------------------------------------
# supercover_ray_cells (Amanatides-Woo)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "r0,c0,r1,c1",
    [
        (3, 3, 3, 3),   # degenerate | [RU] вырожденный
        (2, 1, 2, 7),   # east | [RU] восток
        (2, 7, 2, 1),   # west | [RU] запад
        (1, 4, 6, 4),   # south | [RU] юг
        (6, 4, 1, 4),   # north | [RU] север
        (0, 0, 4, 4),   # +45°
        (4, 4, 0, 0),   # -135°
        (0, 4, 4, 0),   # +135°
        (4, 0, 0, 4),   # -45°
        (0, 0, 3, 7),   # gentle slope | [RU] пологий наклон
        (7, 3, 0, 0),   # steep reverse slope | [RU] крутой обратный наклон
    ],
)
def test_supercover_ray_cells_invariants(r0: int, c0: int, r1: int, c1: int) -> None:
    cells = supercover_ray_cells(r0, c0, r1, c1)
    assert cells[0][:2] == (r0, c0)
    assert cells[-1][:2] == (r1, c1)
    dts = [dt for _, _, dt in cells]
    assert all(dt >= 0.0 for dt in dts)
    assert sum(dts) == pytest.approx(1.0, abs=1e-12)


def test_supercover_exact_diagonal_visits_both_orthogonal_corner_cells() -> None:
    """Ensure an exact diagonal ray visits both orthogonal corner neighbors (dt == 0.0).

    [RU] Точно диагональный луч обязан посещать оба ортогональных соседа каждого угла (dt == 0.0).
    """
    cells = supercover_ray_cells(0, 0, 2, 2)
    coords = [(r, c) for r, c, _ in cells]
    assert (0, 1) in coords and (1, 0) in coords
    assert (1, 2) in coords and (2, 1) in coords
    # Orthogonal corner cells have dt == 0.0.
    # [RU] Ортогональные углы имеют dt == 0.0
    zero_dt_coords = {(r, c) for r, c, dt in cells if dt == 0.0}
    assert {(0, 1), (1, 0), (1, 2), (2, 1)}.issubset(zero_dt_coords)


# ---------------------------------------------------------------------------
# _douglas_peucker_indices and smooth_route_supercover (incl. regressions B2 & B4)
# [RU] _douglas_peucker_indices и smooth_route_supercover (вкл. регрессии B2 и B4)
# ---------------------------------------------------------------------------


def test_douglas_peucker_edge_cases() -> None:
    # <= 2 points.
    # [RU] <= 2 точек
    assert _douglas_peucker_indices(np.array([[0.0, 0.0]]), 0.5) == [0]
    assert _douglas_peucker_indices(np.array([[0.0, 0.0], [1.0, 1.0]]), 0.5) == [0, 1]

    # Collinear points collapse to [0, n-1].
    # [RU] Коллинеарные точки схлопываются в [0, n-1]
    line = np.column_stack([np.arange(10, dtype=np.float64), np.zeros(10, dtype=np.float64)])
    assert _douglas_peucker_indices(line, 0.5) == [0, 9]

    # Degenerate closed segment (p0 == p1) exercises the seg_len2 <= 1e-12 branch.
    # [RU] Вырожденный замкнутый отрезок (p0 == p1) покрывает ветку seg_len2 <= 1e-12
    loop = np.array([[0.0, 0.0], [0.0, 3.0], [0.0, 0.0]], dtype=np.float64)
    assert _douglas_peucker_indices(loop, 0.5) == [0, 1, 2]


def test_regression_b2_smooth_route_two_nodes_returns_real_edge_cost(layers_factory, base_cost_config) -> None:
    """Regression B2: a 1-step route (len==2) must not zero out its cost during smoothing.

    [RU] Регрессия B2: 1-шаговый маршрут (len==2) не должен обнулять стоимость при сглаживании.
    """
    layers = layers_factory(h=6, w=6)
    g = build_graph(layers, base_cost_config, mode="esa")
    ec = g["edge_cost"]

    raw_cost, rows, cols, _ = astar_search(ec, 2, 2, 2, 3, g["cell_size_m"], g["eta_min"], g["max_speed_ms"])
    assert len(rows) == 2 and raw_cost > 0.0

    sm_r, sm_c, sm_cost = smooth_route_supercover(rows, cols, ec, layers, g, base_cost_config)
    assert sm_r.tolist() == rows.tolist()
    assert sm_c.tolist() == cols.tolist()
    assert sm_cost == pytest.approx(raw_cost, rel=1e-6)
    assert sm_cost > 0.0

    # For a 1-point route (start == goal), the cost is genuinely 0.0.
    # [RU] А для 1-точечного маршрута (start == goal) стоимость действительно 0.0
    sm_r1, sm_c1, sm_cost1 = smooth_route_supercover(
        np.array([2], dtype=np.int32), np.array([2], dtype=np.int32), ec, layers, g, base_cost_config
    )
    assert sm_r1.tolist() == [2] and sm_c1.tolist() == [2] and sm_cost1 == pytest.approx(0.0)


def test_smooth_route_simplifies_straight_line_and_blocks_cliff_and_zherep_shortcuts(
    layers_factory, base_cost_config
) -> None:
    # 1. Straight path over flat meadow simplifies to 2 points.
    # [RU] 1. Прямой путь по ровному лугу упрощается до 2 точек
    layers = layers_factory(h=10, w=12)
    g = build_graph(layers, base_cost_config, mode="esa")
    ec = g["edge_cost"]
    raw_cost, rows, cols, _ = astar_search(ec, 5, 1, 5, 10, g["cell_size_m"], g["eta_min"], g["max_speed_ms"])
    sm_r, sm_c, sm_cost = smooth_route_supercover(rows, cols, ec, layers, g, base_cost_config)
    assert len(sm_r) == 2
    assert sm_cost == pytest.approx(raw_cost, rel=1e-5)

    # 2. Cliff detour: with large epsilon DP tries to cut across the cliff,
    # but supercover reverts the segment.
    # [RU] 2. Обход обрыва: при большом epsilon DP пытается спрямить через обрыв,
    # [RU] но supercover откатывает сегмент!
    layers_cliff = layers_factory(h=10, w=12)
    layers_cliff["cliff"][5, 5] = True
    g_c = build_graph(layers_cliff, base_cost_config, mode="esa")
    raw_c, r_c, c_c, _ = astar_search(
        g_c["edge_cost"], 5, 2, 5, 8, g_c["cell_size_m"], g_c["eta_min"], g_c["max_speed_ms"]
    )
    cfg_big_eps = {**base_cost_config, "smoothing": {"douglas_peucker_epsilon_m": 200.0, "max_cost_increase_pct": 2.0}}
    sm_rc, sm_cc, sm_cost_c = smooth_route_supercover(r_c, c_c, g_c["edge_cost"], layers_cliff, g_c, cfg_big_eps)
    for i in range(len(sm_rc) - 1):
        for cr, cc, _ in supercover_ray_cells(int(sm_rc[i]), int(sm_cc[i]), int(sm_rc[i + 1]), int(sm_cc[i + 1])):
            assert not g_c["impassable"][cr, cc]
    assert sm_cost_c <= raw_c * 1.02 + 1e-6

    # 3. Dwarf pine (zherep) detour: with large epsilon DP tries to cut across zherep (w=15),
    # and the 2% cost budget rejects the chord.
    # [RU] 3. Обход жерепа: при большом epsilon DP пытается срезать через жереп (w=15),
    # [RU] бюджет 2% отклоняет хорду!
    layers_zh = layers_factory(h=10, w=12)
    layers_zh["p_zherep"][5, 5] = 1.0
    g_z = build_graph(layers_zh, base_cost_config, mode="ml")
    raw_z, r_z, c_z, _ = astar_search(
        g_z["edge_cost"], 5, 2, 5, 8, g_z["cell_size_m"], g_z["eta_min"], g_z["max_speed_ms"]
    )
    sm_rz, sm_cz, sm_cost_z = smooth_route_supercover(r_z, c_z, g_z["edge_cost"], layers_zh, g_z, cfg_big_eps)
    assert sm_cost_z <= raw_z * 1.02 + 1e-6
    assert len(sm_rz) > 2


def test_regression_b4_smooth_route_uses_entropic_cost_when_theta_positive(
    layers_factory, base_cost_config
) -> None:
    """Regression B4: with theta_per_hour > 0, smoothed cost remains entropic (c_theta >= c_0).

    [RU] Регрессия B4: при theta_per_hour > 0 сглаженная стоимость остаётся энтропийной (c_theta >= c_0).
    """
    layers = layers_factory(h=8, w=10, default_esa_class=30, p_zherep_val=0.35)
    g0 = build_graph(layers, base_cost_config, mode="ml", theta_per_hour=0.0)
    g5 = build_graph(layers, base_cost_config, mode="ml", theta_per_hour=5.0)

    raw0, r0, c0, _ = astar_search(g0["edge_cost"], 4, 1, 4, 8, g0["cell_size_m"], g0["eta_min"], g0["max_speed_ms"])
    raw5, r5, c5, _ = astar_search(g5["edge_cost"], 4, 1, 4, 8, g5["cell_size_m"], g5["eta_min"], g5["max_speed_ms"])

    _, _, sm0 = smooth_route_supercover(r0, c0, g0["edge_cost"], layers, g0, base_cost_config)
    _, _, sm5 = smooth_route_supercover(r5, c5, g5["edge_cost"], layers, g5, base_cost_config)

    assert raw5 > raw0
    assert sm5 > sm0
    assert sm5 <= raw5 * 1.02 + 1e-6


def test_segment_supercover_cost_counts_water_entry_and_degenerate_chord(layers_factory, base_cost_config) -> None:
    layers = layers_factory(h=6, w=6)
    layers["water"][2, 3] = True
    g = build_graph(layers, base_cost_config, mode="esa")

    base_v = float(base_cost_config["tobler"]["base_speed_kmh"]) / 3.6
    decay = float(base_cost_config["tobler"]["slope_decay"])
    opt = float(base_cost_config["tobler"]["optimal_slope"])

    # Degenerate chord (0 m) -> 0.0.
    # [RU] Вырожденная хорда (0 м) -> 0.0
    c_zero = _segment_supercover_cost(
        2, 2, 2, 2, layers["dem"], g["eta"], g["impassable"], g["water_entry_penalty"], 30.0, base_v, decay, opt
    )
    assert c_zero == pytest.approx(0.0)

    # Chord crossing a water cell includes water_entry_penalty.
    # [RU] Хорда через ячейку воды включает штраф water_entry_penalty
    c_with_water = _segment_supercover_cost(
        2, 1, 2, 4, layers["dem"], g["eta"], g["impassable"], g["water_entry_penalty"], 30.0, base_v, decay, opt
    )
    layers_dry = layers_factory(h=6, w=6)
    g_dry = build_graph(layers_dry, base_cost_config, mode="esa")
    c_dry = _segment_supercover_cost(
        2, 1, 2, 4, layers_dry["dem"], g_dry["eta"], g_dry["impassable"], g_dry["water_entry_penalty"], 30.0, base_v, decay, opt
    )
    assert c_with_water is not None and c_dry is not None
    assert c_with_water - c_dry == pytest.approx(float(base_cost_config["osm"]["water_crossing_penalty_s"]), rel=1e-4)


# ---------------------------------------------------------------------------
# compute_route_stats
# ---------------------------------------------------------------------------


def test_compute_route_stats_ascent_descent_water_and_single_point(layers_factory) -> None:
    layers = layers_factory(h=6, w=8, dem_val=1500.0, slope_max_val=12.0)
    # Elevation profile along row=2: 1500 -> 1520 -> 1510 -> 1540 -> 1540 -> 1535.
    # [RU] Профиль высот вдоль row=2: 1500 -> 1520 -> 1510 -> 1540 -> 1540 -> 1535
    elevs = [1500.0, 1520.0, 1510.0, 1540.0, 1540.0, 1535.0]
    for i, h_val in enumerate(elevs):
        layers["dem"][2, i] = h_val
    layers["slope_max"][2, 3] = 28.5
    layers["trail"][2, 0] = True
    layers["trail"][2, 1] = True
    # Two consecutive water cells (cols 2, 3) -> 1 ford, not 2; plus water on a bridge (col 5) -> 0 fords.
    # [RU] Две подряд ячейки воды (cols 2,3) -> 1 брод, а не 2! Плюс вода на мосту (col 5) -> 0 бродов!
    layers["water"][2, 2] = True
    layers["water"][2, 3] = True
    layers["water"][2, 5] = True
    layers["road"][2, 5] = True

    raw_r = np.full(6, 2, dtype=np.int32)
    raw_c = np.arange(6, dtype=np.int32)
    sm_r = np.array([2, 2], dtype=np.int32)
    sm_c = np.array([0, 5], dtype=np.int32)

    st = compute_route_stats(raw_r, raw_c, sm_r, sm_c, 300.0, 295.0, layers, cell_size_m=30.0)
    assert st["distance_km"] == pytest.approx(0.15)
    assert st["smooth_distance_km"] == pytest.approx(0.15)
    assert st["ascent_m"] == pytest.approx(50.0)   # +20 +30
    assert st["descent_m"] == pytest.approx(15.0)  # -10 -5
    assert st["water_crossings"] == 1
    assert st["max_slope_deg"] == pytest.approx(28.5)
    assert st["n_raw_points"] == 6 and st["n_smooth_points"] == 2

    # Degenerate 1-point route — must not raise ZeroDivisionError.
    # [RU] Вырожденный маршрут из 1 точки — без ZeroDivisionError
    st1 = compute_route_stats(
        np.array([2], dtype=np.int32),
        np.array([0], dtype=np.int32),
        np.array([2], dtype=np.int32),
        np.array([0], dtype=np.int32),
        0.0,
        0.0,
        layers,
        cell_size_m=30.0,
    )
    assert st1["distance_km"] == 0.0
    assert st1["trail_pct"] == 0.0
    assert st1["water_crossings"] == 0
