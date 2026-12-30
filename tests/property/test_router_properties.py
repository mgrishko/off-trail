"""Property-based tests (Hypothesis) for mathematical and topological invariants of router/.

[RU] Property-based тесты (Hypothesis) математических и топологических инвариантов router/.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from scipy.sparse.csgraph import dijkstra

from router.astar import astar_search, smooth_route_supercover, supercover_ray_cells
from router.cost_model import build_graph, load_config
from tests.conftest import CFG_PATH, build_csr_graph, make_synthetic_layers

pytestmark = pytest.mark.property

BASE_CFG = load_config(CFG_PATH)


@settings(max_examples=40, deadline=None)
@given(
    r0=st.integers(min_value=-15, max_value=15),
    c0=st.integers(min_value=-15, max_value=15),
    r1=st.integers(min_value=-15, max_value=15),
    c1=st.integers(min_value=-15, max_value=15),
)
def test_property_supercover_symmetry_and_unit_measure(r0: int, c0: int, r1: int, c1: int) -> None:
    fwd = supercover_ray_cells(r0, c0, r1, c1)
    rev = supercover_ray_cells(r1, c1, r0, c0)

    assert sum(dt for _, _, dt in fwd) == pytest.approx(1.0, abs=1e-11)
    assert all(dt >= 0.0 for _, _, dt in fwd)
    assert fwd[0][:2] == (r0, c0) and fwd[-1][:2] == (r1, c1)

    # The set of visited cells is symmetric with respect to ray direction.
    # [RU] Набор посещённых ячеек симметричен относительно направления луча
    assert {(r, c) for r, c, _ in fwd} == {(r, c) for r, c, _ in rev}


@settings(max_examples=25, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    h=st.integers(min_value=7, max_value=12),
    w=st.integers(min_value=7, max_value=12),
    mode=st.sampled_from(["tobler", "esa", "ml"]),
    theta=st.sampled_from([0.0, 2.0]),
)
def test_property_astar_matches_dijkstra_and_respects_topology(
    seed: int, h: int, w: int, mode: str, theta: float
) -> None:
    rng = np.random.default_rng(seed)
    layers = make_synthetic_layers(h=h, w=w, cfg=BASE_CFG)
    layers["dem"] = (1300.0 + rng.uniform(-80.0, 180.0, size=(h, w))).astype(np.float32)
    layers["subalpine"] = (layers["dem"] >= 1200.0).astype(np.bool_)
    layers["p_zherep"] = rng.uniform(0.0, 1.0, size=(h, w)).astype(np.float32)
    layers["cliff"] = rng.random((h, w)) < 0.14
    layers["lake"] = rng.random((h, w)) < 0.05
    layers["water"] = rng.random((h, w)) < 0.12
    layers["trail"] = rng.random((h, w)) < 0.15

    eff_theta = theta if mode == "ml" else 0.0
    g = build_graph(layers, BASE_CFG, mode=mode, theta_per_hour=eff_theta)
    ec = g["edge_cost"]
    imp = g["impassable"]
    csr = build_csr_graph(ec)

    sr, sc = int(rng.integers(0, h)), int(rng.integers(0, w))
    gr, gc = int(rng.integers(0, h)), int(rng.integers(0, w))

    cost_a, rows, cols, _ = astar_search(
        ec, sr, sc, gr, gc, float(g["cell_size_m"]), float(g["eta_min"]), float(g["max_speed_ms"])
    )
    cost_d = float(dijkstra(csr, directed=True, indices=sr * w + sc, return_predecessors=False)[gr * w + gc])

    if math.isinf(cost_d):
        assert math.isinf(cost_a)
        assert len(rows) == 0
        return

    assert abs(cost_a - cost_d) / max(cost_d, 1e-9) <= 1e-6
    assert rows[0] == sr and cols[0] == sc and rows[-1] == gr and cols[-1] == gc
    if sr == gr and sc == gc and imp[sr, sc]:
        # In graph theory dist(u, u) == 0 (0 edges); in production start/goal always go
        # through snap_to_passable.
        # [RU] В теории графов dist(u, u) == 0 (0 рёбер); в проде start/goal всегда проходят
        # [RU] через snap_to_passable
        assert cost_a == 0.0 and len(rows) == 1
        return
    assert not np.any(imp[rows, cols])

    # Enforce no diagonal corner-cutting on the raw path.
    # [RU] Запрет диагонального срезания углов на сыром пути
    for i in range(len(rows) - 1):
        dr = int(rows[i + 1] - rows[i])
        dc = int(cols[i + 1] - cols[i])
        assert abs(dr) <= 1 and abs(dc) <= 1 and (dr != 0 or dc != 0)
        if dr != 0 and dc != 0:
            r0, c0 = int(rows[i]), int(cols[i])
            assert not imp[r0 + dr, c0] and not imp[r0, c0 + dc]

    # Heuristic admissibility.
    # [RU] Допустимость эвристики
    h0 = (
        math.hypot(float(sr - gr), float(sc - gc))
        * float(g["cell_size_m"])
        * float(g["eta_min"])
        / float(g["max_speed_ms"])
    )
    assert h0 <= cost_a + 1e-5

    # Topological safety of smoothing and <= 2% cost-increase budget.
    # [RU] Топологическая безопасность сглаживания и лимит роста цены <= 2%
    sm_r, sm_c, sm_cost = smooth_route_supercover(rows, cols, ec, layers, g, BASE_CFG)
    assert not np.any(imp[sm_r, sm_c])
    for i in range(len(sm_r) - 1):
        for cr, cc, _ in supercover_ray_cells(int(sm_r[i]), int(sm_c[i]), int(sm_r[i + 1]), int(sm_c[i + 1])):
            assert not imp[cr, cc]
    assert sm_cost <= cost_a * 1.02 + 1e-5


@settings(max_examples=20, deadline=None)
@given(seed=st.integers(min_value=0, max_value=5000))
def test_property_cost_monotonicity_across_modes(seed: int) -> None:
    """Assert cost(ml, theta=2) >= cost(ml, 0) >= cost(tobler) when w_zherep >= w_esa >= eta_min.

    [RU] На любом проходимом графе с w_zherep >= w_esa >= eta_min:
    cost(ml, theta=2) >= cost(ml, 0) >= cost(tobler).
    """
    rng = np.random.default_rng(seed)
    h, w = 8, 8
    layers = make_synthetic_layers(h=h, w=w, cfg=BASE_CFG)
    layers["dem"] = (1400.0 + rng.uniform(-40.0, 40.0, size=(h, w))).astype(np.float32)
    layers["p_zherep"] = rng.uniform(0.0, 1.0, size=(h, w)).astype(np.float32)
    layers["water"] = rng.random((h, w)) < 0.1
    layers["trail"] = rng.random((h, w)) < 0.1

    g_tob = build_graph(layers, BASE_CFG, mode="tobler")
    g_ml0 = build_graph(layers, BASE_CFG, mode="ml", theta_per_hour=0.0)
    g_ml2 = build_graph(layers, BASE_CFG, mode="ml", theta_per_hour=2.0)

    c_tob, _, _, _ = astar_search(
        g_tob["edge_cost"], 0, 0, h - 1, w - 1, g_tob["cell_size_m"], g_tob["eta_min"], g_tob["max_speed_ms"]
    )
    c_ml0, _, _, _ = astar_search(
        g_ml0["edge_cost"], 0, 0, h - 1, w - 1, g_ml0["cell_size_m"], g_ml0["eta_min"], g_ml0["max_speed_ms"]
    )
    c_ml2, _, _, _ = astar_search(
        g_ml2["edge_cost"], 0, 0, h - 1, w - 1, g_ml2["cell_size_m"], g_ml2["eta_min"], g_ml2["max_speed_ms"]
    )

    assert c_ml2 >= c_ml0 - 1e-3
    assert c_ml0 >= c_tob - 1e-3
