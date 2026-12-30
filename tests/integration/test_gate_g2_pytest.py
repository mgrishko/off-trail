"""Gate G2 verification in pytest (@pytest.mark.slow): 1000 pairs vs SciPy Dijkstra and SLA.

[RU] Gate G2 верификация в формате pytest (@pytest.mark.slow): 1000 пар vs SciPy Dijkstra и SLA.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest
from scipy.sparse.csgraph import dijkstra

from router import astar_search, build_graph, load_config, smooth_route_supercover, supercover_ray_cells
from tests.conftest import CFG_PATH, build_csr_graph

pytestmark = [pytest.mark.slow, pytest.mark.integration]


def test_gate_g2_1000_pairs_dijkstra_and_modes(real_layers_v06) -> None:
    """SPEC_v3 §5.2 Gate G2: 1000 random pairs (rel_err <= 1e-6), 4 modes, supercover, and p95 <= 2000 ms SLA.

    [RU] SPEC_v3 §5.2 Gate G2: 1000 случайных пар (rel_err <= 1e-6), 4 режима,
    supercover и SLA p95 <= 2000 мс.
    """
    cfg = load_config(CFG_PATH)
    layers = real_layers_v06
    comp_id = layers["component_id"]
    h, w = comp_id.shape

    counts = np.bincount(comp_id.ravel())
    counts[0] = 0
    main_comp = int(np.argmax(counts))
    main_cells = np.argwhere(comp_id == main_comp)

    g_ml = build_graph(layers, cfg, mode="ml", theta_per_hour=0.0)
    e_ml = g_ml["edge_cost"]
    imp = g_ml["impassable"]
    cell_size_m = float(g_ml["cell_size_m"])
    eta_min = float(g_ml["eta_min"])
    max_speed_ms = float(g_ml["max_speed_ms"])

    # Warm up JIT.
    # [RU] Прогрев JIT
    warm = astar_search(e_ml, 295, 469, 298, 472, cell_size_m, eta_min, max_speed_ms)
    assert np.isfinite(warm[0])

    rng = np.random.default_rng(42)
    pick_s = rng.choice(len(main_cells), size=40, replace=False)
    pick_g = rng.choice(len(main_cells), size=25, replace=False)
    while set(pick_s.tolist()).intersection(set(pick_g.tolist())):
        pick_g = rng.choice(len(main_cells), size=25, replace=False)

    csr_ml = build_csr_graph(e_ml)
    times_ms = []
    pair_idx = 0
    for si in pick_s:
        sr, sc = int(main_cells[si, 0]), int(main_cells[si, 1])
        dist_row = dijkstra(csr_ml, directed=True, indices=sr * w + sc, return_predecessors=False)
        for gi in pick_g:
            gr, gc = int(main_cells[gi, 0]), int(main_cells[gi, 1])
            t0 = time.perf_counter()
            cost_a, r_arr, c_arr, _ = astar_search(e_ml, sr, sc, gr, gc, cell_size_m, eta_min, max_speed_ms)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

            cost_d = float(dist_row[gr * w + gc])
            rel_err = abs(cost_a - cost_d) / max(cost_d, 1e-9)
            assert rel_err <= 1e-6, f"Pair {pair_idx} mismatch: rel_err={rel_err}"
            assert not np.any(imp[r_arr, c_arr])

            if pair_idx % 10 == 0:
                sm_r, sm_c, sm_cost = smooth_route_supercover(r_arr, c_arr, e_ml, layers, g_ml, cfg)
                assert not np.any(imp[sm_r, sm_c])
                for i in range(len(sm_r) - 1):
                    for cr, cc, _ in supercover_ray_cells(int(sm_r[i]), int(sm_c[i]), int(sm_r[i + 1]), int(sm_c[i + 1])):
                        assert not imp[cr, cc]
                assert sm_cost <= cost_a * 1.02 + 1e-5
            pair_idx += 1

    # Latency SLA check across 1000 pairs (SPEC_v3 §5.2 target: <= 500–2000 ms).
    # [RU] SLA контроль задержки на 1000 парах (SPEC_v3 §5.2: ориентир <= 500–2000 мс)
    assert float(np.percentile(times_ms, 95)) <= 2000.0

    # Verify all 4 routing modes and cost monotonicity across 20 pairs.
    # [RU] Проверка всех 4 режимов и монотонности на 20 парах
    p20 = rng.choice(len(main_cells), size=(20, 2), replace=False)
    costs_by_mode: dict[str, list[float]] = {}
    for label, mode, theta in (
        ("tobler", "tobler", 0.0),
        ("esa", "esa", 0.0),
        ("ml0", "ml", 0.0),
        ("ml2", "ml", 2.0),
    ):
        gm = g_ml if label == "ml0" else build_graph(layers, cfg, mode=mode, theta_per_hour=theta)
        em = gm["edge_cost"]
        csrm = csr_ml if label == "ml0" else build_csr_graph(em)
        c_list = []
        for a_i, b_i in p20:
            sr, sc = int(main_cells[a_i, 0]), int(main_cells[a_i, 1])
            gr, gc = int(main_cells[b_i, 0]), int(main_cells[b_i, 1])
            ca, _, _, _ = astar_search(em, sr, sc, gr, gc, cell_size_m, eta_min, max_speed_ms)
            cd = float(dijkstra(csrm, directed=True, indices=sr * w + sc, return_predecessors=False)[gr * w + gc])
            assert abs(ca - cd) / max(cd, 1e-9) <= 1e-6
            c_list.append(ca)
        costs_by_mode[label] = c_list

    for i in range(20):
        assert costs_by_mode["ml2"][i] >= costs_by_mode["ml0"][i] - 1e-3
        assert costs_by_mode["ml0"][i] >= costs_by_mode["tobler"][i] - 1e-3
