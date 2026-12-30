"""Gate G2 verification (Step 3): 1,000 A* vs. SciPy Dijkstra pairs, all modes, supercover, and latency.

Evaluates p50/p95/p99 latency on `data/artifacts/layers_v0_6_s2only.npz` (NEVER reads the sealed blind
test set). Saves the report to `experiments/step3_router_g2/gate_g2_report.json`.

[RU]
Верификация Gate G2 (Шаг 3): 1000 пар A* vs SciPy Dijkstra, все режимы, supercover
и бенчмарк p50/p95/p99.

Работает на data/artifacts/layers_v0_6_s2only.npz (НЕ читает закрытый слепой тест!).
Отчёт сохраняется в experiments/step3_router_g2/gate_g2_report.json.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from router import (
    DIRS,
    astar_search,
    build_graph,
    compute_route_stats,
    compute_zherep_exposure,
    format_duration_hm,
    load_config,
    load_layers,
    smooth_route_supercover,
    snap_to_passable,
    supercover_ray_cells,
)

CFG_PATH = PROJECT_ROOT / "config" / "cost_config.yaml"
LAYERS_PATH = PROJECT_ROOT / "data" / "artifacts" / "layers_v0_6_s2only.npz"
OUT_DIR = PROJECT_ROOT / "experiments" / "step3_router_g2"
OUT_JSON = OUT_DIR / "gate_g2_report.json"

SIGNATURE_ROUTES = [
    {"id": "hoverla_petros", "label": "Hoverla → Petros", "start": (295, 469), "goal": (245, 276)},
    {"id": "hoverla_shpytsi", "label": "Hoverla → Shpytsi", "start": (295, 469), "goal": (429, 632)},
    {"id": "hoverla_pip_ivan", "label": "Hoverla → Pip Ivan", "start": (295, 469), "goal": (725, 772)},
    {"id": "breskul_turkul", "label": "Breskul → Turkul", "start": (337, 487), "goal": (434, 541)},
    {"id": "shpytsi_hutyn", "label": "Shpytsi → Hutyn Tomnatyk", "start": (429, 632), "goal": (523, 560)},
]


def build_csr_graph(edge_cost: np.ndarray) -> csr_matrix:
    _, h, w = edge_cost.shape
    n_nodes = h * w
    u_list, v_list, w_list = [], [], []
    for d_idx, (dr, dc) in enumerate(DIRS):
        layer = edge_cost[d_idx]
        rr, cc = np.nonzero(np.isfinite(layer))
        u_list.append(rr.astype(np.int64) * w + cc.astype(np.int64))
        v_list.append((rr + dr).astype(np.int64) * w + (cc + dc).astype(np.int64))
        w_list.append(layer[rr, cc].astype(np.float64))
    return csr_matrix(
        (np.concatenate(w_list), (np.concatenate(u_list), np.concatenate(v_list))),
        shape=(n_nodes, n_nodes),
        dtype=np.float64,
    )


def check_raw_invariants(
    raw_rows: np.ndarray,
    raw_cols: np.ndarray,
    impassable: np.ndarray,
    raw_cost_s: float,
    cell_size_m: float,
    eta_min: float,
    max_speed_ms: float,
) -> None:
    assert len(raw_rows) >= 1 and len(raw_rows) == len(raw_cols)
    assert not np.any(impassable[raw_rows, raw_cols]), "Raw path touches impassable cell!"
    for i in range(len(raw_rows) - 1):
        dr = int(raw_rows[i + 1] - raw_rows[i])
        dc = int(raw_cols[i + 1] - raw_cols[i])
        assert abs(dr) <= 1 and abs(dc) <= 1 and (dr != 0 or dc != 0), f"Invalid step {(dr, dc)}"
        if dr != 0 and dc != 0:
            r0, c0 = int(raw_rows[i]), int(raw_cols[i])
            assert not impassable[r0 + dr, c0] and not impassable[r0, c0 + dc], "Corner cutting!"
    h0 = math.hypot(float(raw_rows[0] - raw_rows[-1]), float(raw_cols[0] - raw_cols[-1])) * cell_size_m * eta_min / max_speed_ms
    assert h0 <= raw_cost_s + 1e-6, f"Admissibility violated: h0={h0:.6f} > cost={raw_cost_s:.6f}"


def check_supercover(
    sm_rows: np.ndarray, sm_cols: np.ndarray, impassable: np.ndarray, raw_cost_s: float, sm_cost_s: float
) -> None:
    assert not np.any(impassable[sm_rows, sm_cols]), "Smoothed path touches impassable cell!"
    for i in range(len(sm_rows) - 1):
        for cr, cc, _ in supercover_ray_cells(int(sm_rows[i]), int(sm_cols[i]), int(sm_rows[i + 1]), int(sm_cols[i + 1])):
            assert not impassable[cr, cc], f"Supercover segment hits impassable ({cr},{cc})"
    assert sm_cost_s <= raw_cost_s * 1.02 + 1e-6, f"Smoothing exceeded 2%: {sm_cost_s:.3f} > {raw_cost_s * 1.02:.3f}"


zherep_exposure = compute_zherep_exposure
fmt_hm = format_duration_hm


def main() -> None:
    t_all = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config(CFG_PATH)
    layers = load_layers(LAYERS_PATH)
    comp_id = layers["component_id"]
    h, w = comp_id.shape

    counts = np.bincount(comp_id.ravel())
    counts[0] = 0
    main_comp = int(np.argmax(counts))
    main_cells = np.argwhere(comp_id == main_comp)
    other_comps = [int(i) for i in range(1, len(counts)) if i != main_comp and counts[i] > 0]

    t_g0 = time.perf_counter()
    g_ml = build_graph(layers, cfg, mode="ml", theta_per_hour=0.0)
    g_ml_ms = (time.perf_counter() - t_g0) * 1000.0
    e_ml = g_ml["edge_cost"]
    imp = g_ml["impassable"]
    cell_size_m = float(g_ml["cell_size_m"])
    eta_min = float(g_ml["eta_min"])
    max_speed_ms = float(g_ml["max_speed_ms"])

    print(f"ML graph (8x{h}x{w}) built in {g_ml_ms:.1f} ms | main component #{main_comp}: {len(main_cells):,} nodes")

    # Warm up Numba JIT
    # [RU] Прогрев Numba JIT
    warm = astar_search(e_ml, 295, 469, 298, 472, cell_size_m, eta_min, max_speed_ms)
    assert np.isfinite(warm[0])

    # 1. Verify 1,000 random pairs (40 starts x 25 goals)
    # [RU] 1. Верификация 1000 пар (40 стартов x 25 финишей)
    print("\n=== 1. VERIFICATION OF 1,000 RANDOM PAIRS (A* vs SciPy Dijkstra, mode=ml) ===")
    rng = np.random.default_rng(42)
    pick_s = rng.choice(len(main_cells), size=40, replace=False)
    pick_g = rng.choice(len(main_cells), size=25, replace=False)
    # Ensure zero start == goal overlaps
    # [RU] Гарантируем 0 совпадений старт == финиш
    overlap = set(pick_s.tolist()).intersection(set(pick_g.tolist()))
    while overlap:
        pick_g = rng.choice(len(main_cells), size=25, replace=False)
        overlap = set(pick_s.tolist()).intersection(set(pick_g.tolist()))

    csr_ml = build_csr_graph(e_ml)
    max_rel_err_1000 = 0.0
    supercover_checked = 0
    times_1000 = []
    t_v0 = time.perf_counter()

    pair_idx = 0
    for si in pick_s:
        sr, sc = int(main_cells[si, 0]), int(main_cells[si, 1])
        u_id = sr * w + sc
        dist_row = dijkstra(csr_ml, directed=True, indices=u_id, return_predecessors=False)
        for gi in pick_g:
            gr, gc = int(main_cells[gi, 0]), int(main_cells[gi, 1])
            v_id = gr * w + gc
            t0 = time.perf_counter()
            cost_a, r_arr, c_arr, _ = astar_search(e_ml, sr, sc, gr, gc, cell_size_m, eta_min, max_speed_ms)
            times_1000.append((time.perf_counter() - t0) * 1000.0)
            cost_d = float(dist_row[v_id])
            rel_err = abs(cost_a - cost_d) / max(cost_d, 1e-9)
            max_rel_err_1000 = max(max_rel_err_1000, rel_err)
            assert rel_err <= 1e-6, f"Pair {pair_idx} mismatch: A*={cost_a}, D={cost_d}, rel={rel_err}"
            check_raw_invariants(r_arr, c_arr, imp, cost_a, cell_size_m, eta_min, max_speed_ms)
            if pair_idx % 10 == 0:
                sr_sm, sc_sm, sm_cost = smooth_route_supercover(r_arr, c_arr, e_ml, layers, g_ml, cfg)
                check_supercover(sr_sm, sc_sm, imp, cost_a, sm_cost)
                supercover_checked += 1
            pair_idx += 1

    t_v_s = time.perf_counter() - t_v0
    print(
        f"[OK] 1000/1000 pairs matched Dijkstra! max_rel_err={max_rel_err_1000:.2e} (threshold <= 1e-6) | "
        f"supercover checked: {supercover_checked}/100 (0 violations) | "
        f"median A*={np.median(times_1000):.1f} ms | total time: {t_v_s:.1f} s"
    )

    # 2. All 4 routing modes + entropic risk measure + connected-component check
    # [RU] 2. Все 4 режима + энтропийный риск + компонента связности
    print("\n=== 2. VERIFICATION OF ALL MODES (tobler, esa, ml, ml+theta=2.0) ON 20 PAIRS ===")
    mode_specs = [
        ("tobler", "tobler", 0.0),
        ("esa", "esa", 0.0),
        ("ml_theta0", "ml", 0.0),
        ("ml_theta2", "ml", 2.0),
    ]
    p20 = rng.choice(len(main_cells), size=(20, 2), replace=False)
    costs_by_mode: dict[str, list[float]] = {}
    mode_reports = {}
    for label, mode, theta in mode_specs:
        g_m = g_ml if label == "ml_theta0" else build_graph(layers, cfg, mode=mode, theta_per_hour=theta)
        e_m = g_m["edge_cost"]
        csr_m = csr_ml if label == "ml_theta0" else build_csr_graph(e_m)
        max_err = 0.0
        c_list = []
        for a_i, b_i in p20:
            sr, sc = int(main_cells[a_i, 0]), int(main_cells[a_i, 1])
            gr, gc = int(main_cells[b_i, 0]), int(main_cells[b_i, 1])
            cost_a, r_arr, c_arr, _ = astar_search(e_m, sr, sc, gr, gc, cell_size_m, eta_min, max_speed_ms)
            cost_d = float(dijkstra(csr_m, directed=True, indices=sr * w + sc, return_predecessors=False)[gr * w + gc])
            rel_err = abs(cost_a - cost_d) / max(cost_d, 1e-9)
            assert rel_err <= 1e-6, f"Mode {label} mismatch: rel_err={rel_err}"
            check_raw_invariants(r_arr, c_arr, g_m["impassable"], cost_a, cell_size_m, eta_min, max_speed_ms)
            max_err = max(max_err, rel_err)
            c_list.append(float(cost_a))
        costs_by_mode[label] = c_list
        mode_reports[label] = {"pairs": 20, "max_rel_err": float(f"{max_err:.2e}"), "mean_cost_s": round(float(np.mean(c_list)), 1)}
        print(f"  {label:<12s}: max_rel_err={max_err:.2e} | mean_cost={np.mean(c_list):.1f} s")

    # Monotonicity check: cost(ml, theta=2) >= cost(ml, theta=0) >= cost(tobler)
    # [RU] Проверка монотонности: cost(ml, theta=2) >= cost(ml, theta=0) >= cost(tobler)
    for i in range(20):
        assert costs_by_mode["ml_theta2"][i] >= costs_by_mode["ml_theta0"][i] - 1e-3, f"Entropic monotonicity fail #{i}"
        assert costs_by_mode["ml_theta0"][i] >= costs_by_mode["tobler"][i] - 1e-3, f"ML>=Tobler fail #{i}"
    print("  [OK] Monotonicity verified: cost(ml, theta=2) >= cost(ml, theta=0) >= cost(tobler) on 20/20 pairs")

    # Verify snapping to the nearest passable cell and O(1) cross-component rejection
    # [RU] Проверка snap_to_passable и O(1)-отказа между компонентами
    snap_ok = snap_to_passable(295, 469, comp_id, main_comp)
    assert snap_ok is not None and comp_id[snap_ok[0], snap_ok[1]] == main_comp
    comp_disjoint_ok = False
    if other_comps:
        oc = other_comps[0]
        o_cell = np.argwhere(comp_id == oc)[0]
        assert int(comp_id[snap_ok[0], snap_ok[1]]) != int(comp_id[o_cell[0], o_cell[1]])
        comp_disjoint_ok = True
        print(f"  [OK] O(1) disjoint component check: main #{main_comp} vs isolated #{oc} (total comps={len(counts) - 1})")

    # 3. Latency benchmark p50 / p95 / p99 across 1..35 km distance buckets (mode=ml)
    # [RU] 3. Бенчмарк латентности p50 / p95 / p99 по дистанциям 1..35 км (mode=ml)
    print("\n=== 3. A* LATENCY BENCHMARK (mode=ml, warm JIT, 25 pairs/bucket) ===")
    buckets = [(1.0, 3.0), (3.0, 7.0), (7.0, 15.0), (15.0, 25.0), (25.0, 35.0)]
    bench_rows = []
    # Fast pool of randomly sampled points
    # [RU] Быстрый пул случайных точек
    pool_idx = rng.choice(len(main_cells), size=8000, replace=False)
    pool_rc = main_cells[pool_idx]
    for lo, hi in buckets:
        found = []
        tries = 0
        while len(found) < 25 and tries < 20000:
            a, b = rng.integers(0, len(pool_rc), size=2)
            tries += 1
            if a == b:
                continue
            r0, c0 = int(pool_rc[a, 0]), int(pool_rc[a, 1])
            r1, c1 = int(pool_rc[b, 0]), int(pool_rc[b, 1])
            d_km = math.hypot(r1 - r0, c1 - c0) * cell_size_m / 1000.0
            if lo <= d_km < hi:
                found.append((r0, c0, r1, c1))
        ms_list, exp_list = [], []
        for r0, c0, r1, c1 in found:
            t0 = time.perf_counter()
            cost_a, _, _, exp_n = astar_search(e_ml, r0, c0, r1, c1, cell_size_m, eta_min, max_speed_ms)
            ms_list.append((time.perf_counter() - t0) * 1000.0)
            exp_list.append(exp_n)
            assert np.isfinite(cost_a)
        row = {
            "range_km": f"{lo:.0f}–{hi:.0f} km",
            "n_pairs": len(ms_list),
            "p50_ms": round(float(np.percentile(ms_list, 50)), 1),
            "p95_ms": round(float(np.percentile(ms_list, 95)), 1),
            "p99_ms": round(float(np.percentile(ms_list, 99)), 1),
            "med_nodes": int(np.median(exp_list)),
        }
        bench_rows.append(row)
        print(
            f"  {row['range_km']:<10s} | n={row['n_pairs']:2d} | p50={row['p50_ms']:6.1f} ms | "
            f"p95={row['p95_ms']:6.1f} ms | p99={row['p99_ms']:6.1f} ms | med_nodes={row['med_nodes']:,}"
        )

    # 4. Compare ESA vs. ML (v0.6 s2only) on 5 signature Chornohora routes
    # [RU] 4. Сравнение ESA vs ML (v0.6 s2only) на 5 знаковых маршрутах Черногоры
    print("\n=== 4. ROUTE COMPARISON: ESA vs ML (v0.6 s2only) ===")
    g_esa = build_graph(layers, cfg, mode="esa")
    e_esa = g_esa["edge_cost"]
    sig_rows = []
    for spec in SIGNATURE_ROUTES:
        s_sn = snap_to_passable(spec["start"][0], spec["start"][1], comp_id, main_comp)
        g_sn = snap_to_passable(spec["goal"][0], spec["goal"][1], comp_id, main_comp)
        assert s_sn and g_sn
        sr, sc, _ = s_sn
        gr, gc, _ = g_sn

        entry = {"id": spec["id"], "label": spec["label"]}
        for m_name, g_cur, e_cur in (("esa", g_esa, e_esa), ("ml", g_ml, e_ml)):
            t0 = time.perf_counter()
            cost_a, r_arr, c_arr, exp_n = astar_search(e_cur, sr, sc, gr, gc, cell_size_m, eta_min, max_speed_ms)
            astar_ms = (time.perf_counter() - t0) * 1000.0
            sr_sm, sc_sm, sm_cost = smooth_route_supercover(r_arr, c_arr, e_cur, layers, g_cur, cfg)
            check_supercover(sr_sm, sc_sm, g_cur["impassable"], cost_a, sm_cost)
            st = compute_route_stats(r_arr, c_arr, sr_sm, sc_sm, cost_a, sm_cost, layers, cell_size_m)
            mean_p, zh_m = zherep_exposure(r_arr, c_arr, layers, cell_size_m)
            entry[m_name] = {
                "dist_km": round(st["smooth_distance_km"], 2),
                "time_min": round(st["smooth_time_min"], 1),
                "time_str": fmt_hm(st["smooth_time_min"]),
                "trail_pct": round(st["trail_pct"], 1),
                "mean_p_zherep": round(mean_p, 4),
                "zherep_p50_m": round(zh_m, 0),
                "astar_ms": round(astar_ms, 1),
                "nodes_raw_smooth": f"{st['n_raw_points']}->{st['n_smooth_points']}",
            }
        sig_rows.append(entry)
        e_r, m_r = entry["esa"], entry["ml"]
        print(
            f"  {spec['label']:<24s} | ESA: {e_r['dist_km']:.2f} km, {e_r['time_str']}, trail={e_r['trail_pct']:.0f}%, p>=0.5: {e_r['zherep_p50_m']:.0f} m "
            f"| ML: {m_r['dist_km']:.2f} km, {m_r['time_str']}, trail={m_r['trail_pct']:.0f}%, p>=0.5: {m_r['zherep_p50_m']:.0f} m, {m_r['astar_ms']:.1f} ms"
        )

    report = {
        "status": "gate_g2_passed",
        "layers_artifact": str(LAYERS_PATH.relative_to(PROJECT_ROOT)),
        "graph_build_ml_ms": round(g_ml_ms, 1),
        "main_component": {"id": main_comp, "nodes": int(len(main_cells)), "n_components_total": int(len(counts) - 1)},
        "verify_1000_pairs": {
            "pairs_tested": 1000,
            "max_rel_err": float(f"{max_rel_err_1000:.2e}"),
            "supercover_checked": supercover_checked,
            "median_astar_ms": round(float(np.median(times_1000)), 1),
            "elapsed_sec": round(t_v_s, 1),
        },
        "modes_check_20_pairs": mode_reports,
        "entropic_monotonicity_ok": True,
        "component_disjoint_check_ok": comp_disjoint_ok,
        "latency_benchmark": bench_rows,
        "signature_routes_esa_vs_ml": sig_rows,
        "total_elapsed_sec": round(time.perf_counter() - t_all, 1),
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Gate G2 passed! Report: {OUT_JSON} (total time: {report['total_elapsed_sec']} s)")


if __name__ == "__main__":
    main()
