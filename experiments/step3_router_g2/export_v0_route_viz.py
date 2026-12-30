"""Verify Numba A* against reference SciPy Dijkstra, run property tests, and export Chornohora test routes.

[RU] Верификация Numba A* эталонной Дейкстрой (scipy), property-тесты и экспорт
тестовых маршрутов Черногоры.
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
    format_duration_hm,
    load_config,
    load_layers,
    smooth_route_supercover,
    snap_to_passable,
    supercover_ray_cells,
)

CFG_PATH = PROJECT_ROOT / "config" / "cost_config.yaml"
LAYERS_PATH = PROJECT_ROOT / "data" / "artifacts" / "layers_v0_esa.npz"
VIZ_OUT_PATH = Path(
    os.environ.get(
        "ROUTE_VIZ_OUT",
        str(PROJECT_ROOT / "experiments" / "step3_router_g2" / "route_viz_data.json"),
    )
)

MAIN_PEAKS = [
    {"name": "Hoverla", "ele_m": 2061, "row": 295, "col": 469},
    {"name": "Petros", "ele_m": 2020, "row": 245, "col": 276},
    {"name": "Shpytsi", "ele_m": 1863, "row": 429, "col": 632},
    {"name": "Pip Ivan", "ele_m": 2028, "row": 725, "col": 772},
    {"name": "Brebeneskul", "ele_m": 2038, "row": 533, "col": 660},
    {"name": "Turkul", "ele_m": 1933, "row": 434, "col": 541},
    {"name": "Rebra", "ele_m": 2001, "row": 481, "col": 609},
]

TEST_ROUTES = [
    {
        "id": "hoverla_petros",
        "label": "Hoverla → Petros",
        "start": (295, 469),
        "goal": (245, 276),
    },
    {
        "id": "hoverla_shpytsi",
        "label": "Hoverla → Shpytsi",
        "start": (295, 469),
        "goal": (429, 632),
    },
    {
        "id": "hoverla_pip_ivan",
        "label": "Hoverla → Pip Ivan",
        "start": (295, 469),
        "goal": (725, 772),
    },
]


def build_csr_graph(edge_cost: np.ndarray) -> csr_matrix:
    """Build a float64 CSR transition matrix from edge_cost for reference Dijkstra verification.

    [RU] Построить разреженную матрицу переходов (float64) из edge_cost для эталонной Дейкстры.
    """
    _, h, w = edge_cost.shape
    n_nodes = h * w
    rows_list = []
    cols_list = []
    data_list = []

    for d_idx, (dr, dc) in enumerate(DIRS):
        layer = edge_cost[d_idx]
        valid = np.isfinite(layer)
        rr, cc = np.nonzero(valid)
        u = rr.astype(np.int64) * w + cc.astype(np.int64)
        v = (rr + dr).astype(np.int64) * w + (cc + dc).astype(np.int64)
        rows_list.append(u)
        cols_list.append(v)
        data_list.append(layer[rr, cc].astype(np.float64))

    row_idx = np.concatenate(rows_list)
    col_idx = np.concatenate(cols_list)
    weights = np.concatenate(data_list)
    return csr_matrix((weights, (row_idx, col_idx)), shape=(n_nodes, n_nodes), dtype=np.float64)


def check_path_properties(
    raw_rows: np.ndarray,
    raw_cols: np.ndarray,
    smooth_rows: np.ndarray,
    smooth_cols: np.ndarray,
    impassable: np.ndarray,
    raw_cost_s: float,
    smooth_cost_s: float,
    cell_size_m: float,
    eta_min: float,
    max_speed_ms: float,
) -> None:
    """Verify route invariants: no impassable cells, no diagonal corner-cutting, admissible heuristic.

    [RU] Проверить инварианты маршрута: нет inf-ячеек, нет corner-cutting, допустимая эвристика.
    """
    assert len(raw_rows) >= 1 and len(raw_rows) == len(raw_cols)
    assert not np.any(impassable[raw_rows, raw_cols]), "Raw path touches impassable cell!"
    assert not np.any(impassable[smooth_rows, smooth_cols]), "Smoothed path touches impassable cell!"

    # Verify no diagonal corner-cutting on the raw path
    # [RU] Проверка запрета диагонального срезания углов на сыром пути
    for i in range(len(raw_rows) - 1):
        dr = int(raw_rows[i + 1] - raw_rows[i])
        dc = int(raw_cols[i + 1] - raw_cols[i])
        assert abs(dr) <= 1 and abs(dc) <= 1 and (dr != 0 or dc != 0), f"Invalid step {(dr, dc)}"
        if dr != 0 and dc != 0:
            r0, c0 = int(raw_rows[i]), int(raw_cols[i])
            assert not impassable[r0 + dr, c0], "Corner cutting detected (vertical neighbor impassable)!"
            assert not impassable[r0, c0 + dc], "Corner cutting detected (horizontal neighbor impassable)!"

    # Verify supercover ray-casting for every smoothed segment
    # [RU] Проверка supercover для каждого сглаженного сегмента
    for i in range(len(smooth_rows) - 1):
        cells = supercover_ray_cells(
            int(smooth_rows[i]),
            int(smooth_cols[i]),
            int(smooth_rows[i + 1]),
            int(smooth_cols[i + 1]),
        )
        for cr, cc, _ in cells:
            assert not impassable[cr, cc], f"Smoothed supercover segment hits impassable cell ({cr}, {cc})!"

    # Admissibility check: h(start) <= C*
    # [RU] Допустимость h(start) <= C*
    h0 = (
        math.hypot(
            float(raw_rows[0] - raw_rows[-1]),
            float(raw_cols[0] - raw_cols[-1]),
        )
        * cell_size_m
        * eta_min
        / max_speed_ms
    )
    assert h0 <= raw_cost_s + 1e-6, f"Admissibility violated: h0={h0:.6f} > cost={raw_cost_s:.6f}"
    assert smooth_cost_s <= raw_cost_s * 1.02 + 1e-6, (
        f"Smoothing exceeded 2% budget: smooth={smooth_cost_s:.3f} > 1.02*raw={raw_cost_s:.3f}"
    )


def sample_profile(dists: np.ndarray, elevs: np.ndarray, on_trail: np.ndarray, target_n: int = 80) -> list[dict]:
    """Uniformly downsample the elevation profile to ~target_n points for compact UI rendering.

    [RU] Равномерно проредить профиль высот до ~target_n точек для компактного UI.
    """
    n = len(dists)
    if n <= target_n:
        idx = np.arange(n)
    else:
        idx = np.unique(np.round(np.linspace(0, n - 1, target_n)).astype(int))
    return [
        {
            "d": round(float(dists[i]), 3),
            "h": round(float(elevs[i]), 1),
            "t": int(bool(on_trail[i])),
        }
        for i in idx
    ]


def sample_polyline(rows: np.ndarray, cols: np.ndarray, trail_or_road: np.ndarray, max_pts: int = 240) -> list[list[int]]:
    """Return a downsampled [row, col, on_trail] polyline preserving key route turns.

    [RU] Вернуть прореженную полилинию [row, col, on_trail] с сохранением всех ключевых изгибов.
    """
    n = len(rows)
    if n <= max_pts:
        idx = np.arange(n)
    else:
        idx = np.unique(np.round(np.linspace(0, n - 1, max_pts)).astype(int))
    return [
        [int(rows[i]), int(cols[i]), int(bool(trail_or_road[rows[i], cols[i]]))]
        for i in idx
    ]


def main() -> None:
    cfg = load_config(CFG_PATH)
    layers = load_layers(LAYERS_PATH)
    t_graph0 = time.perf_counter()
    graph = build_graph(layers, cfg, mode="esa")
    t_graph_ms = (time.perf_counter() - t_graph0) * 1000.0

    edge_cost = graph["edge_cost"]
    impassable = graph["impassable"]
    cell_size_m = float(graph["cell_size_m"])
    eta_min = float(graph["eta_min"])
    max_speed_ms = float(graph["max_speed_ms"])
    comp_id = layers["component_id"]
    h, w = comp_id.shape

    counts = np.bincount(comp_id.ravel())
    counts[0] = 0
    main_comp = int(np.argmax(counts))
    main_cells = np.argwhere(comp_id == main_comp)

    print(f"Graph (8 x {h} x {w}) built in {t_graph_ms:.1f} ms; main 4-connected component #{main_comp}: {len(main_cells)} nodes")

    # Warm up Numba A* JIT before benchmarking
    # [RU] Прогрев JIT Numba A* перед замерами
    warm_res = astar_search(edge_cost, 295, 469, 298, 472, cell_size_m, eta_min, max_speed_ms)
    assert np.isfinite(warm_res[0])

    print("Building CSR graph for reference SciPy Dijkstra...")
    csr = build_csr_graph(edge_cost)

    # 1. Verification on 20 random pairs from the main component (various distances)
    # [RU] 1. Верификация на 20 случайных парах из основной компоненты (разные расстояния)
    rng = np.random.default_rng(42)
    pair_indices = rng.choice(len(main_cells), size=(20, 2), replace=False)
    random_max_rel_err = 0.0
    random_times_ms = []

    print("\n=== 1. VERIFICATION ON 20 RANDOM PAIRS (A* vs SciPy Dijkstra) ===")
    for i, (idx_a, idx_b) in enumerate(pair_indices, start=1):
        sr, sc = int(main_cells[idx_a, 0]), int(main_cells[idx_a, 1])
        gr, gc = int(main_cells[idx_b, 0]), int(main_cells[idx_b, 1])
        u_id = sr * w + sc
        v_id = gr * w + gc

        t0 = time.perf_counter()
        cost_a, r_arr, c_arr, exp_n = astar_search(edge_cost, sr, sc, gr, gc, cell_size_m, eta_min, max_speed_ms)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        random_times_ms.append(dt_ms)

        dist_row = dijkstra(csr, directed=True, indices=u_id, return_predecessors=False)
        cost_d = float(dist_row[v_id])
        rel_err = abs(cost_a - cost_d) / max(cost_d, 1e-9)
        random_max_rel_err = max(random_max_rel_err, rel_err)

        sr_sm, sc_sm, sm_cost = smooth_route_supercover(r_arr, c_arr, edge_cost, layers, graph, cfg)
        check_path_properties(
            r_arr, c_arr, sr_sm, sc_sm, impassable, cost_a, sm_cost, cell_size_m, eta_min, max_speed_ms
        )

        assert rel_err <= 1e-6, f"Pair {i} mismatch: A*={cost_a}, Dijkstra={cost_d}, rel_err={rel_err}"
        euclid_km = math.hypot(sr - gr, sc - gc) * cell_size_m / 1000.0
        print(
            f"  Pair {i:2d}: ({sr:3d},{sc:4d})->({gr:3d},{gc:4d}) | d_euclid={euclid_km:5.2f} km | "
            f"A*={cost_a:8.2f}s | Dijkstra={cost_d:8.2f}s | rel_err={rel_err:.2e} | {dt_ms:6.1f} ms | nodes={exp_n}"
        )

    print(f"SUMMARY 20 pairs: max_rel_err={random_max_rel_err:.2e} (threshold <= 1e-6), median_ms={np.median(random_times_ms):.1f} ms")

    # 2. Verification and data collection for 3 signature Chornohora routes
    # [RU] 2. Верификация и сбор данных для 3 знаковых маршрутов Черногоры
    print("\n=== 2. CHORNOHORA PEAK-TO-PEAK TEST ROUTES ===")
    trail_or_road = layers["trail"].astype(np.bool_) | layers["road"].astype(np.bool_)
    exported_routes = []
    peak_max_rel_err = 0.0

    for spec in TEST_ROUTES:
        s_snap = snap_to_passable(spec["start"][0], spec["start"][1], comp_id, main_comp)
        g_snap = snap_to_passable(spec["goal"][0], spec["goal"][1], comp_id, main_comp)
        assert s_snap is not None and g_snap is not None
        sr, sc, s_dist = s_snap
        gr, gc, g_dist = g_snap

        # Measure median warm-JIT runtime over 3 runs
        # [RU] Замеряем лучший/медианный тёплый прогон из 3 повторов
        run_times = []
        for _ in range(3):
            t0 = time.perf_counter()
            cost_a, r_arr, c_arr, exp_n = astar_search(edge_cost, sr, sc, gr, gc, cell_size_m, eta_min, max_speed_ms)
            run_times.append((time.perf_counter() - t0) * 1000.0)
        astar_ms = float(np.median(run_times))

        u_id = sr * w + sc
        v_id = gr * w + gc
        dist_row = dijkstra(csr, directed=True, indices=u_id, return_predecessors=False)
        cost_d = float(dist_row[v_id])
        rel_err = abs(cost_a - cost_d) / max(cost_d, 1e-9)
        peak_max_rel_err = max(peak_max_rel_err, rel_err)
        assert rel_err <= 1e-6, f"Route {spec['id']} mismatch: rel_err={rel_err}"

        sr_sm, sc_sm, sm_cost = smooth_route_supercover(r_arr, c_arr, edge_cost, layers, graph, cfg)
        check_path_properties(
            r_arr, c_arr, sr_sm, sc_sm, impassable, cost_a, sm_cost, cell_size_m, eta_min, max_speed_ms
        )

        stats = compute_route_stats(r_arr, c_arr, sr_sm, sc_sm, cost_a, sm_cost, layers, cell_size_m)
        time_str = format_duration_hm(stats["time_min"])
        print(
            f"  {spec['label']:22s} | dist={stats['distance_km']:.2f} km | time={time_str} "
            f"({stats['time_min']:.1f} min) | +{stats['ascent_m']:.0f}m / -{stats['descent_m']:.0f}m | "
            f"trail={stats['trail_pct']:.1f}% | fords={stats['water_crossings']} | "
            f"A*={astar_ms:.1f} ms | rel_err={rel_err:.2e} | nodes: {stats['n_raw_points']}->{stats['n_smooth_points']}"
        )

        exported_routes.append(
            {
                "id": spec["id"],
                "label": spec["label"],
                "start": [sr, sc],
                "goal": [gr, gc],
                "distance_km": round(stats["distance_km"], 2),
                "smooth_distance_km": round(stats["smooth_distance_km"], 2),
                "time_min": round(stats["time_min"], 1),
                "time_str": time_str,
                "ascent_m": round(stats["ascent_m"]),
                "descent_m": round(stats["descent_m"]),
                "trail_pct": round(stats["trail_pct"], 1),
                "water_crossings": stats["water_crossings"],
                "max_slope_deg": round(stats["max_slope_deg"], 1),
                "astar_ms": round(astar_ms, 1),
                "expanded_nodes": exp_n,
                "dijkstra_rel_err": float(f"{rel_err:.2e}"),
                "polyline": sample_polyline(r_arr, c_arr, trail_or_road, max_pts=260),
                "profile": sample_profile(stats["dists_km_arr"], stats["elevs_m_arr"], stats["on_trail_arr"], target_n=80),
            }
        )

    # 3. Export compact JSON payload for the interactive map
    # [RU] 3. Экспорт компактного JSON для интерактивной карты
    stride = 8
    dem = layers["dem"]
    dem_sub = np.rint(dem[::stride, ::stride]).astype(int)

    # Stride-4 mask sampling for crisp rendering of trails, rivers/lakes, and cliffs/slopes > 35°
    # [RU] Сэмплинг масок на шаге 4 для чёткой прорисовки троп, рек/озёр и обрывов/склонов > 35°
    m_stride = 4
    trail_pts = np.argwhere(trail_or_road[::m_stride, ::m_stride]) * m_stride
    water_pts = np.argwhere((layers["water"] | layers["lake"])[::m_stride, ::m_stride]) * m_stride
    # Only ~108 pixels — keep all cliff pixels without subsampling
    # [RU] Всего ~108 пикселей — оставляем все!
    cliff_pts = np.argwhere(layers["cliff"])
    steep_pts = np.argwhere((impassable & ~layers["cliff"])[::6, ::6]) * 6

    viz_payload = {
        "grid_h": h,
        "grid_w": w,
        "cell_size_m": int(cell_size_m),
        "dem_stride": stride,
        "dem_rows": int(dem_sub.shape[0]),
        "dem_cols": int(dem_sub.shape[1]),
        "dem_min": int(dem_sub.min()),
        "dem_max": int(dem_sub.max()),
        "dem": dem_sub.tolist(),
        "trails": trail_pts.tolist(),
        "water": water_pts.tolist(),
        "cliffs": cliff_pts.tolist(),
        "steep": steep_pts.tolist(),
        "peaks": MAIN_PEAKS,
        "routes": exported_routes,
        "verification": {
            "random_pairs": len(pair_indices),
            "random_max_rel_err": float(f"{random_max_rel_err:.2e}"),
            "peak_max_rel_err": float(f"{peak_max_rel_err:.2e}"),
            "cliff_on_trail_px": int((layers["cliff"] & layers["trail"]).sum()),
        },
    }

    VIZ_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(VIZ_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(viz_payload, f, ensure_ascii=False, separators=(",", ":"))
    print(f"\nExported map visualization data: {VIZ_OUT_PATH} ({VIZ_OUT_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
