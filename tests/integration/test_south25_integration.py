"""Integration & Dijkstra verification tests on the Chornohora+ south25 (1666x1133) artifact."""

from __future__ import annotations

import time

import gpxpy
import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.sparse.csgraph import dijkstra

from app.main import app
from router import (
    astar_search,
    build_graph,
    load_config,
    load_layers,
    smooth_route_supercover,
    supercover_ray_cells,
)
from tests.conftest import CFG_PATH, PROJECT_ROOT, REAL_LAYERS_V06_PATH, build_csr_graph

pytestmark = pytest.mark.integration

SOUTH25_LAYERS_V06_PATH = PROJECT_ROOT / "data" / "artifacts" / "south25" / "layers_v0_6_s2only.npz"

EXPECTED_LAYER_KEYS = {
    "dem",
    "slope_max",
    "p_zherep",
    "unc_ens",
    "clear_obs",
    "esa_frac",
    "esa_classes",
    "trail",
    "road",
    "water",
    "major_river",
    "lake",
    "cliff",
    "protected",
    "subalpine",
    "component_id",
    "affine",
    "crs",
}


@pytest.fixture(scope="module")
def south25_layers() -> dict[str, np.ndarray]:
    if not SOUTH25_LAYERS_V06_PATH.exists():
        pytest.skip(f"South25 artifact not present: {SOUTH25_LAYERS_V06_PATH}")
    return load_layers(SOUTH25_LAYERS_V06_PATH)


def test_south25_artifact_schema_and_north_consistency(south25_layers) -> None:
    layers = south25_layers
    assert set(layers.keys()) == EXPECTED_LAYER_KEYS
    assert layers["dem"].shape == (1666, 1133)
    assert str(layers["crs"]) == "EPSG:32635"
    assert np.allclose(layers["affine"], [30.0, 0.0, 300000.0, 0.0, -30.0, 5346000.0])

    for k in ("dem", "slope_max", "p_zherep", "unc_ens", "clear_obs", "esa_frac"):
        assert not np.isnan(layers[k]).any(), f"NaN in {k}"

    assert float(layers["p_zherep"].min()) >= 0.0
    assert float(layers["p_zherep"].max()) <= 1.0
    assert float(layers["unc_ens"].min()) >= 0.0
    assert np.all(layers["p_zherep"][~layers["subalpine"].astype(np.bool_)] == 0.0)

    frac_sum = layers["esa_frac"].sum(axis=0)
    assert float(frac_sum.min()) >= 0.99
    assert float(frac_sum.max()) <= 1.01

    if REAL_LAYERS_V06_PATH.exists():
        base = load_layers(REAL_LAYERS_V06_PATH)
        assert np.allclose(layers["dem"][:833], base["dem"], atol=1e-4)
        assert np.allclose(layers["esa_frac"][:, :833, :], base["esa_frac"], atol=1e-4)


def test_south25_fastapi_default_app_and_cross_massif_routes(south25_layers) -> None:
    with TestClient(app) as client:
        r_h = client.get("/health")
        assert r_h.status_code == 200
        assert r_h.json()["status"] == "ok"
        assert r_h.json()["grid"] == [1666, 1133]

        r_m = client.get("/meta")
        assert r_m.status_code == 200
        meta = r_m.json()
        assert len(meta["presets"]) == 8
        assert "p_zherep" in meta["overlays"] and "unc_ens" in meta["overlays"]

        for ov in meta["overlays"].values():
            r_ov = client.get(ov["url"])
            assert r_ov.status_code == 200 and r_ov.headers["content-type"] == "image/png"

        for pid in ("pip_ivan_marmarosy", "stih_farcau", "pip_ivan_chyvchyn"):
            preset = next(p for p in meta["presets"] if p["id"] == pid)
            rr = client.post("/route", json={"start": preset["start"], "goal": preset["goal"], "mode": "both"})
            assert rr.status_code == 200
            d = rr.json()
            assert d["reachable"] is True
            assert d["ml"]["stats"]["smooth_distance_km"] > 5.0

            if pid == "stih_farcau":
                smooth = next(f for f in d["ml"]["geojson"]["features"] if f["properties"]["kind"] == "route_smooth")
                rg = client.post("/gpx", json={"name": "stih_farcau", "coordinates": smooth["geometry"]["coordinates"]})
                assert rg.status_code == 200
                parsed = gpxpy.parse(rg.text)
                assert len(parsed.tracks[0].segments[0].points) == len(smooth["geometry"]["coordinates"])


def test_south25_dijkstra_200_pairs_and_latency_sla(south25_layers) -> None:
    cfg = load_config(CFG_PATH)
    layers = south25_layers
    comp_id = layers["component_id"]
    h, w = comp_id.shape

    counts = np.bincount(comp_id.ravel())
    counts[0] = 0
    main_comp = int(np.argmax(counts))
    main_cells = np.argwhere(comp_id == main_comp)
    north_cells = main_cells[main_cells[:, 0] < 833]
    south_cells = main_cells[main_cells[:, 0] >= 833]

    g_ml = build_graph(layers, cfg, mode="ml", theta_per_hour=0.0)
    e_ml = g_ml["edge_cost"]
    imp = g_ml["impassable"]
    cell_size_m = float(g_ml["cell_size_m"])
    eta_min = float(g_ml["eta_min"])
    max_speed_ms = float(g_ml["max_speed_ms"])

    warm = astar_search(e_ml, 725, 772, 730, 775, cell_size_m, eta_min, max_speed_ms)
    assert np.isfinite(warm[0])

    rng = np.random.default_rng(123)
    # 10 sources (5 north, 5 south) x 20 goals (10 north, 10 south) = 200 pairs incl. cross-half routes
    src_cells = np.vstack([
        north_cells[rng.choice(len(north_cells), size=5, replace=False)],
        south_cells[rng.choice(len(south_cells), size=5, replace=False)],
    ])
    dst_cells = np.vstack([
        north_cells[rng.choice(len(north_cells), size=10, replace=False)],
        south_cells[rng.choice(len(south_cells), size=10, replace=False)],
    ])

    csr_ml = build_csr_graph(e_ml)
    times_ms: list[float] = []
    pair_idx = 0
    for sr, sc in src_cells:
        sr_i, sc_i = int(sr), int(sc)
        dist_row = dijkstra(csr_ml, directed=True, indices=sr_i * w + sc_i, return_predecessors=False)
        for gr, gc in dst_cells:
            gr_i, gc_i = int(gr), int(gc)
            t0 = time.perf_counter()
            cost_a, r_arr, c_arr, _ = astar_search(e_ml, sr_i, sc_i, gr_i, gc_i, cell_size_m, eta_min, max_speed_ms)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

            cost_d = float(dist_row[gr_i * w + gc_i])
            rel_err = abs(cost_a - cost_d) / max(cost_d, 1e-9)
            assert rel_err <= 1e-6, f"Pair {pair_idx} mismatch: rel_err={rel_err}"
            assert not np.any(imp[r_arr, c_arr])

            if pair_idx % 5 == 0:
                sm_r, sm_c, sm_cost = smooth_route_supercover(r_arr, c_arr, e_ml, layers, g_ml, cfg)
                assert not np.any(imp[sm_r, sm_c])
                for i in range(len(sm_r) - 1):
                    for cr, cc, _ in supercover_ray_cells(int(sm_r[i]), int(sm_c[i]), int(sm_r[i + 1]), int(sm_c[i + 1])):
                        assert not imp[cr, cc]
                assert sm_cost <= cost_a * 1.02 + 1e-5
            pair_idx += 1

    assert float(np.percentile(times_ms, 95)) <= 2000.0
