"""Integration and golden characterization tests on the real layers_v0_6_s2only.npz artifact.

[RU] Интеграционные и golden characterization-тесты на реальном артефакте layers_v0_6_s2only.npz.
"""

from __future__ import annotations

import json
import math

import gpxpy
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.settings import AppSettings
from router import (
    astar_search,
    build_graph,
    compute_route_stats,
    load_config,
    smooth_route_supercover,
    snap_to_passable,
    supercover_ray_cells,
)
from tests.conftest import CFG_PATH, PROJECT_ROOT, REAL_LAYERS_V06_PATH

pytestmark = pytest.mark.integration

GATE_G2_REPORT = PROJECT_ROOT / "experiments" / "step3_router_g2" / "gate_g2_report.json"

SIGNATURE_ROUTES = {
    "hoverla_petros": ((295, 469), (245, 276)),
    "hoverla_shpytsi": ((295, 469), (429, 632)),
    "hoverla_pip_ivan": ((295, 469), (725, 772)),
    "breskul_turkul": ((337, 487), (434, 541)),
    "shpytsi_hutyn": ((429, 632), (523, 560)),
}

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


def _zherep_p50_len_m(rows: np.ndarray, cols: np.ndarray, layers: dict[str, np.ndarray], cell_size_m: float) -> float:
    p_z = layers["p_zherep"]
    tr = layers["trail"].astype(np.bool_) | layers["road"].astype(np.bool_)
    sub = layers["subalpine"].astype(np.bool_)
    eff_p = np.where(sub & (~tr), p_z, 0.0)
    total = 0.0
    for i in range(len(rows) - 1):
        r0, c0 = int(rows[i]), int(cols[i])
        r1, c1 = int(rows[i + 1]), int(cols[i + 1])
        if 0.5 * (eff_p[r0, c0] + eff_p[r1, c1]) >= 0.5:
            total += math.hypot(float(r1 - r0), float(c1 - c0)) * cell_size_m
    return total


def test_real_artifact_v06_schema_and_invariants(real_layers_v06) -> None:
    """Verify the layers_v0_6_s2only.npz raster primitive contract (SPEC_v3 §3, §6).

    [RU] Контракт примитивов layers_v0_6_s2only.npz (SPEC_v3 §3, §6).
    """
    layers = real_layers_v06
    assert set(layers.keys()) == EXPECTED_LAYER_KEYS
    assert layers["dem"].shape == (833, 1133)
    assert str(layers["crs"]) == "EPSG:32635"
    assert np.allclose(layers["affine"], [30.0, 0.0, 300000.0, 0.0, -30.0, 5346000.0])

    for k in ("dem", "slope_max", "p_zherep", "unc_ens", "clear_obs", "esa_frac"):
        assert not np.isnan(layers[k]).any(), f"NaN in {k}"

    assert float(layers["p_zherep"].min()) >= 0.0
    assert float(layers["p_zherep"].max()) <= 1.0
    assert float(layers["unc_ens"].min()) >= 0.0
    # Outside the subalpine belt, p_zherep must be 0.
    # [RU] Вне субальпийского пояса p_zherep == 0
    assert np.all(layers["p_zherep"][~layers["subalpine"].astype(np.bool_)] == 0.0)

    # ESA land-cover class fractions sum to approximately 1.0 across the grid.
    # [RU] Сумма долей ESA ≈ 1.0 по всей сетке
    frac_sum = layers["esa_frac"].sum(axis=0)
    assert float(frac_sum.min()) >= 0.99
    assert float(frac_sum.max()) <= 1.01


def test_golden_signature_routes_match_gate_g2_baseline(real_layers_v06) -> None:
    """Golden characterization test: 5 signature Chornohora routes must match gate_g2_report.json.

    [RU] Golden characterization test: 5 знаковых маршрутов Черногоры
    обязаны совпадать с gate_g2_report.json.
    """
    if not GATE_G2_REPORT.exists():
        pytest.skip(f"Gate G2 report missing: {GATE_G2_REPORT}")

    baseline = json.loads(GATE_G2_REPORT.read_text(encoding="utf-8"))
    cfg = load_config(CFG_PATH)
    layers = real_layers_v06
    comp_id = layers["component_id"]
    counts = np.bincount(comp_id.ravel())
    counts[0] = 0
    main_comp = int(np.argmax(counts))

    graphs = {
        "esa": build_graph(layers, cfg, mode="esa"),
        "ml": build_graph(layers, cfg, mode="ml", theta_per_hour=0.0),
    }

    for entry in baseline["signature_routes_esa_vs_ml"]:
        rid = entry["id"]
        start_rc, goal_rc = SIGNATURE_ROUTES[rid]
        s_sn = snap_to_passable(start_rc[0], start_rc[1], comp_id, main_comp)
        g_sn = snap_to_passable(goal_rc[0], goal_rc[1], comp_id, main_comp)
        assert s_sn and g_sn
        sr, sc, _ = s_sn
        gr, gc, _ = g_sn

        for mode in ("esa", "ml"):
            g = graphs[mode]
            cost_a, r_arr, c_arr, _ = astar_search(
                g["edge_cost"], sr, sc, gr, gc, float(g["cell_size_m"]), float(g["eta_min"]), float(g["max_speed_ms"])
            )
            sm_r, sm_c, sm_cost = smooth_route_supercover(r_arr, c_arr, g["edge_cost"], layers, g, cfg)
            # No supercover ray cell may touch an impassable barrier.
            # [RU] Ни одна ячейка supercover не касается барьеров
            for i in range(len(sm_r) - 1):
                for cr, cc, _ in supercover_ray_cells(int(sm_r[i]), int(sm_c[i]), int(sm_r[i + 1]), int(sm_c[i + 1])):
                    assert not g["impassable"][cr, cc]
            assert sm_cost <= cost_a * 1.02 + 1e-5

            st = compute_route_stats(r_arr, c_arr, sm_r, sm_c, cost_a, sm_cost, layers, float(g["cell_size_m"]))
            zh_m = _zherep_p50_len_m(r_arr, c_arr, layers, float(g["cell_size_m"]))
            exp = entry[mode]

            assert round(st["smooth_distance_km"], 2) == pytest.approx(exp["dist_km"], abs=0.01)
            assert round(st["smooth_time_min"], 1) == pytest.approx(exp["time_min"], abs=0.1)
            assert round(st["trail_pct"], 1) == pytest.approx(exp["trail_pct"], abs=0.1)
            assert round(zh_m, 0) == pytest.approx(exp["zherep_p50_m"], abs=1.0)


def test_real_fastapi_end_to_end() -> None:
    """Full FastAPI E2E test on the real layers_v0_6_s2only.npz (migrated from test_app_api.py to pytest).

    [RU] Полный E2E тест FastAPI на реальном layers_v0_6_s2only.npz (перенос test_app_api.py в pytest).
    """
    if not REAL_LAYERS_V06_PATH.exists():
        pytest.skip(f"Real artifact not present: {REAL_LAYERS_V06_PATH}")

    ch_app = create_app(AppSettings(artifacts_dir=PROJECT_ROOT / "data" / "artifacts"))
    with TestClient(ch_app) as client:
        r_idx = client.get("/")
        assert r_idx.status_code == 200 and ("leaflet" in r_idx.text.lower())

        r_h = client.get("/health")
        assert r_h.status_code == 200
        assert r_h.json()["status"] == "ok" and r_h.json()["grid"] == [833, 1133]

        r_m = client.get("/meta")
        assert r_m.status_code == 200
        meta = r_m.json()
        assert len(meta["presets"]) == 5
        assert "p_zherep" in meta["overlays"] and "unc_ens" in meta["overlays"]
        assert meta["test_evaluated"] is False

        # Both PNG map overlays are served.
        # [RU] Оба PNG-оверлея доступны
        for ov in meta["overlays"].values():
            r_ov = client.get(ov["url"])
            assert r_ov.status_code == 200 and r_ov.headers["content-type"] == "image/png"

        # Verify signature routes comparing ESA vs ML modes.
        # [RU] Проверка знаковых маршрутов ESA vs ML
        for pid in ("shpytsi_hutyn", "breskul_turkul"):
            preset = next(p for p in meta["presets"] if p["id"] == pid)
            rr = client.post("/route", json={"start": preset["start"], "goal": preset["goal"], "mode": "both"})
            assert rr.status_code == 200
            d = rr.json()
            assert d["reachable"] is True
            assert d["ml"]["flags"]["zherep_p50_m"] <= d["esa"]["flags"]["zherep_p50_m"]
            assert d["comparison"]["zherep_avoided_m"] >= 0

            if pid == "shpytsi_hutyn":
                smooth = next(f for f in d["ml"]["geojson"]["features"] if f["properties"]["kind"] == "route_smooth")
                rg = client.post("/gpx", json={"name": "shpytsi_hutyn", "coordinates": smooth["geometry"]["coordinates"]})
                assert rg.status_code == 200
                parsed = gpxpy.parse(rg.text)
                assert len(parsed.tracks[0].segments[0].points) == len(smooth["geometry"]["coordinates"])

        # Out-of-grid coordinates -> HTTP 400.
        # [RU] Вне сетки -> 400
        assert client.post("/route", json={"start": [50.45, 30.52], "goal": [48.16, 24.50], "mode": "ml"}).status_code == 400
        assert client.get("/overlays/../manifest_v0_6_s2only.json").status_code in (400, 404)
        assert client.get("/overlays/nonexistent.png").status_code == 404
