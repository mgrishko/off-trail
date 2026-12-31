"""Unit, contract, and security tests for the FastAPI service app/main.py on synthetic RouterState.

[RU] Модульные, контрактные и security-тесты FastAPI-сервиса app/main.py на синтетическом RouterState.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import gpxpy
import numpy as np
import pytest

import app.main as app_main
from app.service import RoutingService, resolve_artifacts
from app.settings import AppSettings
from tests.conftest import CFG_PATH, TINY_PNG_BYTES, make_synthetic_layers, recompute_components

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Helper functions and RouterState lifecycle
# [RU] Вспомогательные функции и RouterState lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "minutes,expected",
    [
        (0.0, "0h 00m"),
        (5.4, "0h 05m"),
        (59.6, "1h 00m"),  # carry 60 minutes into the next hour | [RU] перенос 60 минут в следующий час
        (60.0, "1h 00m"),
        (125.4, "2h 05m"),
    ],
)
def test_fmt_hm_formatting(minutes: float, expected: str) -> None:
    assert app_main._fmt_hm(minutes) == expected


def test_resolve_artifacts_priority_and_missing_raises(tmp_path: Path) -> None:
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir()
    settings = AppSettings(artifacts_dir=art_dir, cost_config_path=CFG_PATH, layers_path=None)

    # 1. Missing layers file -> RuntimeError when loading RoutingService.
    # [RU] 1. Отсутствие файла -> RuntimeError при загрузке RoutingService
    with pytest.raises(RuntimeError, match="Layers artifact not found"):
        RoutingService.from_settings(settings)

    # 2. Fallback to layers_v0_6_s2only.npz.
    # [RU] 2. Fallback на layers_v0_6_s2only.npz
    (art_dir / "layers_v0_6_s2only.npz").write_bytes(b"")
    (art_dir / "manifest_v0_6_s2only.json").write_text("{}", encoding="utf-8")
    (art_dir / "overlays_v0_6_bounds.json").write_text("{}", encoding="utf-8")
    lp, mp, op = resolve_artifacts(settings)
    assert lp.name == "layers_v0_6_s2only.npz"
    assert mp is not None and mp.name == "manifest_v0_6_s2only.json"
    assert op is not None and op.name == "overlays_v0_6_bounds.json"

    # 3. Priority for layers_v1.npz + manifest.json + overlays_v1_bounds.json.
    # [RU] 3. Приоритет layers_v1.npz + manifest.json + overlays_v1_bounds.json
    (art_dir / "layers_v1.npz").write_bytes(b"")
    (art_dir / "manifest.json").write_text("{}", encoding="utf-8")
    (art_dir / "overlays_v1_bounds.json").write_text("{}", encoding="utf-8")
    lp, mp, op = resolve_artifacts(settings)
    assert lp.name == "layers_v1.npz"
    assert mp is not None and mp.name == "manifest.json"
    assert op is not None and op.name == "overlays_v1_bounds.json"

    # 4. LAYERS_PATH override must not pick up an unrelated manifest_v0_6_s2only.json or overlays.
    # [RU] 4. Переопределение через LAYERS_PATH: не подменяет чужой manifest_v0_6_s2only.json / overlays!
    custom = tmp_path / "custom.npz"
    custom.write_bytes(b"")
    lp, mp, op = resolve_artifacts(AppSettings(artifacts_dir=art_dir, cost_config_path=CFG_PATH, layers_path=custom))
    assert lp == custom
    assert mp is None
    assert op is None

    # 5. Custom LAYERS_PATH with a matching manifest_<tag>.json resolves its own manifest.
    # [RU] 5. Кастомный LAYERS_PATH с совпадающим manifest_<tag>.json корректно находит свой манифест
    custom_v2 = art_dir / "layers_v2_exp.npz"
    custom_v2.write_bytes(b"")
    (art_dir / "manifest_v2_exp.json").write_text("{}", encoding="utf-8")
    lp, mp, op = resolve_artifacts(AppSettings(artifacts_dir=art_dir, cost_config_path=CFG_PATH, layers_path=custom_v2))
    assert lp == custom_v2
    assert mp is not None and mp.name == "manifest_v2_exp.json"
    assert op is None


def test_coordinate_roundtrip_rc_latlon(make_synthetic_app_client) -> None:
    client, state, _, _ = make_synthetic_app_client()
    with client:
        for r, c in [(0, 0), (5, 12), (23, 23)]:
            lat, lon = state.rc_to_latlon(r, c)
            r2, c2 = state.latlon_to_rc(lat, lon)
            assert (r2, c2) == (r, c)


# ---------------------------------------------------------------------------
# GET /, /health, /meta, /overlays/{filename}
# ---------------------------------------------------------------------------


def test_index_health_meta_and_overlay_security(make_synthetic_app_client) -> None:
    client, _, _, art_dir = make_synthetic_app_client(version="v0.6-qa", test_evaluated=False)
    with client:
        # GET /
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "leaflet" in r_idx.text.lower()

        # GET /health
        r_h = client.get("/health")
        assert r_h.status_code == 200
        h = r_h.json()
        assert h == {
            "status": "ok",
            "data_version": "v0.6-qa",
            "test_evaluated": False,
            "grid": [24, 24],
            "modes": ["tobler", "esa", "ml", "both"],
        }

        # GET /meta
        r_m = client.get("/meta")
        assert r_m.status_code == 200
        m = r_m.json()
        assert m["data_version"] == "v0.6-qa"
        assert m["test_evaluated"] is False
        assert m["grid"] == [24, 24]
        assert len(m["bbox_4326"]) == 2
        assert set(m["overlays"].keys()) == {"p_zherep", "unc_ens"}
        assert isinstance(m["presets"], list)
        assert "30×30" in m["disclaimer"]

        # GET /overlays/{filename}: allowlisted overlay file.
        # [RU] GET /overlays/{filename}: разрешённый файл
        r_ok = client.get("/overlays/p_zherep_v0_6_3857.png")
        assert r_ok.status_code == 200
        assert r_ok.headers["content-type"] == "image/png"
        assert r_ok.content == TINY_PNG_BYTES

        # Reject non-allowlisted files and path traversal attempts.
        # [RU] Запрет неразрешённых файлов и path traversal
        (art_dir / "secret.png").write_bytes(TINY_PNG_BYTES)
        assert client.get("/overlays/secret.png").status_code == 404
        assert client.get("/overlays/manifest_v0_6_s2only.json").status_code == 400
        assert client.get("/overlays/..%2Fmanifest_v0_6_s2only.json").status_code in (400, 404)
        assert client.get("/overlays/../manifest_v0_6_s2only.json").status_code in (400, 404)

        # Allowlisted file removed from disk -> HTTP 404.
        # [RU] Файл из белого списка удалён с диска -> 404
        (art_dir / "unc_ens_v0_6_3857.png").unlink()
        assert client.get("/overlays/unc_ens_v0_6_3857.png").status_code == 404


# ---------------------------------------------------------------------------
# POST /route: modes, segment flags, edge cases, and regressions B1 & B5
# [RU] POST /route: режимы, флаги сегментов, граничные случаи, регрессии B1 и B5
# ---------------------------------------------------------------------------


def test_route_both_ml_avoids_zherep_and_matches_ui_contract(
    make_synthetic_app_client, base_cost_config
) -> None:
    layers = make_synthetic_layers(h=24, w=24, cfg=base_cost_config, default_esa_class=30)
    # Dense dwarf pine (zherep) strip across the center (rows 8..15, cols 8..14).
    # [RU] Полоса плотного жерепа по центру (rows 8..15, cols 8..14)
    layers["p_zherep"][8:16, 8:15] = 0.95

    client, state, _, _ = make_synthetic_app_client(layers)
    with client:
        start_ll = state.rc_to_latlon(12, 2)
        goal_ll = state.rc_to_latlon(12, 20)
        resp = client.post("/route", json={"start": start_ll, "goal": goal_ll, "mode": "both"})
        assert resp.status_code == 200
        d = resp.json()

        assert d["mode"] == "both"
        assert d["reachable"] is True
        assert d["data_version"] == "v0.6-test-synth"
        assert len(d["snapped_start"]) == 2 and len(d["snapped_goal"]) == 2

        # ML mode must detour around the dwarf pine (zherep) strip better than ESA.
        # [RU] ML должен обойти полосу жерепа лучше ESA
        assert d["ml"]["flags"]["zherep_p50_m"] < d["esa"]["flags"]["zherep_p50_m"]
        assert d["comparison"]["zherep_avoided_m"] > 0

        # Response field contract for static/index.html.
        # [RU] Контракт полей для static/index.html
        for key in ("esa", "ml"):
            r = d[key]
            for field in (
                "mode", "reachable", "distance_km", "time_min", "time_str", "time_range_str",
                "ascent_m", "descent_m", "astar_ms", "expanded_nodes", "nodes_raw_smooth",
                "snap_start_m", "snap_goal_m", "flags", "geojson", "profile",
            ):
                assert field in r
            for flg in (
                "trail_pct", "offtrail_pct", "zherep_p50_m", "mean_p_zherep", "max_unc_ens",
                "high_unc_m", "min_clear_obs", "low_clear_obs_px", "max_slope_deg",
                "steep_gt25_m", "water_crossings", "touches_major_river", "touches_protected",
            ):
                assert flg in r["flags"]
            assert any(f["properties"]["kind"] == "route_smooth" for f in r["geojson"]["features"])
            for pt in r["profile"]:
                assert {"d_km", "h_m", "on_trail", "p_zherep", "unc_ens"} <= set(pt.keys())


def test_route_all_single_modes_and_entropic_theta(make_synthetic_app_client, base_cost_config) -> None:
    layers = make_synthetic_layers(h=16, w=16, cfg=base_cost_config, p_zherep_val=0.3)
    client, state, _, _ = make_synthetic_app_client(layers)
    with client:
        s_ll = state.rc_to_latlon(2, 2)
        g_ll = state.rc_to_latlon(2, 13)

        t_tob = client.post("/route", json={"start": s_ll, "goal": g_ll, "mode": "tobler"}).json()
        t_esa = client.post("/route", json={"start": s_ll, "goal": g_ll, "mode": "esa"}).json()
        t_ml0 = client.post("/route", json={"start": s_ll, "goal": g_ll, "mode": "ml", "theta_per_hour": 0.0}).json()
        t_ml4 = client.post("/route", json={"start": s_ll, "goal": g_ll, "mode": "ml", "theta_per_hour": 4.0}).json()

        assert all(x["reachable"] for x in (t_tob, t_esa, t_ml0, t_ml4))
        assert t_ml4["time_min"] >= t_ml0["time_min"] >= t_esa["time_min"] >= t_tob["time_min"]
        assert t_ml4["theta_per_hour"] == pytest.approx(4.0)


def test_route_segment_kinds_and_warning_flags(make_synthetic_app_client, base_cost_config) -> None:
    """Verify all segment kinds (trail, zherep, high_unc, water, steep, offtrail) and warning flags.

    [RU] Проверить классификацию всех типов сегментов
    (trail, zherep, high_unc, water, steep, offtrail) и флагов.
    """
    # Narrow 1-cell corridor (row=3) walled by cliffs so the route traverses every cell in order.
    # [RU] Узкий 1-клеточный коридор (row=3), обнесённый обрывами,
    # [RU] чтобы маршрут прошёл через все ячейки по порядку
    layers = make_synthetic_layers(h=7, w=14, cfg=base_cost_config)
    layers["cliff"][:] = True
    layers["cliff"][3, 1:13] = False

    layers["trail"][3, 1:3] = True
    layers["p_zherep"][3, 3:5] = 0.8
    layers["unc_ens"][3, 5:7] = 0.25
    layers["water"][3, 7:9] = True
    layers["major_river"][3, 8] = True
    layers["slope_max"][3, 9:11] = 29.0
    layers["clear_obs"][3, 11] = 1.0
    layers["protected"][3, 12] = True

    client, state, _, _ = make_synthetic_app_client(layers)
    with client:
        resp = client.post(
            "/route",
            json={"start": state.rc_to_latlon(3, 1), "goal": state.rc_to_latlon(3, 12), "mode": "ml"},
        )
        assert resp.status_code == 200
        d = resp.json()
        assert d["reachable"] is True

        kinds = {f["properties"]["kind"] for f in d["geojson"]["features"]}
        assert {"route_smooth", "trail", "zherep", "high_unc", "water", "steep", "offtrail"} <= kinds

        f = d["flags"]
        assert f["zherep_p50_m"] > 0
        assert f["high_unc_m"] > 0
        assert f["steep_gt25_m"] > 0
        assert f["water_crossings"] == 1
        assert f["low_clear_obs_px"] == 1
        assert f["touches_major_river"] is True
        assert f["touches_protected"] is True


def test_route_profile_downsamples_over_100_points(make_synthetic_app_client, base_cost_config) -> None:
    layers = make_synthetic_layers(h=6, w=125, cfg=base_cost_config)
    client, state, _, _ = make_synthetic_app_client(layers)
    with client:
        resp = client.post(
            "/route",
            json={"start": state.rc_to_latlon(3, 1), "goal": state.rc_to_latlon(3, 120), "mode": "esa"},
        )
        assert resp.status_code == 200
        d = resp.json()
        assert d["nodes_raw_smooth"][0] > 100
        assert len(d["profile"]) <= 100
        assert d["profile"][0]["d_km"] == 0.0
        assert d["profile"][-1]["d_km"] > 3.0


def test_route_start_equals_goal_edge_case(make_synthetic_app_client) -> None:
    client, state, _, _ = make_synthetic_app_client()
    with client:
        pt = state.rc_to_latlon(10, 10)
        resp = client.post("/route", json={"start": pt, "goal": pt, "mode": "ml"})
        assert resp.status_code == 200
        d = resp.json()
        assert d["reachable"] is True
        assert d["distance_km"] == 0.0
        assert d["time_min"] == 0.0
        assert len(d["profile"]) == 1


def test_regression_b1_route_snap_distance_reported_in_meters_not_x30(
    make_synthetic_app_client, base_cost_config
) -> None:
    """Regression B1: a 1-cell (30 m) snap offset must be reported as 30.0 m, not 900.0 m.

    [RU] Регрессия B1: смещение привязки на 1 ячейку (30 м) должно приходить как 30.0 м, а не 900.0 м!
    """
    layers = make_synthetic_layers(h=16, w=16, cfg=base_cost_config)
    # Single cliff cell at (5, 5): nearest passable cell is exactly 1 pixel = 30.0 m away.
    # [RU] Одиночная ячейка обрыва в (5, 5): ближайшая проходимая на расстоянии ровно 1 пикс. = 30.0 м
    layers["cliff"][5, 5] = True

    client, state, _, _ = make_synthetic_app_client(layers)
    with client:
        resp = client.post(
            "/route",
            json={"start": state.rc_to_latlon(5, 5), "goal": state.rc_to_latlon(5, 12), "mode": "ml"},
        )
        assert resp.status_code == 200
        d = resp.json()
        assert d["reachable"] is True
        assert d["snap_start_m"] == pytest.approx(30.0)
        assert d["snap_goal_m"] == pytest.approx(0.0)


def test_route_unreachable_snap_none_and_disjoint_components(
    make_synthetic_app_client, base_cost_config
) -> None:
    # 1. Point deep inside a large cliff area (> max_radius=20) -> snap returns None -> reachable=False.
    # [RU] 1. Точка внутри огромного массива обрывов (> max_radius=20)
    # [RU] -> snap returns None -> reachable=False
    layers = make_synthetic_layers(h=50, w=50, cfg=base_cost_config)
    # Corner (1, 1) is more than 20 cells away from any passable cell.
    # [RU] угол (1, 1) на расстоянии > 20 от проходимых
    layers["cliff"][0:25, 0:25] = True
    client, state, _, _ = make_synthetic_app_client(layers)
    with client:
        resp = client.post(
            "/route",
            json={"start": state.rc_to_latlon(1, 1), "goal": state.rc_to_latlon(40, 40), "mode": "ml"},
        )
        assert resp.status_code == 200
        d = resp.json()
        assert d["reachable"] is False
        assert "too far" in d["reason"]

    # 2. Direct check of O(1) rejection by component_id in RoutingService.compute_single_route_rc.
    # [RU] 2. Прямая проверка O(1) отказа по component_id в RoutingService.compute_single_route_rc
    layers2 = make_synthetic_layers(h=10, w=10, cfg=base_cost_config)
    layers2["cliff"][:, 5] = True
    recompute_components(layers2, base_cost_config)
    client2, state2, _, _ = make_synthetic_app_client(layers2)
    with client2:
        res_disjoint = state2.compute_single_route_rc("ml", 2, 2, 2, 8, 0.0, 0.0, 0.0).model_dump(exclude_none=True)
        assert res_disjoint["reachable"] is False
        assert "disconnected" in res_disjoint["reason"]


def test_openapi_schema_exposes_typed_response_models(make_synthetic_app_client) -> None:
    """Ensure the OpenAPI schema exposes typed Pydantic response models.

    [RU] OpenAPI-схема должна содержать типизированные Pydantic response_model.
    """
    client, _, _, _ = make_synthetic_app_client()
    with client:
        resp = client.get("/openapi.json")
        assert resp.status_code == 200
        schemas = resp.json()["components"]["schemas"]
        assert {"HealthResponse", "MetaResponse", "SingleRouteResponse", "BothRoutesResponse"} <= set(schemas.keys())


def test_regression_b5_route_validation_out_of_bounds_and_invalid_inputs(make_synthetic_app_client) -> None:
    """Regression B5: validate WGS84 bounds, NaN/Inf, invalid mode, and out-of-bounds coordinates.

    [RU] Регрессия B5: валидация диапазонов WGS84, NaN/Inf, неверного mode и out-of-bounds.
    """
    client, state, _, _ = make_synthetic_app_client()
    with client:
        inside = state.rc_to_latlon(5, 5)
        # Kyiv is outside the grid -> HTTP 400.
        # [RU] Киев — за пределами сетки -> 400
        assert client.post("/route", json={"start": [50.45, 30.52], "goal": inside, "mode": "ml"}).status_code == 400
        assert client.post("/route", json={"start": inside, "goal": [50.45, 30.52], "mode": "ml"}).status_code == 400

        # Invalid mode or theta -> HTTP 422; elevated theta (e.g. 60.0 for SGLD unc scale) -> HTTP 200.
        # [RU] Невалидный mode / theta -> 422; повышенный theta (60.0 под масштаб SGLD unc) -> 200
        assert client.post("/route", json={"start": inside, "goal": inside, "mode": "bad"}).status_code == 422
        assert client.post("/route", json={"start": inside, "goal": inside, "theta_per_hour": -1.0}).status_code == 422
        assert client.post("/route", json={"start": inside, "goal": inside, "theta_per_hour": 105.0}).status_code == 422
        assert client.post("/route", json={"start": inside, "goal": inside, "theta_per_hour": 60.0}).status_code == 200

        # Outside valid WGS84 ranges -> HTTP 422.
        # [RU] Вне WGS84 -> 422
        assert client.post("/route", json={"start": [95.0, 24.5], "goal": inside}).status_code == 422
        assert client.post("/route", json={"start": inside, "goal": [48.1, 200.0]}).status_code == 422

        # NaN in raw JSON body -> HTTP 422 (not 500).
        # [RU] NaN в JSON (сырой body) -> 422 (не 500!)
        r_nan = client.post(
            "/route",
            content='{"start": [NaN, 24.5], "goal": [48.1, 24.5]}',
            headers={"Content-Type": "application/json"},
        )
        assert r_nan.status_code == 422


# ---------------------------------------------------------------------------
# POST /gpx
# ---------------------------------------------------------------------------


def test_gpx_export_2d_3d_sanitization_and_validation(make_synthetic_app_client) -> None:
    client, _, _, _ = make_synthetic_app_client()
    with client:
        # 3D coordinates and special characters in track name.
        # [RU] 3D координаты и спецсимволы в имени
        r3 = client.post(
            "/gpx",
            json={
                "name": "Hoverla / Petros! 2026",
                "coordinates": [[24.50, 48.16, 2061.0], [24.42, 48.17, 2020.5]],
            },
        )
        assert r3.status_code == 200
        assert "application/gpx+xml" in r3.headers["content-type"]
        assert "attachment; filename=" in r3.headers["content-disposition"]

        parsed = gpxpy.parse(r3.text)
        pts = parsed.tracks[0].segments[0].points
        assert len(pts) == 2
        assert pts[0].latitude == pytest.approx(48.16)
        assert pts[0].longitude == pytest.approx(24.50)
        assert pts[0].elevation == pytest.approx(2061.0)

        # 2D coordinates and name empty after sanitization -> fallback to route.gpx.
        # [RU] 2D координаты и пустое после чистки имя -> fallback route.gpx
        r2 = client.post(
            "/gpx",
            json={"name": "!!!   ///", "coordinates": [[24.50, 48.16], [24.51, 48.17]]},
        )
        assert r2.status_code == 200
        assert 'filename="route.gpx"' in r2.headers["content-disposition"]
        parsed2 = gpxpy.parse(r2.text)
        assert parsed2.tracks[0].segments[0].points[0].elevation is None

        # Input validation error cases.
        # [RU] Валидация ошибок
        assert client.post("/gpx", json={"name": "short", "coordinates": [[24.5, 48.1]]}).status_code == 422
        assert client.post("/gpx", json={"name": "x" * 121, "coordinates": [[24.5, 48.1], [24.6, 48.2]]}).status_code == 422
        assert client.post("/gpx", json={"name": "bad_pt", "coordinates": [[24.5], [24.6, 48.2]]}).status_code == 400
        assert client.post("/gpx", json={"name": "bad_range", "coordinates": [[240.0, 48.1], [24.6, 48.2]]}).status_code == 400


def test_basic_auth_middleware(make_synthetic_app_client, tmp_path) -> None:
    import base64
    from fastapi.testclient import TestClient
    from app.main import create_app
    from app.settings import AppSettings

    _, svc, _, _ = make_synthetic_app_client()
    (tmp_path / "index.html").write_text("<h1>OK</h1>", encoding="utf-8")
    settings = AppSettings(
        artifacts_dir=svc.settings.artifacts_dir,
        cost_config_path=svc.settings.cost_config_path,
        static_dir=tmp_path,
        basic_auth_user="hiker",
        basic_auth_password="secret:password",
    )
    client = TestClient(create_app(settings=settings, service=svc))

    with client:
        # Missing credentials -> 401 with WWW-Authenticate
        r_no_auth = client.get("/health")
        assert r_no_auth.status_code == 401
        assert r_no_auth.headers["www-authenticate"].startswith("Basic ")

        # Wrong password -> 401
        bad = base64.b64encode(b"hiker:wrong").decode("ascii")
        assert client.get("/health", headers={"Authorization": f"Basic {bad}"}).status_code == 401

        # Malformed base64 -> 401
        assert client.get("/health", headers={"Authorization": "Basic !!!"}).status_code == 401

        # Valid credentials (including colon in password) -> 200 with private, no-store
        good = base64.b64encode(b"hiker:secret:password").decode("ascii")
        r_ok = client.get("/health", headers={"Authorization": f"Basic {good}"})
        assert r_ok.status_code == 200
        assert r_ok.headers["cache-control"] == "private, no-store"

        r_root = client.get("/", headers={"Authorization": f"Basic {good}"})
        assert r_root.status_code == 200
        assert "<h1>OK</h1>" in r_root.text


# ---------------------------------------------------------------------------
# Multi-waypoint routing (2..15 waypoints) and GPX <wpt> export
# [RU] Многоточечная маршрутизация (2..15 точек) и экспорт <wpt> в GPX
# ---------------------------------------------------------------------------


def test_meta_exposes_max_waypoints(make_synthetic_app_client) -> None:
    client, _, _, _ = make_synthetic_app_client()
    with client:
        resp = client.get("/meta")
        assert resp.status_code == 200
        assert resp.json()["max_waypoints"] == 15


def test_route_waypoints_validation_and_limits(make_synthetic_app_client) -> None:
    client, state, _, _ = make_synthetic_app_client()
    with client:
        p1 = state.rc_to_latlon(2, 2)
        p2 = state.rc_to_latlon(2, 10)
        p3 = state.rc_to_latlon(10, 10)
        p4 = state.rc_to_latlon(10, 2)

        # 2, 4, and 15 waypoints -> HTTP 200.
        assert client.post("/route", json={"waypoints": [p1, p2], "mode": "ml"}).status_code == 200
        assert client.post("/route", json={"waypoints": [p1, p2, p3, p4], "mode": "ml"}).status_code == 200
        pts_15 = [state.rc_to_latlon(2, 2 + i) for i in range(15)]
        r15 = client.post("/route", json={"waypoints": pts_15, "mode": "ml"})
        assert r15.status_code == 200
        assert len(r15.json()["legs"]) == 14
        assert len(r15.json()["snapped_waypoints"]) == 15

        # 1 point or 16 points -> HTTP 422.
        assert client.post("/route", json={"waypoints": [p1], "mode": "ml"}).status_code == 422
        pts_16 = [state.rc_to_latlon(2, 2 + i) for i in range(16)]
        assert client.post("/route", json={"waypoints": pts_16, "mode": "ml"}).status_code == 422

        # Mixing start/goal with waypoints, or providing neither -> HTTP 422.
        assert (
            client.post("/route", json={"start": p1, "goal": p2, "waypoints": [p1, p2]}).status_code == 422
        )
        assert client.post("/route", json={"start": p1}).status_code == 422
        assert client.post("/route", json={"mode": "ml"}).status_code == 422

        # Out-of-WGS84 and NaN inside waypoints -> HTTP 422.
        assert client.post("/route", json={"waypoints": [p1, [95.0, 24.5]]}).status_code == 422
        r_nan = client.post(
            "/route",
            content='{"waypoints": [[48.1, 24.5], [NaN, 24.5]]}',
            headers={"Content-Type": "application/json"},
        )
        assert r_nan.status_code == 422

        # Out-of-grid 3rd waypoint -> HTTP 400 mentioning Point 3.
        r_oob = client.post("/route", json={"waypoints": [p1, p2, [50.45, 30.52]], "mode": "ml"})
        assert r_oob.status_code == 400
        assert "Point 3" in r_oob.json()["detail"]


def test_route_waypoints_both_and_single_modes(make_synthetic_app_client, base_cost_config) -> None:
    layers = make_synthetic_layers(h=24, w=24, cfg=base_cost_config, default_esa_class=30)
    layers["p_zherep"][8:16, 8:15] = 0.95
    client, state, _, _ = make_synthetic_app_client(layers)
    with client:
        wps = [
            state.rc_to_latlon(3, 2),
            state.rc_to_latlon(12, 4),
            state.rc_to_latlon(12, 20),
            state.rc_to_latlon(20, 18),
        ]
        resp = client.post("/route", json={"waypoints": wps, "mode": "both"})
        assert resp.status_code == 200
        d = resp.json()
        assert d["mode"] == "both"
        assert d["reachable"] is True
        assert len(d["snapped_waypoints"]) == 4
        assert len(d["snap_distances_m"]) == 4
        assert d["snapped_start"] == d["snapped_waypoints"][0]
        assert d["snapped_goal"] == d["snapped_waypoints"][-1]
        assert {"delta_dist_km", "delta_time_min", "zherep_avoided_m"} <= set(d["comparison"].keys())

        for key in ("esa", "ml"):
            sub = d[key]
            assert sub["reachable"] is True
            assert len(sub["legs"]) == 3
            cums = [leg["cum_distance_km"] for leg in sub["legs"]]
            assert cums[0] < cums[1] < cums[2]
            assert cums[-1] == pytest.approx(sub["profile"][-1]["d_km"], abs=0.01)

        # Single mode (ml) also populates snapped_waypoints, snap_distances_m, and legs.
        resp_ml = client.post("/route", json={"waypoints": wps, "mode": "ml"})
        assert resp_ml.status_code == 200
        d_ml = resp_ml.json()
        assert d_ml["reachable"] is True
        assert len(d_ml["snapped_waypoints"]) == 4
        assert len(d_ml["snap_distances_m"]) == 4
        assert len(d_ml["legs"]) == 3


def test_route_waypoints_unreachable_reports_failed_point_index(
    make_synthetic_app_client, base_cost_config
) -> None:
    # 1. 3rd waypoint deep inside a cliff block (> snap_max_radius) -> failed_point_index == 2.
    layers = make_synthetic_layers(h=50, w=50, cfg=base_cost_config)
    layers["cliff"][0:25, 0:25] = True
    client, state, _, _ = make_synthetic_app_client(layers)
    with client:
        wps = [
            state.rc_to_latlon(40, 40),
            state.rc_to_latlon(40, 30),
            state.rc_to_latlon(1, 1),
        ]
        resp = client.post("/route", json={"waypoints": wps, "mode": "ml"})
        assert resp.status_code == 200
        d = resp.json()
        assert d["reachable"] is False
        assert d["failed_point_index"] == 2
        assert "Point 3" in d["reason"]

    # 2. 3rd waypoint in a disconnected component -> failed_point_index == 2, failed_leg_index == 1.
    layers2 = make_synthetic_layers(h=14, w=16, cfg=base_cost_config)
    layers2["cliff"][:, 8] = True
    recompute_components(layers2, base_cost_config)
    client2, state2, _, _ = make_synthetic_app_client(layers2)
    with client2:
        wps2 = [
            state2.rc_to_latlon(2, 2),
            state2.rc_to_latlon(10, 4),
            state2.rc_to_latlon(6, 12),
        ]
        # Snap radius small enough or test compute_waypoints_route_rc directly on pre-snapped cells.
        res_disj = state2.compute_waypoints_route_rc(
            "ml", [(2, 2), (10, 4), (6, 12)], [0.0, 0.0, 0.0], 0.0
        ).model_dump(exclude_none=True)
        assert res_disj["reachable"] is False
        assert res_disj["failed_point_index"] == 2
        assert res_disj["failed_leg_index"] == 1
        assert "disconnected" in res_disj["reason"]
        assert len(wps2) == 3


def test_gpx_export_with_waypoints(make_synthetic_app_client) -> None:
    client, _, _, _ = make_synthetic_app_client()
    with client:
        resp = client.post(
            "/gpx",
            json={
                "name": "Chornohora traverse",
                "coordinates": [[24.50, 48.16, 2061.0], [24.48, 48.15, 1911.0], [24.45, 48.14, 1863.0]],
                "waypoints": [
                    {"lat": 48.16, "lon": 24.50, "name": "WP 1", "ele": 2061.0},
                    {"lat": 48.15, "lon": 24.48, "name": "WP 2", "ele": 1911.0},
                    {"lat": 48.14, "lon": 24.45, "name": "WP 3"},
                ],
            },
        )
        assert resp.status_code == 200
        parsed = gpxpy.parse(resp.text)
        assert len(parsed.waypoints) == 3
        assert parsed.waypoints[0].name == "WP 1"
        assert parsed.waypoints[0].latitude == pytest.approx(48.16)
        assert parsed.waypoints[0].longitude == pytest.approx(24.50)
        assert parsed.waypoints[0].elevation == pytest.approx(2061.0)
        assert parsed.waypoints[2].name == "WP 3"
        assert parsed.waypoints[2].elevation is None

        # More than 15 GPX waypoints -> HTTP 422.
        too_many_wps = [{"lat": 48.15, "lon": 24.5, "name": f"WP {i}"} for i in range(16)]
        r_bad = client.post(
            "/gpx",
            json={
                "name": "too_many",
                "coordinates": [[24.50, 48.16], [24.45, 48.14]],
                "waypoints": too_many_wps,
            },
        )
        assert r_bad.status_code == 422
