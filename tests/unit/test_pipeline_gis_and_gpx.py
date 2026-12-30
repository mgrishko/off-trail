"""Unit and contract tests for GIS/OSM/GPX/QGIS manager and GEE/Docker configs.

[RU] Модульные и контрактные тесты GIS/OSM/GPX/QGIS-менеджера и GEE/Docker-конфигов.
"""

from __future__ import annotations

import ast
from datetime import datetime, timedelta, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import yaml
from rasterio.transform import from_origin
from shapely.geometry import GeometryCollection, LineString, Point, Polygon, box

from pipeline import (
    blind_test_manager as btm,
    build_gpx_validation_set as gpx_val,
    build_layers_v0 as layers_v0,
    parse_osm_pbf as osm_pbf,
    prepare_step2_qgis as prep,
    rasterize_osm as r_osm,
)
from router.cost_model import compute_resistance, snap_to_passable
from tests.conftest import ESA_CLASSES, PROJECT_ROOT, recompute_components

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# FABDEM terrain derivatives (prepare_step2_qgis.compute_terrain_derivatives)
# [RU] FABDEM производные рельефа (prepare_step2_qgis.compute_terrain_derivatives)
# ---------------------------------------------------------------------------


def test_compute_terrain_derivatives_flat_and_tilted_planes() -> None:
    # 1. Flat terrain -> zero slope, no NaN values.
    # [RU] 1. Плоский рельеф -> нулевой уклон, нет NaN
    flat = np.full((7, 7), 1500.0, dtype=np.float32)
    d_flat = prep.compute_terrain_derivatives(flat, cellsize=30.0)
    assert np.allclose(d_flat["slope_deg"], 0.0)
    assert np.allclose(d_flat["slope_max_deg"], 0.0)
    assert all(not np.isnan(arr).any() for arr in d_flat.values())

    # 2. 45° downward slope to the east: elevation drops 30 m per x-step (dz_dx = -1.0).
    # [RU] 2. Наклон 45° вниз на восток: высота убывает на 30 м за шаг по x (dz_dx = -1.0)
    rr, cc = np.meshgrid(np.arange(7), np.arange(7), indexing="ij")
    east_down = (2000.0 - 30.0 * cc).astype(np.float32)
    d_e = prep.compute_terrain_derivatives(east_down, cellsize=30.0)
    assert d_e["slope_deg"][3, 3] == pytest.approx(45.0, abs=1e-3)
    assert d_e["slope_max_deg"][3, 3] >= d_e["slope_deg"][3, 3] - 1e-4
    # East-facing slope => aspect_rad = +pi/2 => sin=+1, cos=0.
    # [RU] Падение склона на восток => aspect_rad = +pi/2 => sin=+1, cos=0
    assert d_e["aspect_sin"][3, 3] == pytest.approx(1.0, abs=1e-4)
    assert d_e["aspect_cos"][3, 3] == pytest.approx(0.0, abs=1e-4)
    assert 0.0 <= float(d_e["cos_i"][3, 3]) <= 1.0

    # 3. North-facing slope (elevation rises southward, dz_dy = +1.0) => aspect_rad = 0 => sin=0, cos=+1.
    # [RU] 3. Падение склона на север (высота растёт на юг, dz_dy = +1.0) => aspect_rad = 0 => sin=0, cos=+1
    north_down = (1500.0 + 30.0 * rr).astype(np.float32)
    d_n = prep.compute_terrain_derivatives(north_down, cellsize=30.0)
    assert d_n["slope_deg"][3, 3] == pytest.approx(45.0, abs=1e-3)
    assert d_n["aspect_sin"][3, 3] == pytest.approx(0.0, abs=1e-4)
    assert d_n["aspect_cos"][3, 3] == pytest.approx(1.0, abs=1e-4)


# ---------------------------------------------------------------------------
# OSM rasterization (rasterize_osm.py)
# [RU] Растеризация OSM (rasterize_osm.py)
# ---------------------------------------------------------------------------


def test_rasterize_osm_geometry_loading_prep_and_all_touched(tmp_path: Path) -> None:
    gpkg = tmp_path / "sample.gpkg"
    gdf_in = gpd.GeoDataFrame(
        [
            {"natural": "water", "geometry": Point(24.5, 48.16)},
            {"natural": "water", "geometry": LineString([(24.5, 48.16), (24.51, 48.16)])},
            {"natural": "water", "geometry": Polygon([(24.5, 48.16), (24.502, 48.16), (24.502, 48.162), (24.5, 48.162)])},
            {"natural": "rock", "geometry": Polygon([(24.51, 48.16), (24.512, 48.16), (24.512, 48.162), (24.51, 48.162)])},
        ],
        crs="EPSG:4326",
    )
    gdf_in.to_file(gpkg, driver="GPKG")

    with pytest.raises(FileNotFoundError):
        r_osm.load_geometries(tmp_path / "missing.gpkg", "EPSG:32635")

    # Reproject to EPSG:32635 + drop Point geometries + apply only_natural_water filter.
    # [RU] Перепроецирование в EPSG:32635 + отсев Point + фильтр only_natural_water
    loaded = r_osm.load_geometries(gpkg, "EPSG:32635", only_natural_water=True)
    assert loaded.crs.to_string() == "EPSG:32635"
    # LineString + Polygon with natural=water (Point and rock dropped).
    # [RU] LineString + Polygon с natural=water (Point и rock отброшены)
    assert len(loaded) == 2
    assert not loaded.geom_type.isin(["Point", "MultiPoint"]).any()

    # prepare_linear_geometries converts Polygon to its boundary (LineString).
    # [RU] prepare_linear_geometries переводит Polygon в boundary (LineString)
    lin = r_osm.prepare_linear_geometries(loaded)
    assert len(lin) == 2
    assert all(g.geom_type in ("LineString", "MultiLineString") for g in lin)

    # prepare_polygon_geometries keeps only polygon geometries.
    # [RU] prepare_polygon_geometries оставляет только полигон
    polys = r_osm.prepare_polygon_geometries(loaded)
    assert len(polys) == 1 and polys[0].geom_type == "Polygon"

    # GeometryCollection is unpacked properly.
    # [RU] GeometryCollection корректно раскрывается
    gc_gdf = gpd.GeoDataFrame(
        [{"geometry": GeometryCollection([Point(300010, 5345990), LineString([(300000, 5346000), (300090, 5345910)])])}],
        crs="EPSG:32635",
    )
    gc_path = tmp_path / "gc.gpkg"
    gc_gdf.to_file(gc_path, driver="GPKG")
    loaded_gc = r_osm.load_geometries(gc_path, "EPSG:32635")
    assert len(loaded_gc) == 1 and loaded_gc.iloc[0].geometry.geom_type == "LineString"

    # rasterize_mask: empty list -> False; all_touched=True burns >= pixels along a diagonal.
    # [RU] rasterize_mask: пустой список -> False; all_touched=True даёт >= пикселей на диагонали
    tf = from_origin(300000.0, 5346000.0, 30.0, 30.0)
    empty_m = r_osm.rasterize_mask([], (6, 6), tf)
    assert empty_m.shape == (6, 6) and empty_m.dtype == np.bool_ and not empty_m.any()

    diag = LineString([(300005.0, 5345995.0), (300145.0, 5345855.0)])
    m_false = r_osm.rasterize_mask([diag], (6, 6), tf, all_touched=False)
    m_true = r_osm.rasterize_mask([diag], (6, 6), tf, all_touched=True)
    assert m_true.sum() >= m_false.sum() > 0


# ---------------------------------------------------------------------------
# Parity between build_layers_v0.py and router/cost_model.py (regression B3)
# [RU] Согласованность build_layers_v0.py и router/cost_model.py (регрессия B3)
# ---------------------------------------------------------------------------


def test_parity_compute_impassable_and_snap_between_pipeline_and_router(
    layers_factory, base_cost_config
) -> None:
    """Ensure build_layers_v0.compute_impassable and cost_model.compute_resistance yield identical barriers.

    [RU] build_layers_v0.compute_impassable и cost_model.compute_resistance
    обязаны давать идентичные барьеры.
    """
    layers = layers_factory(h=8, w=8)
    layers["cliff"][1, 1] = True
    layers["lake"][2, 2] = True
    layers["slope_max"][3, 3] = 40.0
    layers["slope_max"][3, 4] = 40.0
    layers["trail"][3, 4] = True
    layers["slope_max"][3, 5] = 40.0
    layers["road"][3, 5] = True
    idx_80 = int(np.where(ESA_CLASSES == 80)[0][0])
    layers["esa_frac"][:, 4, 4] = 0.0
    layers["esa_frac"][idx_80, 4, 4] = 0.8

    for esa_water_flag in (False, True):
        base_cost_config["barriers"]["esa_water_impassable"] = esa_water_flag
        _, imp_router = compute_resistance(layers, base_cost_config, mode="esa")
        imp_pipe = layers_v0.compute_impassable(
            layers["slope_max"],
            layers["cliff"],
            layers["lake"],
            layers["trail"],
            layers["road"],
            base_cost_config,
            esa_frac_80=layers["esa_frac"][idx_80],
        )
        assert np.array_equal(imp_pipe, imp_router)

    comp = recompute_components(layers, base_cost_config)
    assert layers_v0.snap_in_component(1, 1, comp, 1) == snap_to_passable(1, 1, comp, 1)


# ---------------------------------------------------------------------------
# GPX validation dataset (build_gpx_validation_set.py)
# [RU] Валидационный GPX-набор (build_gpx_validation_set.py)
# ---------------------------------------------------------------------------


def test_gpx_parse_iso_and_iter_trksegs(tmp_path: Path) -> None:
    assert gpx_val.parse_iso("2025-07-15T10:00:00Z") is not None
    assert gpx_val.parse_iso("2025-07-15T10:00:00+03:00") is not None
    assert gpx_val.parse_iso("not-a-date") is None
    assert gpx_val.parse_iso(None) is None

    # Namespaced GPX + one invalid (0, 0) point gets filtered out.
    # [RU] GPX с namespace + одна невалидная точка (0,0) отфильтровывается
    gpx_file = tmp_path / "track.gpx"
    pts_xml = "\n".join(
        f'<trkpt lat="{48.15 + i * 0.001}" lon="{24.50 + i * 0.001}"><ele>{1500 + i}</ele>'
        f"<time>2025-07-10T08:00:{i:02d}Z</time></trkpt>"
        for i in range(6)
    )
    gpx_file.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<gpx xmlns="http://www.topografix.com/GPX/1/1">'
        "<trk><name>Chornohora</name><url>https://osm.org/1</url><type>hiking</type>"
        f'<trkseg><trkpt lat="0" lon="0"></trkpt>{pts_xml}</trkseg></trk></gpx>',
        encoding="utf-8",
    )
    segs = list(gpx_val.iter_gpx_trksegs(gpx_file))
    assert len(segs) == 1
    label, url, ttype, pts = segs[0]
    assert "Chornohora" in label and url == "https://osm.org/1" and ttype == "hiking"
    assert len(pts) == 6

    # Malformed XML safely yields an empty generator.
    # [RU] Битый XML безопасно даёт пустой генератор
    bad = tmp_path / "broken.gpx"
    bad.write_text("<gpx><trk>", encoding="utf-8")
    assert list(gpx_val.iter_gpx_trksegs(bad)) == []


def test_gpx_split_pedestrian_runs_loop_split_and_dedup() -> None:
    t0 = datetime(2025, 7, 15, 8, 0, 0, tzinfo=timezone.utc)

    # 1. Pedestrian segment (10 pts, 1.5 m/s) + 200 s pause + car segment (10 m/s) + second walking run.
    # [RU] 1. Пешеходный участок (10 точек, 1.5 м/с) + пауза 200 с
    # [RU] + авто-хвост (10 м/с) + второй пеший участок
    xs1 = np.arange(0, 100, 10, dtype=np.float64)
    ts1 = [t0 + timedelta(seconds=i * 8) for i in range(10)]
    xs_car = 100.0 + np.arange(1, 11, dtype=np.float64) * 50.0
    # Pause > 120 s + 10 m/s car speed.
    # [RU] пауза > 120 с + 10 м/с
    ts_car = [ts1[-1] + timedelta(seconds=200 + i * 5) for i in range(10)]
    xs2 = xs_car[-1] + np.arange(1, 11, dtype=np.float64) * 10.0
    ts2 = [ts_car[-1] + timedelta(seconds=300 + i * 8) for i in range(10)]

    xs = np.concatenate([xs1, xs_car, xs2])
    ys = np.zeros_like(xs)
    ts = ts1 + ts_car + ts2
    runs = gpx_val.split_pedestrian_runs(xs, ys, ts)
    assert len(runs) == 2
    assert runs[0] == (0, 9) and runs[1] == (20, 29)

    # Missing timestamps -> empty result.
    # [RU] Отсутствие timestamp -> пусто
    assert gpx_val.split_pedestrian_runs(xs1, np.zeros(10), [None] * 10) == []

    # 2. maybe_split_loop: one_way / loop_short / loop_out + loop_back
    one_way = gpx_val.maybe_split_loop(np.linspace(0, 400, 10), np.zeros(10))
    assert len(one_way) == 1 and one_way[0][2] == "one_way"

    loop_short = gpx_val.maybe_split_loop(np.array([0, 50, 100, 50, 0], dtype=float), np.zeros(5))
    assert len(loop_short) == 1 and loop_short[0][2] == "loop_short"

    loop_x = np.concatenate([np.linspace(0, 400, 8), np.linspace(350, 0, 7)])
    loop_parts = gpx_val.maybe_split_loop(loop_x, np.zeros_like(loop_x))
    assert len(loop_parts) == 2
    assert [p[2] for p in loop_parts] == ["loop_out", "loop_back"]

    # 3. is_duplicate_segment: forward, reversed, and distant tracks.
    # [RU] 3. is_duplicate_segment: прямое, обратное направление и непохожий трек
    seg_a = {"geom": LineString([(0, 0), (200, 0), (400, 0)]), "date": "2025-07-15"}
    seg_same = {"geom": LineString([(10, 5), (200, 5), (395, 5)]), "date": "2025-08-01"}
    seg_rev = {"geom": LineString([(400, 3), (200, 3), (0, 3)]), "date": "2025-08-02"}
    seg_far = {"geom": LineString([(0, 500), (200, 500), (400, 500)]), "date": "2025-07-15"}

    assert gpx_val.is_duplicate_segment(seg_a, seg_same) is True
    assert gpx_val.is_duplicate_segment(seg_a, seg_rev) is True
    assert gpx_val.is_duplicate_segment(seg_a, seg_far) is False


# ---------------------------------------------------------------------------
# Blind labeling manager (blind_test_manager.py)
# [RU] Менеджер слепой разметки (blind_test_manager.py)
# ---------------------------------------------------------------------------


def test_blind_test_manager_snapshot_guards_and_kappa(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    test_gpkg = tmp_path / "test_cells_blind_150.gpkg"
    sub_gpkg = tmp_path / "test_subgrid_3x3.gpkg"
    r1_csv = tmp_path / "blind_round1_snapshot.csv"
    r2_cells = tmp_path / "test_cells_kappa30_round2.gpkg"
    r2_sub = tmp_path / "test_subgrid_kappa30_round2.gpkg"
    key_csv = tmp_path / "kappa30_blind_key.csv"

    monkeypatch.setattr(btm, "TEST_GPKG", test_gpkg)
    monkeypatch.setattr(btm, "SUBGRID_GPKG", sub_gpkg)
    monkeypatch.setattr(btm, "ROUND1_CSV", r1_csv)
    monkeypatch.setattr(btm, "ROUND2_CELLS_GPKG", r2_cells)
    monkeypatch.setattr(btm, "ROUND2_SUBGRID_GPKG", r2_sub)
    monkeypatch.setattr(btm, "KAPPA_KEY_CSV", key_csv)

    # Create 10 labeled cells (5 pos, 5 neg) with 1 subgrid point each.
    # [RU] Создаём 10 размеченных ячеек (5 pos, 5 neg) и по 1 точке subgrid
    cells = []
    sub_pts = []
    for i in range(10):
        hits = 8 if i < 5 else 1
        cells.append(
            {
                "pt_id": i,
                "zherep_hits_0_to_9": hits,
                "subtype_note": "pinus_mugo" if hits >= 5 else "meadow",
                "imagery_source": "Esri_2024",
                "geometry": box(300000 + i * 30, 5345970, 300030 + i * 30, 5346000),
            }
        )
        sub_pts.append({"pt_id": i, "geometry": Point(300015 + i * 30, 5345985)})

    gpd.GeoDataFrame(cells, crs="EPSG:32635").to_file(test_gpkg, driver="GPKG")
    gpd.GeoDataFrame(sub_pts, crs="EPSG:32635").to_file(sub_gpkg, driver="GPKG")

    # cmd_status
    btm.cmd_status()
    assert "Total labeled:         10 / 10" in capsys.readouterr().out

    # Too few cells for n_kappa=12 -> ValueError.
    # [RU] Недостаточно ячеек для n_kappa=12 -> ValueError
    with pytest.raises(ValueError, match="need >= 12"):
        btm.cmd_snapshot_round1(n_kappa=12)

    # Successful round1 snapshot (n_kappa=6).
    # [RU] Успешный snapshot round1 (n_kappa=6)
    btm.cmd_snapshot_round1(n_kappa=6, seed=123)
    assert r1_csv.exists() and r2_cells.exists() and key_csv.exists()

    # Repeated call without --force -> FileExistsError.
    # [RU] Повторный вызов без --force -> FileExistsError
    with pytest.raises(FileExistsError):
        btm.cmd_snapshot_round1(n_kappa=6)

    # Calling cmd_kappa before round2 is labeled -> ValueError.
    # [RU] cmd_kappa до заполнения round2 -> ValueError
    with pytest.raises(ValueError, match="Unlabeled"):
        btm.cmd_kappa()

    # Fill round2 with an exact match to round1 -> kappa = 1.000, PASS.
    # [RU] Заполняем round2 идеальным совпадением с round1 -> kappa = 1.000, ПРОЙДЕН
    r1 = pd.read_csv(r1_csv)
    key = pd.read_csv(key_csv)
    r2 = gpd.read_file(r2_cells)
    hit_map = dict(zip(r1["pt_id"], r1["zherep_hits_0_to_9"]))
    pt_by_rel = dict(zip(key["relabel_id"], key["pt_id"]))
    r2["zherep_hits_0_to_9"] = r2["relabel_id"].map(lambda rid: hit_map[pt_by_rel[int(rid)]])
    r2["subtype_note"] = "checked"
    r2.to_file(r2_cells, driver="GPKG")

    btm.cmd_kappa()
    out = capsys.readouterr().out
    assert "1.000" in out and "PASS" in out


# ---------------------------------------------------------------------------
# Contracts for GEE, parse_osm_pbf, and Docker Compose (P3)
# [RU] Контракты GEE, parse_osm_pbf и Docker Compose (P3)
# ---------------------------------------------------------------------------


def test_export_gee_static_spec_contract() -> None:
    """SPEC_v3 §3 / gis-ml-pipeline.md: check grid, crsTransform, MGRS 35N, and no scale/20m stdDev.

    [RU] SPEC_v3 §3 / gis-ml-pipeline.md: проверка сетки, crsTransform, MGRS 35N и запрета scale/stdDev 20м.
    """
    src_path = PROJECT_ROOT / "pipeline" / "export_gee.py"
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    # Inspect top-level constants via AST (without importing earthengine-api).
    # [RU] Проверяем константы верхнего уровня через AST (без импорта earthengine-api)
    consts: dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                consts[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                pass

    assert consts["CRS"] == "EPSG:32635"
    assert int(consts["X_MIN"]) % 30 == 0 and int(consts["X_MIN"]) % 10 == 0
    assert int(consts["Y_MAX"]) % 30 == 0 and int(consts["Y_MAX"]) % 10 == 0
    assert consts["DIMENSIONS"] == "1333x833"

    assert "COPERNICUS/S2_SR_HARMONIZED" in source
    assert 'stringStartsWith("MGRS_TILE", "35")' in source
    assert 'resample("bilinear")' in source

    # Export strictly via crsTransform + dimensions, with no scale/region.
    # [RU] Экспорт строго через crsTransform + dimensions, без scale/region
    export_calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "toDrive"
    ]
    assert len(export_calls) == 1
    kw_names = {kw.arg for kw in export_calls[0].keywords}
    assert {"crs", "crsTransform", "dimensions"}.issubset(kw_names)
    assert "scale" not in kw_names and "region" not in kw_names


def test_parse_osm_pbf_resolve_osmium_missing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr("shutil.which", lambda _: None)
    monkeypatch.setattr("sys.executable", str(tmp_path / "python"))
    with pytest.raises(FileNotFoundError, match="osmium"):
        osm_pbf.resolve_osmium()


def test_docker_and_compose_spec_contract() -> None:
    """SPEC_v3 §6: single FastAPI worker + read-only mounts for artifacts and cost_config.yaml.

    [RU] SPEC_v3 §6: 1 воркер FastAPI + read-only монтирование артефактов и cost_config.yaml.
    """
    compose = yaml.safe_load((PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    svc = compose["services"]["offtrail-router"]
    vols = svc["volumes"]
    assert any("data/artifacts:/app/data/artifacts:ro" in v for v in vols)
    assert any("cost_config.yaml:/app/config/cost_config.yaml:ro" in v for v in vols)

    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "--workers" in dockerfile and '"1"' in dockerfile
