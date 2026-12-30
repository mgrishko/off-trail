"""Unit tests for Stage 1 contracts: schemas, PEP 562 lazy loading, CoordinateMapper, and RoutingEngine.

[RU] Модульные тесты для новых контрактов Stage 1: schemas, PEP 562 lazy loading,
CoordinateMapper, RoutingEngine.
"""

from __future__ import annotations

import logging
import subprocess
import sys

import numpy as np
import pytest
from pydantic import ValidationError

from router import (
    CostConfig,
    RasterLayers,
    RoutingMode,
    SegmentKind,
    classify_route_segments,
    compute_zherep_exposure,
    format_duration_hm,
)
from router.engine import CoordinateMapper, OutOfGridError, RoutingEngine
from tests.conftest import CFG_PATH, PROJECT_ROOT

pytestmark = pytest.mark.unit


def test_lazy_import_does_not_load_numba() -> None:
    """PEP 562: importing router.CostConfig / RasterLayers / build_graph must not eagerly import numba.

    [RU] PEP 562: импорт router.CostConfig / RasterLayers / build_graph не должен подтягивать numba.
    """
    code = (
        "import sys; "
        "from router import CostConfig, RasterLayers, build_graph, compute_impassable_mask; "
        "assert 'numba' not in sys.modules, f'numba eagerly imported: {sys.modules.get(\"numba\")}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


def test_cost_config_validation_and_overrides(base_cost_config) -> None:
    cfg = CostConfig.from_yaml(CFG_PATH)
    assert cfg.tobler.eta_min == pytest.approx(1.0)
    assert cfg.tobler.base_speed_ms == pytest.approx(6.0 / 3.6)
    assert cfg.ml_zherep.w_zherep == pytest.approx(15.0)
    assert cfg.esa_weights[30] == pytest.approx(1.6)

    # with_overrides returns a new frozen instance without mutating the original.
    # [RU] with_overrides возвращает новый frozen-инстанс без мутации исходного
    cfg2 = cfg.with_overrides(w_zherep=30.0, theta_per_hour=3.0, max_passable_slope_deg=30.0)
    assert cfg2.ml_zherep.w_zherep == pytest.approx(30.0)
    assert cfg2.ml_zherep.entropic_risk_theta_per_hour == pytest.approx(3.0)
    assert cfg2.barriers.max_passable_slope_deg == pytest.approx(30.0)
    assert cfg.ml_zherep.w_zherep == pytest.approx(15.0)

    # Invalid values and unknown keys are rejected with ValidationError.
    # [RU] Невалидные значения и неизвестные ключи отклоняются ValidationError
    bad_eta = {**base_cost_config, "tobler": {**base_cost_config["tobler"], "eta_min": 0.0}}
    with pytest.raises(ValidationError):
        CostConfig.model_validate(bad_eta)

    bad_water = {**base_cost_config, "osm": {**base_cost_config["osm"], "water_crossing_penalty_s": -5.0}}
    with pytest.raises(ValidationError):
        CostConfig.model_validate(bad_water)

    extra_key = {**base_cost_config, "unexpected_typo_section": {}}
    with pytest.raises(ValidationError):
        CostConfig.model_validate(extra_key)


def test_raster_layers_validation_and_updates(layers_factory) -> None:
    raw = layers_factory(h=8, w=10)
    rl = RasterLayers.from_dict(raw)
    assert rl.shape == (8, 10)
    assert rl.cell_size_m == pytest.approx(30.0)
    assert rl.crs_str == "EPSG:32635"
    assert rl["dem"].shape == (8, 10)

    # Offline substitution of a binary rule-based (B+) mask via with_updates.
    # [RU] Офлайн-подстановка бинарной маски Rule-based (B+) через with_updates
    rule_mask = np.zeros((8, 10), dtype=np.float32)
    rule_mask[2:5, 3:7] = 1.0
    rl_bplus = rl.with_updates(p_zherep=rule_mask)
    assert float(rl_bplus.p_zherep[3, 4]) == 1.0
    assert float(rl.p_zherep[3, 4]) == 0.0

    # Missing required key.
    # [RU] Отсутствующий ключ
    incomplete = dict(raw)
    incomplete.pop("cliff")
    with pytest.raises(KeyError, match="Missing required raster layer keys"):
        RasterLayers.from_dict(incomplete)

    # NaN in DEM.
    # [RU] NaN в DEM
    bad_nan = dict(raw)
    bad_nan["dem"] = raw["dem"].copy()
    bad_nan["dem"][0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN values detected"):
        RasterLayers.from_dict(bad_nan)

    # Mismatched 2D layer shape.
    # [RU] Несовпадающая форма 2D-слоя
    bad_shape = dict(raw)
    bad_shape["cliff"] = np.zeros((4, 4), dtype=np.bool_)
    with pytest.raises(ValueError, match="has shape"):
        RasterLayers.from_dict(bad_shape)

    # p_zherep > 1.0
    bad_prob = dict(raw)
    bad_prob["p_zherep"] = np.full((8, 10), 1.5, dtype=np.float32)
    with pytest.raises(ValueError, match="p_zherep out of"):
        RasterLayers.from_dict(bad_prob)


def test_routing_engine_heals_stale_component_id_when_barriers_change(
    layers_factory, base_cost_config, caplog: pytest.LogCaptureFixture
) -> None:
    """Ensure RoutingEngine recomputes connectivity when barriers diverge from stale component_id.

    [RU] Если барьеры изменены относительно устаревшего component_id,
    RoutingEngine пересчитывает связность.
    """
    raw = layers_factory(h=12, w=14)
    # Initially the whole grid is passable (component_id == 1); add a solid cliff wall
    # WITHOUT recomputing component_id.
    # [RU] Изначально вся сетка проходима (component_id == 1), добавляем сплошную стену обрывов
    # [RU] БЕЗ пересчёта component_id
    raw["cliff"][:, 6] = True
    assert np.all(raw["component_id"] == 1)

    with caplog.at_level(logging.WARNING):
        engine = RoutingEngine(raw, base_cost_config, warmup_jit=False)

    assert engine.components_recomputed is True
    assert "recomputing 4-connected components" in caplog.text
    assert int(engine.component_id[2, 6]) == 0
    assert int(engine.component_id[2, 2]) != int(engine.component_id[2, 10])

    # Direct check of O(1) unreachability between disconnected components.
    # [RU] Прямая проверка O(1) недостижимости между разделёнными компонентами
    res_disjoint = engine.plan_rc((2, 2), (2, 10), mode=RoutingMode.ML, already_snapped=True)
    assert res_disjoint.reachable is False
    assert res_disjoint.reason is not None and "disconnected" in res_disjoint.reason

    # With a small snap radius, a point cannot jump across the cliff to the other component.
    # [RU] С малым радиусом привязки точка не может перепрыгнуть через обрыв в другую компоненту
    res_far = engine.plan_rc((2, 2), (2, 10), mode=RoutingMode.ML, snap_radius=2)
    assert res_far.reachable is False


def test_coordinate_mapper_4corner_bbox_and_roundtrip(layers_factory) -> None:
    raw = layers_factory(h=100, w=120)
    mapper = CoordinateMapper(raw["affine"], 100, 120)

    for r, c in [(0, 0), (49, 60), (99, 119)]:
        lat, lon = mapper.rc_to_latlon(r, c)
        assert mapper.latlon_to_rc(lat, lon) == (r, c)

    bbox = mapper.bbox_4326()
    (south, west), (north, east) = bbox
    assert south < north and west < east

    # The 4-corner bbox must contain all 4 extreme corner cells of the grid.
    # [RU] 4-угловой bbox обязан содержать все 4 крайние ячейки сетки
    for r, c in [(0, 0), (0, 119), (99, 0), (99, 119)]:
        lat, lon = mapper.rc_to_latlon(r, c)
        assert south <= lat <= north
        assert west <= lon <= east


def test_routing_engine_plan_latlon_theta_cache_and_errors(layers_factory, base_cost_config) -> None:
    raw = layers_factory(h=16, w=16, p_zherep_val=0.35)
    engine = RoutingEngine(raw, base_cost_config, warmup_jit=True, theta_cache_maxsize=2)
    assert engine.components_recomputed is False

    s_ll = tuple(engine.mapper.rc_to_latlon(2, 2))
    g_ll = tuple(engine.mapper.rc_to_latlon(2, 13))

    res_tob = engine.plan_latlon(s_ll, g_ll, mode="tobler")
    res_esa = engine.plan_latlon(s_ll, g_ll, mode="esa")
    res_ml0 = engine.plan_latlon(s_ll, g_ll, mode="ml", theta_per_hour=0.0)
    res_ml2 = engine.plan_latlon(s_ll, g_ll, mode="ml", theta_per_hour=2.0)

    assert all(r.reachable and r.stats is not None for r in (res_tob, res_esa, res_ml0, res_ml2))
    assert res_ml2.smooth_cost_s >= res_ml0.smooth_cost_s >= res_esa.smooth_cost_s >= res_tob.smooth_cost_s

    # Verify the bounded LRU cache for theta (maxsize=2).
    # [RU] Проверка ограниченного LRU-кэша theta (maxsize=2)
    g1 = engine.get_graph(RoutingMode.ML, theta_per_hour=1.0)
    # Quantized to 1.00 -> cache hit.
    # [RU] квантуется до 1.00 -> cache hit
    g1_again = engine.get_graph(RoutingMode.ML, theta_per_hour=1.001)
    assert g1 is g1_again
    _ = engine.get_graph(RoutingMode.ML, theta_per_hour=2.0)
    _ = engine.get_graph(RoutingMode.ML, theta_per_hour=3.0)  # evicts 1.0 | [RU] вытесняет 1.0
    assert list(engine._theta_cache.keys()) == [2.0, 3.0]

    # Coordinates outside grid bounds -> OutOfGridError.
    # [RU] Координаты за пределами сетки -> OutOfGridError
    with pytest.raises(OutOfGridError):
        engine.plan_latlon((50.45, 30.52), g_ll, mode="ml")


def test_analytics_helpers_zherep_exposure_segments_and_duration(layers_factory) -> None:
    raw = layers_factory(h=5, w=9)
    raw["trail"][2, 1:3] = True
    raw["p_zherep"][2, 3:5] = 0.8
    raw["unc_ens"][2, 5:6] = 0.25
    raw["water"][2, 6:7] = True
    raw["slope_max"][2, 7:8] = 30.0

    rows = np.full(8, 2, dtype=np.int32)
    cols = np.arange(1, 9, dtype=np.int32)

    mean_p, zh_m = compute_zherep_exposure(rows, cols, raw, cell_size_m=30.0)
    assert mean_p > 0.0
    # Segment (2,3)->(2,4) has p_mid=0.8; (2,4)->(2,5) has p_mid=0.4 < 0.5.
    # [RU] отрезок (2,3)->(2,4) имеет p_mid=0.8; (2,4)->(2,5) имеет p_mid=0.4 < 0.5
    assert zh_m == pytest.approx(30.0)

    kinds, summary = classify_route_segments(rows, cols, raw, cell_size_m=30.0)
    assert len(kinds) == 7
    assert kinds[0] is SegmentKind.TRAIL
    assert SegmentKind.ZHEREP in kinds
    assert SegmentKind.WATER in kinds
    assert SegmentKind.STEEP in kinds
    assert summary["zherep_p50_m"] == pytest.approx(30.0)
    assert summary["steep_gt25_m"] > 0.0

    assert format_duration_hm(59.6) == "1h 00m"
    assert format_duration_hm(125.4) == "2h 05m"
