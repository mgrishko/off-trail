"""Unit and regression tests for router/cost_model.py and config/cost_config.yaml.

[RU] Модульные и регрессионные тесты для router/cost_model.py и config/cost_config.yaml.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from router.cost_model import (
    DIRS,
    build_graph,
    compute_resistance,
    load_config,
    load_layers,
    snap_to_passable,
)
from tests.conftest import CFG_PATH, ESA_CLASSES, recompute_components

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Contract of config/cost_config.yaml and load_config / load_layers
# [RU] Контракт config/cost_config.yaml и load_config / load_layers
# ---------------------------------------------------------------------------


def test_real_cost_config_contract() -> None:
    """Verify the frozen config/cost_config.yaml contract per SPEC_v3 §5.1.

    [RU] Проверить замороженный контракт config/cost_config.yaml по SPEC_v3 §5.1.
    """
    cfg = load_config(CFG_PATH)
    for section in ("tobler", "barriers", "subalpine", "osm", "esa_weights", "ml_zherep", "smoothing", "warnings"):
        assert section in cfg, f"Missing config section: {section}"

    eta_min = float(cfg["tobler"]["eta_min"])
    assert eta_min == pytest.approx(1.0)
    assert float(cfg["tobler"]["base_speed_kmh"]) == pytest.approx(6.0)
    assert float(cfg["tobler"]["max_speed_ms"]) == pytest.approx(6.0 / 3.6, rel=1e-5)

    assert cfg["barriers"]["cliff_impassable"] is True
    assert cfg["barriers"]["lake_impassable"] is True
    assert cfg["barriers"]["esa_water_impassable"] is False
    assert float(cfg["barriers"]["max_passable_slope_deg"]) == pytest.approx(35.0)
    assert float(cfg["subalpine"]["min_elevation_m"]) == pytest.approx(1200.0)
    assert float(cfg["osm"]["water_crossing_penalty_s"]) >= 0.0

    esa_w = {int(k): float(v) for k, v in cfg["esa_weights"].items()}
    assert set(esa_w.keys()) == set(int(c) for c in ESA_CLASSES)
    assert all(w >= eta_min for w in esa_w.values())

    w_zherep = float(cfg["ml_zherep"]["w_zherep"])
    assert 10.0 <= w_zherep <= 30.0


def test_load_layers_roundtrip(tmp_path: Path, layers_factory) -> None:
    layers = layers_factory(h=6, w=8)
    npz_path = tmp_path / "mini_layers.npz"
    np.savez_compressed(npz_path, **layers)

    loaded = load_layers(npz_path)
    assert set(loaded.keys()) == set(layers.keys())
    assert loaded["dem"].shape == (6, 8)
    assert np.array_equal(loaded["component_id"], layers["component_id"])


# ---------------------------------------------------------------------------
# compute_resistance: modes, ESA fractions, ML domain, OSM overrides, and barriers
# [RU] compute_resistance: режимы, ESA-доли, ML-домен, OSM-приоритет и барьеры
# ---------------------------------------------------------------------------


def test_compute_resistance_rejects_invalid_mode(layers_factory, base_cost_config) -> None:
    layers = layers_factory(h=4, w=4)
    with pytest.raises(ValueError, match="Unsupported routing mode"):
        compute_resistance(layers, base_cost_config, mode="invalid")


def test_compute_resistance_tobler_mode_ignores_surface_and_trails(layers_factory, base_cost_config) -> None:
    layers = layers_factory(h=5, w=5, p_zherep_val=0.9)
    layers["trail"][2, 2] = True
    layers["road"][1, 1] = True

    eta, impassable = compute_resistance(layers, base_cost_config, mode="tobler")
    assert np.allclose(eta, 1.0)
    assert not np.any(impassable)


def test_compute_resistance_esa_weighted_fractions_and_remainder(layers_factory, base_cost_config) -> None:
    layers = layers_factory(h=4, w=4)
    layers["esa_frac"][:] = 0.0
    # Cell (0,0): 50% forest (10 -> 2.1) + 50% shrubland (20 -> 4.5) => 3.3.
    # [RU] Ячейка (0,0): 50% лес (10 -> 2.1) + 50% кустарник (20 -> 4.5) => 3.3
    layers["esa_frac"][0, 0, 0] = 0.5  # code 10
    layers["esa_frac"][1, 0, 0] = 0.5  # code 20
    # Cell (0,1): partial fraction sum 0.6 forest + 0.4 remainder filled with grassland (30 -> 1.6)
    # => 0.6*2.1 + 0.4*1.6 = 1.9.
    # [RU] Ячейка (0,1): неполная сумма долей 0.6 леса + 0.4 остаток дополняется лугом (30 -> 1.6)
    # [RU] => 0.6*2.1 + 0.4*1.6 = 1.9
    layers["esa_frac"][0, 0, 1] = 0.6
    # Cell (1,0): unknown class / zero fractions -> full remainder 1.0 * 1.6 = 1.6.
    # [RU] Ячейка (1,0): неизвестный класс / нулевые доли -> весь остаток 1.0 * 1.6 = 1.6

    eta, _ = compute_resistance(layers, base_cost_config, mode="esa")
    assert eta[0, 0] == pytest.approx(3.3)
    assert eta[0, 1] == pytest.approx(0.6 * 2.1 + 0.4 * 1.6)
    assert eta[1, 0] == pytest.approx(1.6)


def test_compute_resistance_clamps_below_eta_min(layers_factory, base_cost_config) -> None:
    layers = layers_factory(h=4, w=4, default_esa_class=30)
    base_cost_config["esa_weights"][30] = 0.2
    eta, _ = compute_resistance(layers, base_cost_config, mode="esa")
    assert np.all(eta >= float(base_cost_config["tobler"]["eta_min"]))


def test_compute_resistance_ml_subalpine_domain_and_bernoulli_formula(layers_factory, base_cost_config) -> None:
    layers = layers_factory(h=4, w=4, default_esa_class=30)
    w_esa = float(base_cost_config["esa_weights"][30])  # 1.6
    w_zh = float(base_cost_config["ml_zherep"]["w_zherep"])  # 15.0

    layers["subalpine"][:] = True
    layers["subalpine"][3, :] = False  # below 1200 m | [RU] ниже 1200 м
    layers["p_zherep"][0, 0] = 0.0
    layers["p_zherep"][0, 1] = 0.5
    layers["p_zherep"][0, 2] = 1.0
    # Outside the subalpine belt -> must be ignored.
    # [RU] вне субальпики -> должно игнорироваться!
    layers["p_zherep"][3, 0] = 1.0

    eta, _ = compute_resistance(layers, base_cost_config, mode="ml")
    assert eta[0, 0] == pytest.approx(w_esa)
    assert eta[0, 1] == pytest.approx(0.5 * w_esa + 0.5 * w_zh)
    assert eta[0, 2] == pytest.approx(w_zh)
    assert eta[3, 0] == pytest.approx(w_esa)


def test_compute_resistance_osm_trail_and_road_override_flags(layers_factory, base_cost_config) -> None:
    layers = layers_factory(h=4, w=4, p_zherep_val=1.0)
    layers["trail"][1, 1] = True
    layers["road"][2, 2] = True

    eta_on, _ = compute_resistance(layers, base_cost_config, mode="ml")
    assert eta_on[1, 1] == pytest.approx(1.0)
    assert eta_on[2, 2] == pytest.approx(1.0)

    base_cost_config["osm"]["trail_overrides_ml"] = False
    base_cost_config["osm"]["road_overrides_ml"] = False
    eta_off, _ = compute_resistance(layers, base_cost_config, mode="ml")
    assert eta_off[1, 1] == pytest.approx(15.0)
    assert eta_off[2, 2] == pytest.approx(15.0)


def test_compute_resistance_barriers_and_slope_overrides(layers_factory, base_cost_config) -> None:
    layers = layers_factory(h=6, w=6)
    layers["cliff"][0, 0] = True
    layers["trail"][0, 0] = True  # cliff on trail stays a barrier | [RU] обрыв на тропе остаётся барьером!
    layers["lake"][0, 1] = True
    # Rivers are NEVER barriers when esa_water_impassable=False.
    # [RU] река НИКОГДА не барьер при esa_water_impassable=False
    layers["water"][0, 2] = True
    # Boundary of strict > 35° threshold -> passable.
    # [RU] граница строгого > 35° -> проходимо
    layers["slope_max"][1, 0] = 35.0
    layers["slope_max"][1, 1] = 35.01  # > 35° off-trail -> barrier | [RU] > 35° вне тропы -> барьер
    layers["slope_max"][1, 2] = 45.0
    layers["trail"][1, 2] = True  # trail overrides slope barrier | [RU] тропа перекрывает барьер уклона
    layers["slope_max"][1, 3] = 45.0
    layers["road"][1, 3] = True  # road overrides slope barrier | [RU] дорога перекрывает барьер уклона

    _, imp = compute_resistance(layers, base_cost_config, mode="ml")
    assert bool(imp[0, 0]) is True
    assert bool(imp[0, 1]) is True
    assert bool(imp[0, 2]) is False
    assert bool(imp[1, 0]) is False
    assert bool(imp[1, 1]) is True
    assert bool(imp[1, 2]) is False
    assert bool(imp[1, 3]) is False

    # Disable trail/road slope-barrier overrides and cliff/lake barriers.
    # [RU] Отключение перекрытия уклона тропами/дорогами и обрывов/озёр
    base_cost_config["barriers"]["cliff_impassable"] = False
    base_cost_config["barriers"]["lake_impassable"] = False
    base_cost_config["barriers"]["trail_overrides_slope_barrier"] = False
    base_cost_config["barriers"]["road_overrides_slope_barrier"] = False
    _, imp2 = compute_resistance(layers, base_cost_config, mode="ml")
    assert bool(imp2[0, 0]) is False
    assert bool(imp2[0, 1]) is False
    assert bool(imp2[1, 2]) is True
    assert bool(imp2[1, 3]) is True


def test_regression_b3_esa_water_impassable_flag_is_respected(layers_factory, base_cost_config) -> None:
    """Regression B3: esa_water_impassable=True blocks esa_frac_80 >= 0.5 off trails/roads.

    [RU] Регрессия B3: флаг esa_water_impassable=True блокирует esa_frac_80 >= 0.5 вне троп/дорог.
    """
    layers = layers_factory(h=4, w=4)
    idx_80 = int(np.where(ESA_CLASSES == 80)[0][0])
    layers["esa_frac"][:] = 0.0
    layers["esa_frac"][idx_80, 1, 1] = 0.6
    layers["esa_frac"][idx_80, 1, 2] = 0.6
    layers["trail"][1, 2] = True  # trail bridge stays passable | [RU] мост на тропе остаётся проходимым
    layers["esa_frac"][idx_80, 1, 3] = 0.49  # below 0.5 threshold | [RU] ниже порога 0.5

    # With default False, ESA water is passable.
    # [RU] При дефолтном False вода ESA проходима
    _, imp_default = compute_resistance(layers, base_cost_config, mode="esa")
    assert bool(imp_default[1, 1]) is False

    # With True, it becomes an off-trail barrier.
    # [RU] При True становится барьером вне тропы
    base_cost_config["barriers"]["esa_water_impassable"] = True
    _, imp_strict = compute_resistance(layers, base_cost_config, mode="esa")
    assert bool(imp_strict[1, 1]) is True
    assert bool(imp_strict[1, 2]) is False
    assert bool(imp_strict[1, 3]) is False


# ---------------------------------------------------------------------------
# build_graph: Tobler speed, asymmetry, water, corner-cutting, entropic risk measure
# [RU] build_graph: Тоблер, асимметрия, вода, corner-cutting, энтропийный риск
# ---------------------------------------------------------------------------


def test_build_graph_tobler_analytical_asymmetry_and_bounds(layers_factory, base_cost_config) -> None:
    layers = layers_factory(h=3, w=3, dem_val=1500.0)
    # (1,1) -> (1,2): uphill +6 m over 30 m (S = +0.2).
    # (1,1) -> (1,0): optimal downhill -1.5 m over 30 m (S = -0.05) -> v = 6.0 km/h.
    # [RU] (1,1) -> (1,2): подъём +6 м на 30 м (S = +0.2)
    # [RU] (1,1) -> (1,0): оптимальный спуск -1.5 м на 30 м (S = -0.05) -> v = 6.0 км/ч
    layers["dem"][1, 2] = 1506.0
    layers["dem"][1, 0] = 1498.5

    g = build_graph(layers, base_cost_config, mode="tobler")
    ec = g["edge_cost"]
    assert ec.shape == (8, 3, 3)
    assert ec.dtype == np.float32

    # Out-of-bounds edges are strictly inf.
    # [RU] Рёбра за границу сетки строго inf
    up_idx = DIRS.index((-1, 0))
    left_idx = DIRS.index((0, -1))
    right_idx = DIRS.index((0, 1))
    diag_dr_idx = DIRS.index((1, 1))
    assert np.all(np.isinf(ec[up_idx, 0, :]))
    assert np.all(np.isinf(ec[left_idx, :, 0]))

    base_v = 6.0 / 3.6
    # Optimal downhill (S = -0.05): v = base_v => cost = 30 / (6/3.6) = 18.0 s.
    # [RU] Оптимальный спуск (S = -0.05): v = base_v => cost = 30 / (6/3.6) = 18.0 с
    assert ec[left_idx, 1, 1] == pytest.approx(30.0 / base_v, rel=1e-5)

    # Uphill (S = +0.2) vs return downhill (S = -0.2).
    # [RU] Подъём (S = +0.2) vs спуск обратно (S = -0.2)
    v_up = base_v * math.exp(-3.5 * abs(0.2 - (-0.05)))
    v_dn = base_v * math.exp(-3.5 * abs(-0.2 - (-0.05)))
    assert ec[right_idx, 1, 1] == pytest.approx(30.0 / v_up, rel=1e-5)
    assert ec[left_idx, 1, 2] == pytest.approx(30.0 / v_dn, rel=1e-5)
    assert ec[right_idx, 1, 1] > ec[left_idx, 1, 2]

    # Flat diagonal step: length 30*sqrt(2), S=0.
    # [RU] Плоский диагональный шаг: длина 30*sqrt(2), S=0
    v_flat = base_v * math.exp(-3.5 * 0.05)
    assert ec[diag_dr_idx, 1, 1] == pytest.approx(30.0 * math.sqrt(2.0) / v_flat, rel=1e-5)


def test_build_graph_water_entry_penalty_and_bridge_override(layers_factory, base_cost_config) -> None:
    layers = layers_factory(h=3, w=4, dem_val=1500.0)
    layers["water"][1, 1] = True  # unbridged ford | [RU] брод без моста
    layers["water"][1, 2] = True
    layers["trail"][1, 2] = True  # trail bridge | [RU] мост на тропе

    g = build_graph(layers, base_cost_config, mode="esa")
    ec = g["edge_cost"]
    right_idx = DIRS.index((0, 1))
    left_idx = DIRS.index((0, -1))
    penalty = float(base_cost_config["osm"]["water_crossing_penalty_s"])

    # Entering water (1,0) -> (1,1) incurs penalty; exiting (1,1) -> (1,0) does NOT.
    # [RU] Вход (1,0) -> (1,1) несёт штраф, выход (1,1) -> (1,0) НЕ несёт штраф
    assert ec[right_idx, 1, 0] - ec[left_idx, 1, 1] == pytest.approx(penalty, rel=1e-4)
    # Stepping onto a bridge (1,1) -> (1,2) incurs no water penalty.
    # [RU] Вход на мост (1,1) -> (1,2) не несёт водный штраф
    assert g["water_entry_penalty"][1, 1] == pytest.approx(penalty)
    assert g["water_entry_penalty"][1, 2] == pytest.approx(0.0)


def test_build_graph_forbids_diagonal_corner_cutting(layers_factory, base_cost_config) -> None:
    layers = layers_factory(h=4, w=4)
    # Place a cliff at (1, 2); diagonal (1, 1) <-> (2, 2) must be inf (no diagonal corner-cutting).
    # [RU] Ставим обрыв в (1, 2); диагональ (1, 1) <-> (2, 2) обязана быть inf!
    layers["cliff"][1, 2] = True

    g = build_graph(layers, base_cost_config, mode="esa")
    ec = g["edge_cost"]
    dr_idx = DIRS.index((1, 1))
    ul_idx = DIRS.index((-1, -1))
    assert np.isinf(ec[dr_idx, 1, 1])
    assert np.isinf(ec[ul_idx, 2, 2])
    # Orthogonal detour edges (1,1)->(2,1)->(2,2) remain finite.
    # [RU] А ортогональные обходные рёбра (1,1)->(2,1)->(2,2) остаются конечными
    assert np.isfinite(ec[DIRS.index((1, 0)), 1, 1])
    assert np.isfinite(ec[DIRS.index((0, 1)), 2, 1])


def test_build_graph_entropic_risk_limits_monotonicity_and_admissibility(layers_factory, base_cost_config) -> None:
    layers = layers_factory(h=4, w=4, default_esa_class=30)
    layers["p_zherep"][:] = 0.4
    layers["p_zherep"][0, 0] = 0.0
    layers["p_zherep"][0, 1] = 1.0
    layers["trail"][2, 2] = True
    layers["subalpine"][3, :] = False

    with pytest.raises(ValueError, match="theta_per_hour must be >= 0"):
        build_graph(layers, base_cost_config, mode="ml", theta_per_hour=-0.1)

    g0 = build_graph(layers, base_cost_config, mode="ml", theta_per_hour=0.0)
    g_tiny = build_graph(layers, base_cost_config, mode="ml", theta_per_hour=1e-4)
    g2 = build_graph(layers, base_cost_config, mode="ml", theta_per_hour=2.0)
    g10 = build_graph(layers, base_cost_config, mode="ml", theta_per_hour=10.0)

    assert g0["use_entropic"] is False
    assert g2["use_entropic"] is True
    assert "w_esa" in g2 and "apply_ml" in g2

    # Limit as theta -> 0+ matches the risk-neutral cost.
    # [RU] Предел theta -> 0+ совпадает с риск-нейтральной стоимостью
    fin = np.isfinite(g0["edge_cost"])
    assert np.allclose(g_tiny["edge_cost"][fin], g0["edge_cost"][fin], rtol=1e-3)

    # Monotonicity in theta: c(theta=10) >= c(theta=2) >= c(theta=0).
    # [RU] Монотонность по theta: c(theta=10) >= c(theta=2) >= c(theta=0)
    assert np.all(g2["edge_cost"][fin] >= g0["edge_cost"][fin] - 1e-4)
    assert np.all(g10["edge_cost"][fin] >= g2["edge_cost"][fin] - 1e-4)

    # Strictly higher cost for p=0.4 off-trail inside the subalpine belt.
    # [RU] Строгое превышение для p=0.4 в субальпике вне тропы
    r_idx = DIRS.index((0, 1))
    assert g2["edge_cost"][r_idx, 1, 1] > g0["edge_cost"][r_idx, 1, 1]

    # No NaN or overflow even at large theta=20 and steep slope.
    # [RU] Нет NaN/overflow даже при большом theta=20 и крутом уклоне
    layers["dem"][1, 2] = 1510.0
    g20 = build_graph(layers, base_cost_config, mode="ml", theta_per_hour=20.0)
    assert not np.any(np.isnan(g20["edge_cost"]))

    # Outside the subalpine belt, the entropic risk measure leaves edge cost unchanged.
    # [RU] Вне субальпики энтропийный риск не меняет цену ребра
    assert g2["edge_cost"][r_idx, 3, 0] == pytest.approx(g0["edge_cost"][r_idx, 3, 0], rel=1e-6)

    # Heuristic admissibility holds on every finite edge.
    # [RU] Допустимость эвристики на каждом конечном ребре
    max_v = float(g2["max_speed_ms"])
    eta_min = float(g2["eta_min"])
    for d_idx, (dr, dc) in enumerate(DIRS):
        step_m = 30.0 * (math.sqrt(2.0) if (dr != 0 and dc != 0) else 1.0)
        h_lb = step_m * eta_min / max_v
        layer = g2["edge_cost"][d_idx]
        assert np.all(layer[np.isfinite(layer)] >= h_lb - 1e-5)


# ---------------------------------------------------------------------------
# snap_to_passable (including regression B1)
# [RU] snap_to_passable (включая регрессию B1)
# ---------------------------------------------------------------------------


def test_snap_to_passable_exact_nearest_out_of_radius_and_units(layers_factory, base_cost_config) -> None:
    """Regression B1: snap_to_passable returns distance in meters scaled by cell_size_m.

    [RU] Регрессия B1: snap_to_passable возвращает расстояние в метрах с учётом cell_size_m.
    """
    layers = layers_factory(h=10, w=10)
    # 3x3 barrier centered at (5, 5).
    # [RU] Барьер 3x3 вокруг (5, 5)
    layers["cliff"][4:7, 4:7] = True
    comp = recompute_components(layers, base_cost_config)

    # Already passable cell -> 0.0 m offset.
    # [RU] Уже проходимая ячейка -> смещение 0.0 м
    assert snap_to_passable(1, 1, comp) == (1, 1, 0.0)

    # Barrier center (5, 5) is 2 orthogonal pixels away -> 60.0 m at cell_size_m=30.0.
    # [RU] Центр барьера (5, 5) находится на расстоянии 2 пикселей по ортогонали
    # [RU] -> 60.0 м при cell_size_m=30.0
    snapped = snap_to_passable(5, 5, comp, max_radius=5, cell_size_m=30.0)
    assert snapped is not None
    sr, sc, dist_m = snapped
    assert comp[sr, sc] == 1
    assert dist_m == pytest.approx(60.0)

    # With custom cell_size_m=10.0 -> 20.0 m.
    # [RU] С нестандартным cell_size_m=10.0 -> 20.0 м
    snapped_10 = snap_to_passable(5, 5, comp, max_radius=5, cell_size_m=10.0)
    assert snapped_10 is not None and snapped_10[2] == pytest.approx(20.0)

    # Radius too small -> None.
    # [RU] Слишком малый радиус -> None
    assert snap_to_passable(5, 5, comp, max_radius=1) is None

    # Far outside grid bounds -> None without IndexError.
    # [RU] Далеко за границами сетки -> None без IndexError
    assert snap_to_passable(-100, -100, comp, max_radius=5) is None
