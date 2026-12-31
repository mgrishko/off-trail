"""Unit tests for ML statistics/calibration and scientific anti-leakage guards (SPEC_v3 §4, §7.1).

[RU] Модульные тесты статистики/калибровки ML и научные anti-leak гарды (SPEC_v3 §4, §7.1).
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from pipeline import run_step2_ml as ml
from tests.conftest import PROJECT_ROOT

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Calibration and statistical functions (migrated & extended from --mode self-test)
# [RU] Калибровка и статистические функции (перенос и расширение --mode self-test)
# ---------------------------------------------------------------------------


def test_saerens_prior_shift_identity_monotonicity_and_invertibility() -> None:
    p = np.array([0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0], dtype=np.float64)

    # Identity mapping when pi_real == pi_train (for interior probabilities).
    # [RU] Тождество при pi_real == pi_train (для внутренних точек)
    p_mid = p[1:-1]
    assert np.allclose(ml.apply_saerens_prior_shift(p_mid, 0.3, 0.3), p_mid, atol=1e-12)

    # Downward/upward prior-shift correction (Saerens et al., 2002) and strict monotonicity.
    # [RU] Сдвиг вниз/вверх и строгая монотонность
    p_dn = ml.apply_saerens_prior_shift(p_mid, 0.35, 0.10)
    p_up = ml.apply_saerens_prior_shift(p_mid, 0.15, 0.65)
    assert np.all(p_dn < p_mid) and np.all(np.diff(p_dn) > 0)
    assert np.all(p_up > p_mid) and np.all(np.diff(p_up) > 0)

    # Invertibility of prior-shift correction.
    # [RU] Обратимость сдвига
    p_back = ml.apply_saerens_prior_shift(p_dn, 0.10, 0.35)
    assert np.allclose(p_back, p_mid, atol=1e-10)

    # Boundary 0.0 and 1.0 inputs remain finite and strictly inside (0, 1).
    # [RU] Граничные 0.0 и 1.0 остаются конечными и строго в (0, 1)
    p_ext = ml.apply_saerens_prior_shift(p, 0.3, 0.1)
    assert np.all(np.isfinite(p_ext)) and np.all((p_ext > 0.0) & (p_ext < 1.0))


def test_wilson_ci_edges_and_monotonic_width() -> None:
    assert ml.wilson_ci(0, 0) == (0.0, 0.0)
    lo0, hi0 = ml.wilson_ci(0, 10)
    lo1, hi1 = ml.wilson_ci(10, 10)
    assert lo0 == pytest.approx(0.0, abs=1e-12) and 0.0 < hi0 < 0.35
    assert 0.65 < lo1 < 1.0 and hi1 == pytest.approx(1.0, abs=1e-12)

    # Confidence interval narrows as sample size increases.
    # [RU] С ростом выборки ширина интервала сужается
    a1, b1 = ml.wilson_ci(8, 10)
    a2, b2 = ml.wilson_ci(80, 100)
    assert a1 < 0.8 < b1
    assert (b2 - a2) < (b1 - a1)


def test_olofsson_prevalence_exact_and_renormalization() -> None:
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    s = np.array(["A", "A", "A", "A", "B", "B", "B", "B", "B", "B"])
    pi_hat, se_hat = ml.olofsson_prevalence(y, s, {"A": 0.2, "B": 0.8})
    # A: 3/4 = 0.75 * 0.2 = 0.15; B: 0/6 = 0 * 0.8 = 0 => 0.15
    assert pi_hat == pytest.approx(0.15, abs=1e-12)
    assert se_hat == pytest.approx(math.sqrt(0.2**2 * (0.75 * 0.25) / 3.0), abs=1e-12)

    # If one stratum is absent from the sample, remaining weights are renormalized.
    # [RU] Если одна страта отсутствует в выборке, оставшиеся веса перенормируются
    pi_sub, _ = ml.olofsson_prevalence(np.array([1, 0]), np.array(["A", "A"]), {"A": 0.2, "B": 0.8})
    assert pi_sub == pytest.approx(0.5)

    with pytest.raises(ValueError, match="No valid stratum weights"):
        ml.olofsson_prevalence(y, s, {"UNKNOWN": 1.0})


def test_mcnemar_exact_p_cases_and_symmetry() -> None:
    y = np.array([1, 1, 1, 0, 0, 0])
    a = np.array([1, 1, 1, 0, 0, 0])
    b = np.array([0, 0, 0, 0, 0, 0])

    # Identical predictions -> p = 1.0.
    # [RU] Идентичные предсказания -> p = 1.0
    eq = ml.mcnemar_exact_p(y, a, a)
    assert eq["n_discordant"] == 0 and eq["p_exact"] == 1.0

    # Discordant asymmetry + p-value symmetry under swapping (a, b).
    # [RU] Асимметрия + симметрия относительно перестановки (a, b)
    ab = ml.mcnemar_exact_p(y, a, b)
    ba = ml.mcnemar_exact_p(y, b, a)
    assert ab["b_a_only"] == 3 and ab["c_b_only"] == 0 and ab["p_exact"] == pytest.approx(0.25)
    assert ba["b_a_only"] == 0 and ba["c_b_only"] == 3 and ba["p_exact"] == ab["p_exact"]


def test_block_bootstrap_metrics_determinism_and_degenerate_skip() -> None:
    rng = np.random.default_rng(7)
    y = np.array([1] * 20 + [0] * 40)
    p = np.clip(y * 0.65 + rng.uniform(0.0, 0.35, size=60), 0.01, 0.99)
    bl = np.repeat(np.arange(10), 6)

    bb1 = ml.block_bootstrap_metrics(y, p, bl, n_boot=150, seed=42)
    bb2 = ml.block_bootstrap_metrics(y, p, bl, n_boot=150, seed=42)
    assert bb1 == bb2
    assert bb1["pr_auc_ci95"][0] <= bb1["pr_auc_ci95"][1]
    assert bb1["roc_auc_ci95"][0] <= bb1["roc_auc_ci95"][1]
    assert bb1["f2_ci95"][0] <= bb1["f2_ci95"][1]
    assert bb1["n_valid_boot"][0] > 0

    # Single-class labels -> 0 valid bootstrap resamples without crashing.
    # [RU] Если все метки одного класса -> 0 валидных бутстрепов, но без падения
    bb_zero = ml.block_bootstrap_metrics(np.zeros(12, dtype=int), np.full(12, 0.2), np.repeat(np.arange(3), 4), n_boot=20)
    assert bb_zero["n_valid_boot"] == [0] and bb_zero["pr_auc_ci95"] == [0.0, 0.0]


def test_compute_metrics_and_reliability_bins() -> None:
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.0, 0.15, 0.35, 0.65, 0.85, 1.0])
    preds = (p >= 0.5).astype(int)

    m_prob = ml.compute_metrics(y, p, preds)
    assert m_prob["recall"] == 1.0 and m_prob["precision"] == 1.0 and m_prob["pr_auc"] == 1.0
    assert m_prob["log_loss"] is not None and m_prob["brier"] is not None

    m_bin = ml.compute_metrics(y, None, preds, is_binary_only=True)
    assert m_bin["pr_auc"] is None and m_bin["roc_auc"] is None and m_bin["log_loss"] is None

    bins = ml.reliability_bins(y, p, n_bins=5)
    assert len(bins) == 5
    # Boundary values 0.0 and 1.0 are not dropped — bin counts sum to len(y).
    # [RU] Крайние значения 0.0 и 1.0 не теряются — сумма n равна len(y)
    assert sum(int(b["n"]) for b in bins) == len(y)
    assert bins[-1]["bin"].endswith("]")


def test_fit_and_predict_rule_based_recovers_threshold() -> None:
    df = pd.DataFrame(
        {
            "dem": [1300.0, 1600.0, 1700.0, 1750.0, 2050.0, 1650.0],
            "NDVI_sum_mean": [0.85, 0.82, 0.85, 0.60, 0.85, 0.83],
            "NDMI_sum_mean": [0.45, 0.42, 0.45, 0.45, 0.45, 0.20],
        }
    )
    y = np.array([0, 1, 1, 0, 0, 0])
    params = ml.fit_rule_based(df, y)
    preds = ml.predict_rule_based(df, params)
    assert np.array_equal(preds, y)


def test_sha256_file_and_save_geotiff(tmp_path: Path) -> None:
    f = tmp_path / "sample.bin"
    f.write_bytes(b"chornohora")
    h1 = ml.sha256_file(f)
    assert len(h1) == 64 and h1 == ml.sha256_file(f)

    tif = tmp_path / "out.tif"
    arr = np.linspace(0.0, 1.0, 16, dtype=np.float32).reshape(4, 4)
    profile = {
        "driver": "GTiff",
        "height": 4,
        "width": 4,
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:32635",
        "transform": from_origin(300000.0, 5346000.0, 30.0, 30.0),
    }
    ml.save_geotiff(tif, arr, profile)
    with rasterio.open(tif) as src:
        assert src.shape == (4, 4)
        assert np.allclose(src.read(1), arr)


# ---------------------------------------------------------------------------
# Scientific anti-leakage guards (@pytest.mark.ml_guard)
# [RU] Научные anti-leakage гарды (@pytest.mark.ml_guard)
# ---------------------------------------------------------------------------


@pytest.mark.ml_guard
def test_feature_guards_no_clear_obs_and_no_20m_std() -> None:
    """SPEC_v3 §3: exclude clear_obs from ML features; compute stdDev strictly on 10 m bands.

    [RU] SPEC_v3 §3: clear_obs не подаётся в ML; stdDev считается строго по 10-м каналам.
    """
    assert "clear_obs" not in ml.FABDEM_COLS
    assert "clear_obs" not in ml.S2_ONLY_COLS
    assert "clear_obs" not in ml.FULL_ML_COLS
    for step_name, cols in ml.ABLATION_SETS:
        assert "clear_obs" not in cols, f"clear_obs leaked into ablation step {step_name}"

    forbidden_20m = ("B5", "B6", "B7", "B8A", "B11", "B12", "NDMI")
    for col in ml.S2_STD_10M_COLS:
        assert not any(col.startswith(band) for band in forbidden_20m), f"20m stdDev forbidden: {col}"
    assert "dem" not in ml.S2_ONLY_COLS and "slope_deg" not in ml.S2_ONLY_COLS


@pytest.mark.ml_guard
def test_make_splits_spatial_zero_block_leakage() -> None:
    n = 60
    X = np.zeros((n, 3), dtype=np.float32)
    groups = np.repeat(np.arange(10), 6)
    # 5 positive and 5 negative (or mixed) spatial blocks.
    # [RU] 5 положительных и 5 отрицательных блоков (или смешанных)
    y = np.tile([1, 1, 0, 0, 0, 0], 10)

    sp_splits = ml.make_splits(X, y, groups, spatial=True, n_splits=5)
    assert len(sp_splits) == 5
    for tr, va in sp_splits:
        assert set(groups[tr]).isdisjoint(set(groups[va]))

    rnd_splits = ml.make_splits(X, y, groups, spatial=False, n_splits=5)
    assert len(rnd_splits) == 5

    # Too few blocks of a class -> ValueError.
    # [RU] Недостаточно блоков одного класса -> ValueError
    with pytest.raises(ValueError, match="Insufficient blocks"):
        ml.make_splits(X, np.where(groups == 0, 1, 0), groups, spatial=True, n_splits=5)


@pytest.mark.ml_guard
def test_extract_train_dataset_blocks_leakage_caps_pixels_and_drops_outside_subalpine() -> None:
    shape = (20, 20)
    transform = from_origin(300000.0, 5346000.0, 30.0, 30.0)
    # Left half — train block 0; right half — test block 1.
    # [RU] Левая половина — train block 0, правая — test block 1
    blocks = gpd.GeoDataFrame(
        [
            {"block_id": 0, "split": "train", "r0": 0, "r1": 20, "c0": 0, "c1": 10, "geometry": box(300000, 5345400, 300300, 5346000)},
            {"block_id": 1, "split": "test", "r0": 0, "r1": 20, "c0": 10, "c1": 20, "geometry": box(300300, 5345400, 300600, 5346000)},
        ],
        crs="EPSG:32635",
    )

    extract_cols = ml.FULL_ML_COLS + ["clear_obs", "esa_frac_10", "esa_frac_20", "esa_frac_30", "esa_frac_60"]
    features = {k: np.full(shape, 0.5, dtype=np.float32) for k in extract_cols}
    features["dem"] = np.full(shape, 1500.0, dtype=np.float32)
    features["dem"][15:20, :] = 1000.0  # below subalpine belt | [RU] ниже субальпики

    # 1. Spatial leakage: polygon intersects test block -> AssertionError.
    # [RU] 1. Утечка: полигон пересекает test-блок -> AssertionError
    leaking_polys = gpd.GeoDataFrame(
        [{"fid": 99, "class_id": 1, "subtype": "pinus_mugo", "geometry": box(300250, 5345700, 300400, 5345900)}],
        crs="EPSG:32635",
    )
    with pytest.raises(AssertionError, match="LEAKAGE DETECTED"):
        ml.extract_train_dataset(leaking_polys, blocks, features, transform, shape)

    # 2. Valid large polygon (> MAX_PX_PER_POLY pixels, strictly inside train away from test border)
    #    + polygon below 1200 m (dropped) + tiny polygon (< inward buffer).
    # [RU] 2. Корректный большой полигон (> MAX_PX_PER_POLY пикселей, строго внутри train
    # [RU] без касания границы test) + полигон ниже 1200 м (отсеивается) + маленький (< буфер)
    clean_polys = gpd.GeoDataFrame(
        [
            # Large polygon (> MAX_PX_PER_POLY pixels).
            # [RU] большой
            {"fid": 1, "class_id": 1, "subtype": "pinus_mugo", "geometry": box(300000, 5345600, 300280, 5346000)},
            # Below 1200 m (outside subalpine belt).
            # [RU] ниже 1200 м
            {"fid": 2, "class_id": 0, "subtype": "meadow", "geometry": box(300030, 5345400, 300240, 5345550)},
            # Collapses under the -15 m inward buffer.
            # [RU] схлопнется от -15 м
            {"fid": 3, "class_id": 0, "subtype": "tiny", "geometry": box(300050, 5345900, 300070, 5345920)},
        ],
        crs="EPSG:32635",
    )
    df, dropped = ml.extract_train_dataset(clean_polys, blocks, features, transform, shape)
    assert len(df) == ml.MAX_PX_PER_POLY
    assert set(df["fid"].unique()) == {1}
    assert set(dropped) == {2, 3}
    assert (df["block_id"] == 0).all()


@pytest.mark.ml_guard
def test_eval_test_once_refuses_without_confirm_flag_and_never_reads_test(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ensure the golden blind test is NEVER opened without --confirm-one-shot.

    [RU] Золотой тест НИКОГДА не должен открываться без --confirm-one-shot.
    """
    read_called = False

    def _forbid_read(*args, **kwargs):
        nonlocal read_called
        read_called = True
        raise AssertionError("Blind test file must NOT be read without --confirm-one-shot!")

    monkeypatch.setattr(gpd, "read_file", _forbid_read)
    monkeypatch.setattr(pd, "read_csv", _forbid_read)

    with pytest.raises(SystemExit, match="REFUSED"):
        ml.run_eval_test_once("s2_only", confirm_one_shot=False)
    assert read_called is False


@pytest.mark.ml_guard
def test_non_eval_modules_never_reference_blind_test_strata_key() -> None:
    """AST audit: no module except prepare_step2_qgis.py and dataset.py references the test key.

    [RU] AST-аудит: ни один модуль, кроме prepare_step2_qgis.py и dataset.py,
    не содержит ключ теста в исполняемом коде.
    """
    allowed = {"prepare_step2_qgis.py", "dataset.py"}
    checked_dirs = [PROJECT_ROOT / "app", PROJECT_ROOT / "router", PROJECT_ROOT / "pipeline"]
    for d in checked_dirs:
        for py in sorted(d.rglob("*.py")):
            if py.name in allowed:
                continue
            tree = ast.parse(py.read_text(encoding="utf-8"))
            # Collect docstring node IDs so only executable string literals are checked.
            # [RU] Собираем ID узлов-docstring, чтобы проверять только строковые литералы исполняемого кода
            docstring_ids: set[int] = set()
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
                        if isinstance(node.body[0].value.value, str):
                            docstring_ids.add(id(node.body[0].value))

            leaked = [
                node.value
                for node in ast.walk(tree)
                if isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in docstring_ids
                and "test_cells_strata_key" in node.value
            ]
            assert not leaked, f"Executable reference to test_cells_strata_key in {py}: {leaked}"


@pytest.mark.ml_guard
def test_no_hardcoded_local_user_paths() -> None:
    """Ensure no Python module under router/, app/, or pipeline/ hardcodes /Users/mgrishko.

    [RU] Ни один Python-модуль в router/, app/ и pipeline/ (включая legacy)
    не должен содержать локальный путь /Users/mgrishko.
    """
    checked_dirs = [PROJECT_ROOT / "app", PROJECT_ROOT / "router", PROJECT_ROOT / "pipeline"]
    offenders: list[str] = []
    for d in checked_dirs:
        for py in sorted(d.rglob("*.py")):
            text = py.read_text(encoding="utf-8")
            if "/Users/mgrishko" in text:
                offenders.append(str(py.relative_to(PROJECT_ROOT)))
    assert not offenders, f"Hardcoded local user path found in: {offenders}"


# ---------------------------------------------------------------------------
# Stage 3 Data Science & ML architecture tests
# [RU] Тесты рефакторинга ML-пайплайна и исправлений Data Science аудита (Этап 3)
# ---------------------------------------------------------------------------


def test_polygon_balanced_weights_equalize_large_and_small_polygons() -> None:
    """Large (30 px) and small (3 px) polygons receive identical total weight with mean(w) == 1.0."""
    fids = np.array([10] * 30 + [20] * 3 + [30] * 12)
    w = ml.compute_polygon_balanced_weights(fids)
    assert len(w) == len(fids)
    assert float(w.mean()) == pytest.approx(1.0, abs=1e-12)
    assert float(w[fids == 10].sum()) == pytest.approx(float(w[fids == 20].sum()), rel=1e-12)
    assert float(w[fids == 20].sum()) == pytest.approx(float(w[fids == 30].sum()), rel=1e-12)
    assert len(ml.compute_polygon_balanced_weights(np.array([]))) == 0


def test_platt_calibrator_target_smoothing_prevents_explosion_and_cross_fits() -> None:
    """Platt (1999) target smoothing prevents Hauck-Donner slope explosion on separable data."""
    z_sep = np.array([-4.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    y_sep = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=int)

    cal = ml.OOFPlattCalibrator(use_target_smoothing=True).fit(z_sep, y_sep)
    assert 0.0 < cal.a < 10.0
    probs = cal.predict_proba(z_sep)
    assert np.all((probs > 0.0) & (probs < 1.0)) and np.all(np.diff(probs) > 0)

    # Serialization roundtrip + Saerens prior shift consistency
    cal2 = ml.OOFPlattCalibrator.from_dict(cal.to_dict())
    assert np.allclose(cal2.predict_proba(z_sep, pi_real=0.2), cal.predict_proba(z_sep, pi_real=0.2), atol=1e-5)

    # Cross-fit OOF calibration covers every sample without NaN
    rng = np.random.default_rng(11)
    z_cv = np.concatenate([rng.normal(-1.5, 0.8, 30), rng.normal(1.5, 0.8, 30)])
    y_cv = np.array([0] * 30 + [1] * 30)
    groups = np.repeat(np.arange(10), 6)
    splits = ml.make_splits(z_cv.reshape(-1, 1), y_cv, groups, spatial=True, n_splits=5)
    p_oof = ml.OOFPlattCalibrator.cross_fit_oof(z_cv, y_cv, splits)
    assert np.all(np.isfinite(p_oof)) and np.all((p_oof > 0.0) & (p_oof < 1.0))


def test_olofsson_weighted_metrics_and_esa_proxy_excludes_proper_scoring() -> None:
    """Olofsson design weights shift base_rate/metrics; ESA proxy omits log_loss & Brier."""
    y = np.array([1, 1, 0, 0, 0, 0])
    strata = np.array(["HIGH", "HIGH", "LOW", "LOW", "LOW", "LOW"])
    w = ml.build_olofsson_sample_weights(strata, {"HIGH": 0.1, "LOW": 0.9})
    assert float(w.mean()) == pytest.approx(1.0, abs=1e-12)
    assert w[0] < w[2]

    probs = np.array([0.85, 0.75, 0.40, 0.20, 0.15, 0.10])
    preds = (probs >= 0.5).astype(int)
    m_unw = ml.compute_metrics(y, probs, preds)
    m_w = ml.compute_metrics(y, probs, preds, sample_weight=w)
    assert m_w["base_rate"] is not None and m_unw["base_rate"] is not None
    assert m_w["base_rate"] < m_unw["base_rate"]

    m_esa = ml.compute_metrics(y, probs, preds, include_proper_scoring=False, sample_weight=w)
    assert m_esa["pr_auc"] is not None and m_esa["roc_auc"] is not None
    assert m_esa["log_loss"] is None and m_esa["brier"] is None


def test_reliability_bins_bootstrap_ci_and_mixed_density_bins() -> None:
    """Reliability bins return 95% empirical CIs and mixed-density analysis tracks hits/9 monotonically."""
    rng = np.random.default_rng(5)
    n = 50
    probs = np.linspace(0.05, 0.95, n)
    y = (rng.uniform(0.0, 1.0, size=n) < probs).astype(int)
    blocks = np.repeat(np.arange(10), 5)

    bins = ml.reliability_bins(y, probs, n_bins=5, blocks=blocks, n_boot=100, seed=5)
    assert len(bins) == 5
    for b in bins:
        assert b["n"] > 0
        ci = b["emp_rate_ci95"]
        assert isinstance(ci, list) and len(ci) == 2 and 0.0 <= ci[0] <= ci[1] <= 1.0

    hits = np.array([0, 0, 2, 4, 6, 8, 9, 9])
    pred_p = np.array([0.05, 0.10, 0.25, 0.42, 0.65, 0.82, 0.93, 0.97])
    dens = ml.analyze_mixed_density_bins(hits, pred_p)
    assert len(dens["buckets"]) == 4
    assert dens["spearman_rho"] is not None and dens["spearman_rho"] > 0.95


def test_models_zero_eval_serving_skew_collinear_logreg_and_no_catboost_info(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CatBoost creates no catboost_info/, LogReg tunes C on collinear features, inference has 0% skew."""
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(123)
    n = 80
    base = rng.normal(size=(n, 3))
    # Collinear synthetic features (mirroring Sentinel-2 bands)
    X = np.column_stack([base, base[:, 0] * 1.01 + rng.normal(scale=1e-3, size=n), rng.normal(size=(n, 2))]).astype(
        np.float32
    )
    y = (base[:, 0] + 0.8 * base[:, 1] > 0.2).astype(int)
    groups = np.repeat(np.arange(8), 10)
    w = ml.compute_polygon_balanced_weights(np.repeat(np.arange(16), 5))

    # 1. LogReg inner-CV C tuning on collinear features
    lr = ml.LogRegModel(seed=42).fit(X, y, groups=groups, sample_weight=w, spatial=True)
    assert lr.best_c in (0.01, 0.1, 1.0, 10.0)
    lr_p = lr.predict_proba(X)
    assert lr_p.shape == (n,) and np.all((lr_p > 0.0) & (lr_p < 1.0))

    # 2. CatBoost fold + final SGLD model without catboost_info/ side-effects
    m_va, bi = ml.fit_predict_catboost_fold(
        X[:60], y[:60], groups[:60], X[60:], depth=4, l2_leaf_reg=3.0, spatial=True, sample_weight=w[:60], fold_idx=1
    )
    assert m_va.shape == (20,) and bi >= 1

    cb_model = ml.CatBoostZherepModel(depth=4, l2_leaf_reg=3.0, seed=42).fit_final(
        X, y, median_best_iter=20, sample_weight=w
    )
    assert cb_model.iterations == 500
    raw_m = cb_model.predict_raw_margins(X[:10])
    ve_m = cb_model.predict_virtual_ensemble_margins(X[:10], count=10)
    assert raw_m.shape == (10,) and ve_m.shape == (10, 10)
    assert not (tmp_path / "catboost_info").exists()

    # 3. 0% Eval-Serving Skew + illumination (shadow) sanity stratum in predict_subalpine_map
    cal = ml.OOFPlattCalibrator().fit(cb_model.predict_raw_margins(X), y, sample_weight=w)
    shape = (4, 5)
    active_cols = [f"f{i}" for i in range(X.shape[1])]
    feats: dict[str, np.ndarray] = {
        "dem": np.full(shape, 1600.0, dtype=np.float32),
        "clear_obs": np.full(shape, 12.0, dtype=np.float32),
        "esa_frac_10": np.full(shape, 0.2, dtype=np.float32),
        "esa_frac_30": np.full(shape, 0.6, dtype=np.float32),
        "esa_frac_60": np.full(shape, 0.0, dtype=np.float32),
        "cos_i": np.where(np.arange(20).reshape(shape) < 10, 0.55, 0.85).astype(np.float32),
    }
    for i, col in enumerate(active_cols):
        feats[col] = X[:20, i].reshape(shape).astype(np.float32)

    class _StubSuite:
        feature_set = "s2_only"
        features = feats
        dem_profile = {"height": shape[0], "width": shape[1]}
        final_cb = cb_model
        calibrator = cal

    _StubSuite.active_cols = active_cols  # type: ignore[attr-defined]
    p_map, unc_map, _, sanity = ml.predict_subalpine_map(_StubSuite(), pi_real=0.25)  # type: ignore[arg-type]
    expected_p = cal.predict_proba(cb_model.predict_raw_margins(X[:20]), pi_real=0.25).reshape(shape).astype(np.float32)
    assert np.allclose(p_map, expected_p, atol=1e-6)
    assert float(unc_map.min()) >= 0.0
    assert "by_illumination" in sanity and len(sanity["by_illumination"]) == 2
    assert sanity["by_illumination"][0]["px"] == 10 and sanity["by_illumination"][1]["px"] == 10


@pytest.mark.ml_guard
def test_blind_test_vault_freeze_hash_idempotent_and_tamper_proof(tmp_path: Path) -> None:
    """BlindTestVault enforces confirm_one_shot, allows identical rerun, and blocks altered configs."""
    from pipeline.core.paths import ProjectPaths

    paths = ProjectPaths(root=tmp_path)
    paths.qgis_dir.mkdir(parents=True)
    paths.exp1_dir.mkdir(parents=True)

    test_gpkg = paths.qgis_dir / "test_cells_blind_150.gpkg"
    test_key = paths.qgis_dir / "test_cells_strata_key.csv"
    blocks_gpkg = paths.spatial_blocks_gpkg

    gpd.GeoDataFrame(
        [
            {"pt_id": 1, "zherep_hits_0_to_9": 8, "geometry": box(300000, 5345900, 300030, 5345930)},
            {"pt_id": 2, "zherep_hits_0_to_9": 0, "geometry": box(300030, 5345900, 300060, 5345930)},
        ],
        crs="EPSG:32635",
    ).to_file(test_gpkg, driver="GPKG")

    pd.DataFrame(
        [
            {"pt_id": 1, "row": 1, "col": 1, "stratum": "S1", "stratum_weight": 0.3},
            {"pt_id": 2, "row": 1, "col": 2, "stratum": "S2", "stratum_weight": 0.7},
        ]
    ).to_csv(test_key, index=False)

    gpd.GeoDataFrame(
        [{"block_id": 10, "split": "test", "r0": 0, "r1": 5, "c0": 0, "c1": 5, "geometry": box(300000, 5345800, 300150, 5346000)}],
        crs="EPSG:32635",
    ).to_file(blocks_gpkg, driver="GPKG")

    vault = ml.BlindTestVault(paths)
    with pytest.raises(SystemExit, match="REFUSED"):
        vault.unseal_once(confirm_one_shot=False, feature_set="s2_only", grid_shape=(5, 5), model_config_hash="h1")
    assert not vault.lock_path.exists()

    # First authorized unseal creates the freeze lock
    b1 = vault.unseal_once(confirm_one_shot=True, feature_set="s2_only", grid_shape=(5, 5), model_config_hash="h1")
    assert vault.lock_path.exists()
    assert len(b1.y_test) == 2 and b1.y_test.tolist() == [1, 0]

    # Exact idempotent rerun succeeds
    b2 = vault.unseal_once(confirm_one_shot=True, feature_set="s2_only", grid_shape=(5, 5), model_config_hash="h1")
    assert b2.freeze_signature == b1.freeze_signature

    # Altered feature_set or model_config_hash triggers DataLeakageError
    with pytest.raises(ml.DataLeakageError, match="BLIND TEST FREEZE VIOLATION"):
        vault.unseal_once(confirm_one_shot=True, feature_set="full", grid_shape=(5, 5), model_config_hash="h1")
    with pytest.raises(ml.DataLeakageError, match="BLIND TEST FREEZE VIOLATION"):
        vault.unseal_once(confirm_one_shot=True, feature_set="s2_only", grid_shape=(5, 5), model_config_hash="h2")
