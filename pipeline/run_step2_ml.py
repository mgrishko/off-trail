"""Production CLI script for Step 2 (Pipeline 2): ML models, calibration, artifacts, and test protection.

Modes:
  --mode self-test                          Unit tests for statistics/calibration (no test access).
  --mode preview --feature-set s2_only      Full Train run + v0.6 artifact build (NO test access!).
  --mode eval-test-once --confirm-one-shot  One-shot evaluation on the sealed test set -> layers_v1.npz.

Strict rules from SPEC_v3.md / .agents/rules/gis-ml-pipeline.md / experiments.md:
  - clear_obs is excluded from ML features;
  - Platt Scaling (sigmoid) only; Isotonic calibration and ECE are prohibited;
  - CatBoost virtual ensembles (posterior_sampling=True, count=10) -> epistemic uncertainty (unc_ens);
  - test_cells_blind_150.gpkg and test_cells_strata_key.csv are opened ONLY with
    --mode eval-test-once --confirm-one-shot.
  - layers_v0_esa.npz and layers_v0_5_pilot.npz are never overwritten.

[RU]
Боевой CLI-скрипт Шага 2 (Пайплайн 2): ML-модели, калибровка, сборка артефактов и защита теста.

Режимы:
  --mode self-test                          Unit-тесты статистики/калибровки (без чтения теста).
  --mode preview --feature-set s2_only      Полный прогон на Train + сборка v0.6 (БЕЗ чтения теста!).
  --mode eval-test-once --confirm-one-shot  Однократная оценка на закрытом тесте -> layers_v1.npz.

Строгие правила SPEC_v3.md / .agents/rules/gis-ml-pipeline.md / experiments.md:
  - clear_obs исключён из ML-признаков;
  - Platt Scaling (sigmoid), Isotonic и ECE запрещены;
  - виртуальные ансамбли CatBoost (posterior_sampling=True, count=10) -> unc_ens;
  - test_cells_blind_150.gpkg и test_cells_strata_key.csv открываются ТОЛЬКО при
    --mode eval-test-once --confirm-one-shot.
  - layers_v0_esa.npz и layers_v0_5_pilot.npz никогда не перезаписываются.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sqlite3
import sys
import time
import warnings
from pathlib import Path

import catboost as cb
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from scipy.special import expit, logit
from scipy.stats import binomtest
from shapely.ops import unary_union
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    fbeta_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
QGIS_DIR = PROJECT_ROOT / "data" / "qgis"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
ART_DIR = PROJECT_ROOT / "data" / "artifacts"
CFG_PATH = PROJECT_ROOT / "config" / "cost_config.yaml"
COST_MODEL_PY = PROJECT_ROOT / "router" / "cost_model.py"

PILOT_GPKG = QGIS_DIR / "train_polygons_pilot.gpkg"
BLOCKS_GPKG = QGIS_DIR / "spatial_blocks_2km.gpkg"
TEST_GPKG = QGIS_DIR / "test_cells_blind_150.gpkg"
TEST_KEY_CSV = QGIS_DIR / "test_cells_strata_key.csv"

S2_TIF = PROC_DIR / "chornohora_s2_30m.tif"
DEM_TIF = PROC_DIR / "chornohora_fabdem_30m.tif"
ESA_TIF = PROC_DIR / "chornohora_esa_frac_30m.tif"
FABDEM_NPZ = PROC_DIR / "fabdem_derivatives.npz"
OSM_NPZ = PROC_DIR / "osm_masks.npz"

BASE_V0_NPZ = ART_DIR / "layers_v0_esa.npz"
PILOT_V05_REPORT = PROJECT_ROOT / "experiments" / "pilot_ml_40poly" / "cv_report.json"

PREVIEW_DIR = PROJECT_ROOT / "experiments" / "step2_preview"
EXP1_DIR = PROJECT_ROOT / "experiments" / "exp1_ml"

SEED = 42
INNER_BUFFER_M = -15.0
MAX_PX_PER_POLY = 30
SUBALPINE_MIN_M = 1200.0
N_SPLITS = 5
EPS = 1e-6

# Strictly per SPEC_v3.md (clear_obs is excluded from ML features!)
# [RU] Строго по SPEC_v3.md (clear_obs исключён из признаков ML!)
FABDEM_COLS = ["dem", "slope_deg", "aspect_sin", "aspect_cos", "cos_i"]
S2_SUM_MEAN_COLS = [
    "B2_mean", "B3_mean", "B4_mean", "B8_mean", "NDVI_sum_mean",
    "B5_mean", "B6_mean", "B7_mean", "B8A_mean", "B11_mean", "B12_mean", "NDMI_sum_mean",
]
S2_STD_10M_COLS = ["B2_std", "B3_std", "B4_std", "B8_std", "NDVI_sum_std"]
S2_AUTUMN_COLS = ["NDVI_aut_mean", "NDMI_aut_mean", "dNDVI", "dNDMI"]

# 21 features without FABDEM
# [RU] 21 признак без FABDEM
S2_ONLY_COLS = S2_SUM_MEAN_COLS + S2_STD_10M_COLS + S2_AUTUMN_COLS
FULL_ML_COLS = FABDEM_COLS + S2_ONLY_COLS  # 26 features | [RU] 26 признаков

ABLATION_SETS: list[tuple[str, list[str]]] = [
    ("1. FABDEM only", FABDEM_COLS),
    ("2. S2 summer (mean)", S2_SUM_MEAN_COLS),
    ("3. S2 summer (mean) + FABDEM", S2_SUM_MEAN_COLS + FABDEM_COLS),
    ("4. + 10m std", S2_SUM_MEAN_COLS + FABDEM_COLS + S2_STD_10M_COLS),
    ("5. + S2 autumn (full)", FULL_ML_COLS),
    ("6. S2 only (no FABDEM)", S2_ONLY_COLS),
]

RULE_H_MIN = (1450.0, 1500.0, 1550.0)
RULE_H_MAX = (1800.0, 1850.0, 1950.0)
RULE_TAU_NDVI = (0.70, 0.75, 0.78, 0.80, 0.82)
RULE_TAU_NDMI = (0.30, 0.35, 0.40, 0.43)


# ---------------------------------------------------------------------------
# Statistical and calibration functions (unit-tested via --mode self-test)
# [RU] Статистические и калибровочные функции (с unit-тестами в --mode self-test)
# ---------------------------------------------------------------------------

def apply_saerens_prior_shift(probs: np.ndarray, pi_train: float, pi_real: float) -> np.ndarray:
    """Apply analytical logit prior-shift correction (Saerens et al., 2002).

    [RU] Аналитическая поправка логита на сдвиг априорной вероятности (Saerens et al., 2002).
    """
    p = np.clip(np.asarray(probs, dtype=np.float64), EPS, 1.0 - EPS)
    pi_tr = float(np.clip(pi_train, EPS, 1.0 - EPS))
    pi_rl = float(np.clip(pi_real, EPS, 1.0 - EPS))
    delta = np.log((pi_rl * (1.0 - pi_tr)) / (pi_tr * (1.0 - pi_rl)))
    return expit(logit(p) + delta)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute the 95% Wilson confidence interval for binomial proportion k/n.

    [RU] 95% доверительный интервал Уилсона для биномиальной доли k/n.
    """
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def olofsson_prevalence(
    y_true: np.ndarray,
    strata: np.ndarray,
    stratum_weights: dict[str, float],
) -> tuple[float, float]:
    """Estimate true class-1 prevalence (pi_real) and SE using Olofsson et al. (2014) stratified weights.

    Weights are renormalized over the strata actually present (relevant when n < 150).

    [RU]
    Оценка реальной доли класса 1 (pi_real) и SE по стратифицированным весам Olofsson et al. (2014).

    Веса перенормируются по фактически представленным стратам (актуально при n < 150).
    """
    y_arr = np.asarray(y_true, dtype=np.float64)
    s_arr = np.asarray(strata)
    present = [s for s in np.unique(s_arr) if s in stratum_weights and stratum_weights[s] > 0]
    w_sum = sum(stratum_weights[s] for s in present)
    if w_sum <= 0.0:
        raise ValueError("No valid stratum weights for Olofsson prevalence")

    pi_hat = 0.0
    var_hat = 0.0
    for s in present:
        w = stratum_weights[s] / w_sum
        ys = y_arr[s_arr == s]
        n_h = len(ys)
        if n_h == 0:
            continue
        p_h = float(ys.mean())
        pi_hat += w * p_h
        if n_h > 1:
            var_hat += (w * w) * (p_h * (1.0 - p_h)) / (n_h - 1)
    return float(pi_hat), float(math.sqrt(max(0.0, var_hat)))


def mcnemar_exact_p(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, float | int]:
    """Compute exact McNemar test on discordant pairs (b: A right / B wrong, c: A wrong / B right).

    [RU] Точный тест Макнемара по несогласным парам ошибок (b = A прав / B ошибся, c = A ошибся / B прав).
    """
    yt = np.asarray(y_true, dtype=int)
    a_ok = np.asarray(pred_a, dtype=int) == yt
    b_ok = np.asarray(pred_b, dtype=int) == yt
    b = int((a_ok & (~b_ok)).sum())
    c = int(((~a_ok) & b_ok).sum())
    n_disc = b + c
    pval = float(binomtest(b, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return {"b_a_only": b, "c_b_only": c, "n_discordant": n_disc, "p_exact": round(pval, 6)}


def block_bootstrap_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    blocks: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = SEED,
    threshold: float = 0.5,
) -> dict[str, list[float]]:
    """Compute block-bootstrap 95% CI (2.5%, 97.5%) for PR-AUC, ROC-AUC, and F2.

    [RU] Блочный бутстреп 95% CI (2.5%, 97.5%) для PR-AUC, ROC-AUC и F2.
    """
    yt = np.asarray(y_true, dtype=int)
    pr = np.asarray(probs, dtype=np.float64)
    bl = np.asarray(blocks)
    uniq_b = np.unique(bl)
    idx_by_b = {b: np.where(bl == b)[0] for b in uniq_b}
    rng = np.random.default_rng(seed)

    pr_aucs, roc_aucs, f2s = [], [], []
    for _ in range(n_boot):
        samp_b = rng.choice(uniq_b, size=len(uniq_b), replace=True)
        idx = np.concatenate([idx_by_b[b] for b in samp_b])
        yb = yt[idx]
        if len(np.unique(yb)) < 2:
            continue
        pb = pr[idx]
        pr_aucs.append(float(average_precision_score(yb, pb)))
        roc_aucs.append(float(roc_auc_score(yb, pb)))
        f2s.append(float(fbeta_score(yb, (pb >= threshold).astype(int), beta=2, zero_division=0)))

    def q95(vals: list[float]) -> list[float]:
        if not vals:
            return [0.0, 0.0]
        return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]

    return {"pr_auc_ci95": q95(pr_aucs), "roc_auc_ci95": q95(roc_aucs), "f2_ci95": q95(f2s), "n_valid_boot": [len(pr_aucs)]}


def run_self_test() -> None:
    """Run unit tests without accessing the sealed test set.

    [RU] Юнит-тесты без чтения реального теста.
    """
    p = np.array([0.1, 0.3, 0.5, 0.7, 0.9], dtype=np.float64)
    assert np.allclose(p, apply_saerens_prior_shift(p, 0.3, 0.3), atol=1e-12)
    p_dn = apply_saerens_prior_shift(p, 0.3, 0.1)
    assert np.all(p_dn < p) and np.all(np.diff(p_dn) > 0)
    p_up = apply_saerens_prior_shift(p, 0.3, 0.6)
    assert np.all(p_up > p) and np.all(np.diff(p_up) > 0)

    lo, hi = wilson_ci(8, 10)
    assert 0.45 < lo < 0.8 < hi < 0.96
    assert abs(wilson_ci(0, 10)[0]) < 1e-12 and abs(wilson_ci(10, 10)[1] - 1.0) < 1e-12

    y_syn = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    s_syn = np.array(["A", "A", "A", "A", "B", "B", "B", "B", "B", "B"])
    pi_h, se_h = olofsson_prevalence(y_syn, s_syn, {"A": 0.2, "B": 0.8})
    assert abs(pi_h - 0.15) < 1e-9 and se_h > 0.0

    mc = mcnemar_exact_p(np.array([1, 1, 1, 0, 0, 0]), np.array([1, 1, 1, 0, 0, 0]), np.array([0, 0, 0, 0, 0, 0]))
    assert mc["b_a_only"] == 3 and mc["c_b_only"] == 0 and abs(mc["p_exact"] - 0.25) < 1e-6

    rng = np.random.default_rng(7)
    yb = np.array([1] * 20 + [0] * 40)
    pb = np.clip(yb * 0.6 + rng.uniform(0.0, 0.4, size=60), 0.01, 0.99)
    bl = np.repeat(np.arange(10), 6)
    bb = block_bootstrap_metrics(yb, pb, bl, n_boot=200, seed=7)
    assert bb["pr_auc_ci95"][0] <= bb["pr_auc_ci95"][1]
    assert bb["roc_auc_ci95"][0] <= bb["roc_auc_ci95"][1]
    assert bb["f2_ci95"][0] <= bb["f2_ci95"][1]
    assert "clear_obs" not in S2_ONLY_COLS and "clear_obs" not in FULL_ML_COLS
    assert "dem" not in S2_ONLY_COLS and "slope_deg" not in S2_ONLY_COLS
    print("[SELF-TEST OK] Saerens, Wilson CI, Olofsson, McNemar, block bootstrap, feature guards passed.")


# ---------------------------------------------------------------------------
# Data loading and model training
# [RU] Загрузка данных и обучение моделей
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_fids(gpkg_path: Path) -> list[int]:
    conn = sqlite3.connect(f"file:{gpkg_path}?mode=ro", uri=True)
    try:
        cur = conn.cursor()
        tbl = cur.execute(
            "SELECT table_name FROM gpkg_contents WHERE data_type='features' LIMIT 1"
        ).fetchone()[0]
        return [int(r[0]) for r in cur.execute(f'SELECT fid FROM "{tbl}" ORDER BY fid').fetchall()]
    finally:
        conn.close()


def load_rasters() -> tuple[dict[str, np.ndarray], dict]:
    features: dict[str, np.ndarray] = {}
    with rasterio.open(DEM_TIF) as src:
        dem = src.read(1).astype(np.float32)
        dem_profile = src.profile.copy()
        transform = src.transform
        shape = dem.shape
        dem_crs = src.crs
    features["dem"] = dem

    derivs = np.load(FABDEM_NPZ)
    for k in ("slope_deg", "aspect_sin", "aspect_cos", "cos_i"):
        arr = derivs[k].astype(np.float32)
        assert arr.shape == shape and not np.isnan(arr).any(), f"Bad deriv layer {k}"
        features[k] = arr

    with rasterio.open(S2_TIF) as src:
        assert src.crs == dem_crs and src.transform == transform and src.shape == shape
        for idx, desc in enumerate(src.descriptions, start=1):
            if desc:
                features[desc] = src.read(idx).astype(np.float32)

    features["dNDVI"] = (features["NDVI_aut_mean"] - features["NDVI_sum_mean"]).astype(np.float32)
    features["dNDMI"] = (features["NDMI_aut_mean"] - features["NDMI_sum_mean"]).astype(np.float32)

    with rasterio.open(ESA_TIF) as src:
        assert src.crs == dem_crs and src.transform == transform and src.shape == shape
        es_desc = list(src.descriptions)
        for code in (10, 20, 30, 60):
            features[f"esa_frac_{code}"] = src.read(es_desc.index(f"esa_frac_{code}") + 1).astype(np.float32)

    assert "clear_obs" not in FULL_ML_COLS
    for k in set(FULL_ML_COLS + ["clear_obs", "esa_frac_10", "esa_frac_20", "esa_frac_30", "esa_frac_60"]):
        assert k in features and not np.isnan(features[k]).any(), f"Missing/NaN layer {k}"
    return features, dem_profile


def extract_train_dataset(
    polys: gpd.GeoDataFrame,
    blocks: gpd.GeoDataFrame,
    features: dict[str, np.ndarray],
    transform: rasterio.Affine,
    shape: tuple[int, int],
) -> tuple[pd.DataFrame, list[int]]:
    train_blocks = blocks[blocks["split"] == "train"]
    test_blocks = blocks[blocks["split"] == "test"]
    test_union = unary_union(test_blocks.geometry)

    leaking = [int(r["fid"]) for _, r in polys.iterrows() if r.geometry.intersects(test_union)]
    assert not leaking, f"LEAKAGE DETECTED! Polygons intersect test blocks: fids={leaking}"

    block_id_raster = np.full(shape, -1, dtype=np.int32)
    for _, b in train_blocks.iterrows():
        block_id_raster[int(b.r0):int(b.r1), int(b.c0):int(b.c1)] = int(b["block_id"])

    valid_domain = (block_id_raster >= 0) & (features["dem"] >= SUBALPINE_MIN_M)
    rng = np.random.default_rng(SEED)
    extract_cols = FULL_ML_COLS + ["clear_obs", "esa_frac_10", "esa_frac_20", "esa_frac_30", "esa_frac_60"]

    chunks: list[pd.DataFrame] = []
    dropped: list[int] = []
    for _, row in polys.iterrows():
        fid = int(row["fid"])
        geom = row.geometry
        if geom is None or geom.is_empty or not geom.is_valid:
            dropped.append(fid)
            continue
        g_buf = geom.buffer(INNER_BUFFER_M)
        if g_buf.is_empty:
            dropped.append(fid)
            continue
        poly_mask = ~geometry_mask([g_buf], out_shape=shape, transform=transform, all_touched=False)
        rr, cc = np.where(poly_mask & valid_domain)
        if len(rr) == 0:
            dropped.append(fid)
            continue
        if len(rr) > MAX_PX_PER_POLY:
            sel = rng.choice(len(rr), size=MAX_PX_PER_POLY, replace=False)
            rr, cc = rr[sel], cc[sel]

        b_ids = block_id_raster[rr, cc]
        assert (b_ids >= 0).all()
        rec: dict[str, object] = {
            "fid": np.full(len(rr), fid, dtype=np.int32),
            "class_id": np.full(len(rr), int(row["class_id"]), dtype=np.int32),
            "subtype": np.full(len(rr), str(row["subtype"]), dtype=object),
            "block_id": b_ids,
            "row": rr.astype(np.int32),
            "col": cc.astype(np.int32),
        }
        for col in extract_cols:
            rec[col] = features[col][rr, cc]
        chunks.append(pd.DataFrame(rec))

    return pd.concat(chunks, ignore_index=True), dropped


def fit_rule_based(df_tr: pd.DataFrame, y_tr: np.ndarray) -> tuple[float, float, float, float]:
    h = df_tr["dem"].to_numpy()
    ndvi = df_tr["NDVI_sum_mean"].to_numpy()
    ndmi = df_tr["NDMI_sum_mean"].to_numpy()
    best_f2 = -1.0
    best_params = (1500.0, 1850.0, 0.78, 0.35)
    for h_min in RULE_H_MIN:
        for h_max in RULE_H_MAX:
            hm = (h >= h_min) & (h <= h_max)
            for t_ndvi in RULE_TAU_NDVI:
                vm = hm & (ndvi >= t_ndvi)
                for t_ndmi in RULE_TAU_NDMI:
                    pred = vm & (ndmi >= t_ndmi)
                    tp = int((pred & (y_tr == 1)).sum())
                    fp = int((pred & (y_tr == 0)).sum())
                    fn = int((~pred & (y_tr == 1)).sum())
                    denom = 5 * tp + 4 * fn + fp
                    f2 = (5.0 * tp / denom) if denom > 0 else 0.0
                    if f2 > best_f2:
                        best_f2 = f2
                        best_params = (h_min, h_max, t_ndvi, t_ndmi)
    return best_params


def predict_rule_based(df_va: pd.DataFrame, params: tuple[float, float, float, float]) -> np.ndarray:
    h_min, h_max, t_ndvi, t_ndmi = params
    return (
        (df_va["dem"].to_numpy() >= h_min)
        & (df_va["dem"].to_numpy() <= h_max)
        & (df_va["NDVI_sum_mean"].to_numpy() >= t_ndvi)
        & (df_va["NDMI_sum_mean"].to_numpy() >= t_ndmi)
    ).astype(int)


def make_splits(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray, *, spatial: bool, n_splits: int = N_SPLITS, seed: int = SEED
) -> list[tuple[np.ndarray, np.ndarray]]:
    if spatial:
        pos_b = len(np.unique(groups[y == 1]))
        neg_b = len(np.unique(groups[y == 0]))
        eff = min(n_splits, pos_b, neg_b)
        if eff < 2:
            raise ValueError(f"Insufficient blocks for spatial CV: pos={pos_b}, neg={neg_b}")
        sgkf = StratifiedGroupKFold(n_splits=eff)
        splits = list(sgkf.split(X, y, groups))
        for tr, va in splits:
            assert len(set(groups[tr]).intersection(set(groups[va]))) == 0, "Spatial block leakage!"
        return splits
    return list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X, y))


def fit_predict_catboost_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    X_va: np.ndarray,
    *,
    depth: int,
    l2_leaf_reg: float,
    spatial: bool,
    seed: int = SEED,
) -> tuple[np.ndarray, int]:
    model = cb.CatBoostClassifier(
        iterations=600,
        learning_rate=0.05,
        depth=depth,
        l2_leaf_reg=l2_leaf_reg,
        auto_class_weights="Balanced",
        eval_metric="Logloss",
        random_seed=seed,
        thread_count=-1,
        verbose=False,
    )
    inner_split = None
    if spatial:
        pos_b = len(np.unique(g_tr[y_tr == 1]))
        neg_b = len(np.unique(g_tr[y_tr == 0]))
        n_in = min(4, pos_b, neg_b)
        if n_in >= 2:
            for itr, iva in StratifiedGroupKFold(n_splits=n_in).split(X_tr, y_tr, g_tr):
                if len(np.unique(y_tr[itr])) == 2 and len(np.unique(y_tr[iva])) == 2:
                    inner_split = (itr, iva)
                    break
    else:
        for itr, iva in StratifiedKFold(n_splits=4, shuffle=True, random_state=seed).split(X_tr, y_tr):
            if len(np.unique(y_tr[itr])) == 2 and len(np.unique(y_tr[iva])) == 2:
                inner_split = (itr, iva)
                break

    if inner_split is not None:
        itr, iva = inner_split
        model.fit(
            X_tr[itr],
            y_tr[itr],
            eval_set=(X_tr[iva], y_tr[iva]),
            early_stopping_rounds=40,
            use_best_model=True,
            verbose=False,
        )
        best_iter = int(model.get_best_iteration() or 0) + 1
    else:
        model.set_params(iterations=200)
        model.fit(X_tr, y_tr, verbose=False)
        best_iter = 200

    margins = model.predict(X_va, prediction_type="RawFormulaVal")
    return np.asarray(margins, dtype=np.float64), best_iter


def compute_metrics(
    y: np.ndarray,
    probs: np.ndarray | None,
    preds: np.ndarray,
    *,
    is_binary_only: bool = False,
) -> dict[str, float | None]:
    out: dict[str, float | None] = {
        "base_rate": round(float(y.mean()), 4),
        "recall": round(float(recall_score(y, preds, zero_division=0)), 4),
        "precision": round(float(precision_score(y, preds, zero_division=0)), 4),
        "f2": round(float(fbeta_score(y, preds, beta=2, zero_division=0)), 4),
    }
    if is_binary_only or probs is None:
        out.update({"pr_auc": None, "roc_auc": None, "log_loss": None, "brier": None})
    else:
        p = np.clip(probs, EPS, 1.0 - EPS)
        out.update(
            {
                "pr_auc": round(float(average_precision_score(y, p)), 4),
                "roc_auc": round(float(roc_auc_score(y, p)), 4),
                "log_loss": round(float(log_loss(y, p, labels=[0, 1])), 4),
                "brier": round(float(brier_score_loss(y, p)), 4),
            }
        )
    return out


def reliability_bins(y: np.ndarray, probs: np.ndarray, n_bins: int = 5) -> list[dict[str, float | int | str | None]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = ((probs >= lo) & (probs <= hi)) if i == n_bins - 1 else ((probs >= lo) & (probs < hi))
        cnt = int(m.sum())
        rows.append(
            {
                "bin": f"[{lo:.1f}, {hi:.1f}{']' if i == n_bins - 1 else ')'}",
                "n": cnt,
                "mean_pred": round(float(probs[m].mean()), 4) if cnt else None,
                "emp_rate": round(float(y[m].mean()), 4) if cnt else None,
            }
        )
    return rows


def save_geotiff(path: Path, arr: np.ndarray, base_profile: dict) -> None:
    prof = base_profile.copy()
    prof.update(count=1, dtype="float32", compress="deflate", nodata=None)
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr.astype(np.float32), 1)


def verify_router_compatibility(ml_npz_path: Path) -> dict[str, object]:
    """Verify artifact compatibility with router/cost_model.py (bypassing numba in router/__init__.py).

    [RU] Проверка совместимости артефакта с router/cost_model.py (в обход numba в router/__init__.py).
    """
    spec = importlib.util.spec_from_file_location("router_cost_model", COST_MODEL_PY)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    cfg = mod.load_config(CFG_PATH)
    esa_layers = mod.load_layers(BASE_V0_NPZ)
    ml_layers = mod.load_layers(ml_npz_path)

    assert set(ml_layers.keys()) == set(esa_layers.keys()), "Keys mismatch vs layers_v0_esa.npz"
    for k in ("dem", "p_zherep", "unc_ens", "clear_obs"):
        assert not np.isnan(ml_layers[k]).any(), f"NaN in {k}"
    assert ml_layers["p_zherep"].shape == (833, 1133)
    assert float(ml_layers["p_zherep"].min()) >= 0.0 and float(ml_layers["p_zherep"].max()) <= 1.0
    assert float(ml_layers["unc_ens"].min()) >= 0.0

    g_esa = mod.build_graph(esa_layers, cfg, mode="esa")
    g_ml = mod.build_graph(ml_layers, cfg, mode="ml")
    e_esa = g_esa["edge_cost"]
    e_ml = g_ml["edge_cost"]
    finite = np.isfinite(e_esa) & np.isfinite(e_ml)
    gt_cnt = int((e_ml[finite] > e_esa[finite]).sum())
    fin_cnt = int(finite.sum())

    res = {
        "keys": len(ml_layers),
        "shape": list(ml_layers["p_zherep"].shape),
        "nan_count": 0,
        "p_min": round(float(ml_layers["p_zherep"].min()), 6),
        "p_max": round(float(ml_layers["p_zherep"].max()), 6),
        "unc_min": round(float(ml_layers["unc_ens"].min()), 6),
        "unc_max": round(float(ml_layers["unc_ens"].max()), 6),
        "finite_edges": fin_cnt,
        "ml_gt_esa_edges": gt_cnt,
        "ml_gt_esa_share": round(gt_cnt / max(fin_cnt, 1), 4),
    }
    print(
        f"[ROUTER OK] keys={res['keys']}, shape={res['shape']}, 0 NaN, "
        f"ml_edges > esa_edges: {gt_cnt:,} / {fin_cnt:,} ({res['ml_gt_esa_share']:.1%})"
    )
    return res


def fit_train_suite(feature_set: str) -> dict:
    """Run training, CV, calibration, and ensemble fitting STRICTLY on train blocks.

    [RU] Общий прогон обучения/CV/калибровки/ансамблей СТРОГО на train-блоках.
    """
    active_cols = S2_ONLY_COLS if feature_set == "s2_only" else FULL_ML_COLS
    print(f"=== STEP 2 (feature_set={feature_set}, {len(active_cols)} features, clear_obs excluded) ===")

    polys = gpd.read_file(PILOT_GPKG)
    fids = read_fids(PILOT_GPKG)
    polys["fid"] = fids if len(fids) == len(polys) else np.arange(1, len(polys) + 1)
    blocks = gpd.read_file(BLOCKS_GPKG)

    features, dem_profile = load_rasters()
    transform = dem_profile["transform"]
    shape = (dem_profile["height"], dem_profile["width"])

    df, dropped = extract_train_dataset(polys, blocks, features, transform, shape)
    y = (df["class_id"].to_numpy() == 1).astype(int)
    groups = df["block_id"].to_numpy()
    X_all = df[active_cols].to_numpy(dtype=np.float32)

    print(
        f"Polygons: loaded={len(polys)}, used={df['fid'].nunique()} (dropped: {dropped}), "
        f"blocks={df['block_id'].nunique()} (pos={df.loc[y==1, 'block_id'].nunique()}, neg={df.loc[y==0, 'block_id'].nunique()}), "
        f"px={len(df)} (pos={int(y.sum())}, {y.mean():.1%})"
    )

    sp_splits = make_splits(X_all, y, groups, spatial=True, n_splits=N_SPLITS)
    rnd_splits = make_splits(X_all, y, groups, spatial=False, n_splits=N_SPLITS)

    # 1. Tune CatBoost (depth in {4,6}, l2 in {3,10}) using Spatial OOF
    # [RU] 1. Подбор CatBoost (depth in {4,6}, l2 in {3,10}) по Spatial OOF
    print(f"\n=== 1. CatBoost GRID SEARCH (Spatial {len(sp_splits)}-fold GroupKFold, {feature_set}) ===")
    cb_grid_rows = []
    best_cfg = None
    best_key = (-1.0, -1e9)
    best_sp_margins = None
    best_iters = None
    for depth in (4, 6):
        for l2_reg in (3.0, 10.0):
            oof_m = np.full(len(y), np.nan, dtype=np.float64)
            fold_iters = []
            for tr, va in sp_splits:
                m_va, bi = fit_predict_catboost_fold(
                    X_all[tr], y[tr], groups[tr], X_all[va],
                    depth=depth, l2_leaf_reg=l2_reg, spatial=True,
                )
                oof_m[va] = m_va
                fold_iters.append(bi)
            p_oof = expit(oof_m)
            met = compute_metrics(y, p_oof, (p_oof >= 0.5).astype(int))
            key = (float(met["pr_auc"]), -float(met["log_loss"]))
            cb_grid_rows.append({"depth": depth, "l2_leaf_reg": l2_reg, "med_iter": int(np.median(fold_iters)), **met})
            if key > best_key:
                best_key = key
                best_cfg = {"depth": depth, "l2_leaf_reg": l2_reg}
                best_sp_margins = oof_m.copy()
                best_iters = fold_iters
    print(pd.DataFrame(cb_grid_rows).to_string(index=False))
    median_best_iter = int(np.median(best_iters))
    print(f"Selected: {best_cfg}, median_best_iter={median_best_iter}")

    # 2. Compare 5 models (Spatial vs Random CV)
    # [RU] 2. Сравнение 5 моделей (Spatial vs Random CV)
    print(f"\n=== 2. COMPARISON OF 5 MODELS (Spatial vs Random CV) ===")
    model_rows = []
    rule_fold_params = []
    esa20 = df["esa_frac_20"].to_numpy(dtype=np.float64)
    model_rows.append(
        {"model": "ESA Proxy (Shrub 20)", "cv": "deterministic", **compute_metrics(y, esa20, (esa20 >= 0.5).astype(int))}
    )
    esa_hi = np.where(df["dem"].to_numpy() >= 1500.0, df["esa_frac_10"].to_numpy() + esa20, 0.0)
    model_rows.append(
        {
            "model": "ESA Proxy (Tree+Shrub h>=1500)",
            "cv": "deterministic",
            **compute_metrics(y, np.clip(esa_hi, 0.0, 1.0), (esa_hi >= 0.5).astype(int)),
        }
    )

    for cv_name, splits, is_sp in (("Spatial", sp_splits, True), ("Random", rnd_splits, False)):
        rb_pred = np.zeros(len(y), dtype=int)
        for tr, va in splits:
            params = fit_rule_based(df.iloc[tr], y[tr])
            if is_sp:
                rule_fold_params.append(params)
            rb_pred[va] = predict_rule_based(df.iloc[va], params)
        model_rows.append({"model": "Rule-based Baseline", "cv": cv_name, **compute_metrics(y, None, rb_pred, is_binary_only=True)})

        lr_prob = np.zeros(len(y), dtype=np.float64)
        for tr, va in splits:
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED),
            )
            clf.fit(X_all[tr], y[tr])
            lr_prob[va] = clf.predict_proba(X_all[va])[:, 1]
        model_rows.append({"model": "LogReg (L2)", "cv": cv_name, **compute_metrics(y, lr_prob, (lr_prob >= 0.5).astype(int))})

        rf_prob = np.zeros(len(y), dtype=np.float64)
        for tr, va in splits:
            clf = RandomForestClassifier(
                n_estimators=300, max_depth=8, min_samples_leaf=3,
                class_weight="balanced_subsample", random_state=SEED, n_jobs=-1,
            )
            clf.fit(X_all[tr], y[tr])
            rf_prob[va] = clf.predict_proba(X_all[va])[:, 1]
        model_rows.append({"model": "RandomForest", "cv": cv_name, **compute_metrics(y, rf_prob, (rf_prob >= 0.5).astype(int))})

        if is_sp:
            cb_prob = expit(best_sp_margins)
        else:
            cb_m_rnd = np.full(len(y), np.nan, dtype=np.float64)
            for tr, va in splits:
                m_va, _ = fit_predict_catboost_fold(
                    X_all[tr], y[tr], groups[tr], X_all[va],
                    depth=best_cfg["depth"], l2_leaf_reg=best_cfg["l2_leaf_reg"], spatial=False,
                )
                cb_m_rnd[va] = m_va
            cb_prob = expit(cb_m_rnd)
        model_rows.append(
            {
                "model": f"CatBoost (d={best_cfg['depth']}, l2={best_cfg['l2_leaf_reg']:.0f})",
                "cv": cv_name,
                **compute_metrics(y, cb_prob, (cb_prob >= 0.5).astype(int)),
            }
        )
    print(pd.DataFrame(model_rows).to_string(index=False))

    # 3. 6-step Ablation Study (Spatial CV)
    # [RU] 3. 6-шаговая Ablation Study (Spatial CV)
    print("\n=== 3. ABLATION STUDY (CatBoost, Spatial GroupKFold) ===")
    ablation_rows = []
    for name, cols in ABLATION_SETS:
        X_sub = df[cols].to_numpy(dtype=np.float32)
        oof_m = np.full(len(y), np.nan, dtype=np.float64)
        for tr, va in sp_splits:
            m_va, _ = fit_predict_catboost_fold(
                X_sub[tr], y[tr], groups[tr], X_sub[va],
                depth=best_cfg["depth"], l2_leaf_reg=best_cfg["l2_leaf_reg"], spatial=True,
            )
            oof_m[va] = m_va
        p_oof = expit(oof_m)
        ablation_rows.append({"step": name, "k": len(cols), **compute_metrics(y, p_oof, (p_oof >= 0.5).astype(int))})
    print(pd.DataFrame(ablation_rows).to_string(index=False))

    # 4. Learning Curve (25/50/75/100% of polygons)
    # [RU] 4. Learning Curve (25/50/75/100% полигонов)
    print(f"\n=== 4. LEARNING CURVE (CatBoost, {feature_set}) ===")
    poly_meta = df.groupby("fid", as_index=False).agg(class_id=("class_id", "first"))
    pos_fids = poly_meta.loc[poly_meta["class_id"] == 1, "fid"].to_numpy()
    neg_fids = poly_meta.loc[poly_meta["class_id"] != 1, "fid"].to_numpy()
    lc_rows = []
    for frac in (0.25, 0.50, 0.75, 1.00):
        seeds_to_run = (SEED,) if frac == 1.0 else (42, 43, 44)
        pr_list, roc_list, f2_list, n_polys_list, n_px_list = [], [], [], [], []
        skipped = 0
        for sd in seeds_to_run:
            if frac == 1.0:
                sel_fids = np.concatenate([pos_fids, neg_fids])
            else:
                r = np.random.default_rng(sd)
                np_k = max(3, int(round(len(pos_fids) * frac)))
                nn_k = max(3, int(round(len(neg_fids) * frac)))
                sel_fids = np.concatenate([
                    r.choice(pos_fids, size=min(np_k, len(pos_fids)), replace=False),
                    r.choice(neg_fids, size=min(nn_k, len(neg_fids)), replace=False),
                ])
            sub_df = df[df["fid"].isin(sel_fids)].reset_index(drop=True)
            ys = (sub_df["class_id"].to_numpy() == 1).astype(int)
            gs = sub_df["block_id"].to_numpy()
            Xs = sub_df[active_cols].to_numpy(dtype=np.float32)
            if len(np.unique(gs[ys == 1])) < 3 or len(np.unique(gs[ys == 0])) < 3:
                skipped += 1
                continue
            splits_lc = make_splits(Xs, ys, gs, spatial=True, n_splits=5, seed=sd)
            oof_m = np.full(len(ys), np.nan, dtype=np.float64)
            for tr, va in splits_lc:
                m_va, _ = fit_predict_catboost_fold(
                    Xs[tr], ys[tr], gs[tr], Xs[va],
                    depth=best_cfg["depth"], l2_leaf_reg=best_cfg["l2_leaf_reg"], spatial=True, seed=sd,
                )
                oof_m[va] = m_va
            p_oof = expit(oof_m)
            pr_list.append(float(average_precision_score(ys, p_oof)))
            roc_list.append(float(roc_auc_score(ys, p_oof)))
            f2_list.append(float(fbeta_score(ys, (p_oof >= 0.5).astype(int), beta=2, zero_division=0)))
            n_polys_list.append(int(sub_df["fid"].nunique()))
            n_px_list.append(int(len(sub_df)))
        lc_rows.append(
            {
                "frac": f"{int(frac * 100)}%",
                "runs_ok": len(pr_list),
                "skipped": skipped,
                "mean_polys": round(float(np.mean(n_polys_list)), 1) if n_polys_list else 0.0,
                "mean_px": round(float(np.mean(n_px_list)), 1) if n_px_list else 0.0,
                "pr_auc_mean": round(float(np.mean(pr_list)), 4) if pr_list else None,
                "pr_auc_std": round(float(np.std(pr_list)), 4) if pr_list else None,
                "roc_auc_mean": round(float(np.mean(roc_list)), 4) if roc_list else None,
                "f2_mean": round(float(np.mean(f2_list)), 4) if f2_list else None,
            }
        )
    print(pd.DataFrame(lc_rows).to_string(index=False))

    # 5. OOF Platt Scaling (sigmoid, no ECE)
    # [RU] 5. OOF Platt Scaling (sigmoid, без ECE)
    print("\n=== 5. CatBoost CALIBRATION (OOF Platt Scaling, no ECE) ===")
    p_raw = expit(best_sp_margins)
    platt = LogisticRegression(C=1e9, solver="lbfgs", max_iter=1000)
    platt.fit(best_sp_margins.reshape(-1, 1), y)
    platt_a = float(platt.coef_[0, 0])
    platt_b = float(platt.intercept_[0])
    assert platt_a > 0.0, f"Unexpected negative Platt slope: {platt_a}"
    p_cal = expit(platt_a * best_sp_margins + platt_b)
    pi_train = float(y.mean())

    cal_before = {
        "stage": "Raw CatBoost OOF",
        "log_loss": round(float(log_loss(y, np.clip(p_raw, EPS, 1 - EPS))), 4),
        "brier": round(float(brier_score_loss(y, p_raw)), 4),
        "pr_auc": round(float(average_precision_score(y, p_raw)), 4),
    }
    cal_after = {
        "stage": "After OOF Platt (pi_real=pi_train)",
        "log_loss": round(float(log_loss(y, np.clip(p_cal, EPS, 1 - EPS))), 4),
        "brier": round(float(brier_score_loss(y, p_cal)), 4),
        "pr_auc": round(float(average_precision_score(y, p_cal)), 4),
    }
    print(f"Platt: a={platt_a:.4f}, b={platt_b:.4f}, pi_train={pi_train:.4f}")
    print(pd.DataFrame([cal_before, cal_after]).to_string(index=False))
    rel_before = reliability_bins(y, p_raw, n_bins=5)
    rel_after = reliability_bins(y, p_cal, n_bins=5)

    # 6. Fit final models on full train set (for potential eval-test-once and map inference)
    # [RU] 6. Финальные модели на полном train (для возможного eval-test-once и карты)
    final_iters = max(median_best_iter, 200)
    print(f"\n=== 6. TRAINING FINAL CatBoost (posterior_sampling=True, iterations={final_iters}) ===")
    final_cb = cb.CatBoostClassifier(
        iterations=final_iters,
        learning_rate=0.05,
        depth=best_cfg["depth"],
        l2_leaf_reg=best_cfg["l2_leaf_reg"],
        auto_class_weights="Balanced",
        posterior_sampling=True,
        random_seed=SEED,
        thread_count=-1,
        verbose=False,
    )
    final_cb.fit(X_all, y, verbose=False)
    fi = final_cb.get_feature_importance()
    top_fi = sorted(zip(active_cols, fi), key=lambda x: x[1], reverse=True)[:10]
    print("Top-10 feature importances: " + ", ".join(f"{c}={v:.1f}" for c, v in top_fi))

    # Fit final LogReg / RF / Rule-based models for eval-test-once
    # [RU] Обучаем финальные LogReg / RF / Rule-based для eval-test-once
    final_lr = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED),
    )
    final_lr.fit(X_all, y)
    final_rf = RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=3,
        class_weight="balanced_subsample", random_state=SEED, n_jobs=-1,
    )
    final_rf.fit(X_all, y)
    final_rule_params = fit_rule_based(df, y)

    return {
        "feature_set": feature_set,
        "active_cols": active_cols,
        "features": features,
        "dem_profile": dem_profile,
        "polys_total": int(len(polys)),
        "df": df,
        "dropped": dropped,
        "y": y,
        "pi_train": pi_train,
        "cb_grid_rows": cb_grid_rows,
        "best_cfg": best_cfg,
        "median_best_iter": median_best_iter,
        "final_iters": final_iters,
        "model_rows": model_rows,
        "rule_fold_params": rule_fold_params,
        "final_rule_params": final_rule_params,
        "ablation_rows": ablation_rows,
        "lc_rows": lc_rows,
        "platt_a": platt_a,
        "platt_b": platt_b,
        "cal_before": cal_before,
        "cal_after": cal_after,
        "rel_before": rel_before,
        "rel_after": rel_after,
        "top_fi": top_fi,
        "final_cb": final_cb,
        "final_lr": final_lr,
        "final_rf": final_rf,
    }


def predict_subalpine_map(suite: dict, *, pi_real: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    features = suite["features"]
    active_cols = suite["active_cols"]
    shape = (suite["dem_profile"]["height"], suite["dem_profile"]["width"])
    subalpine = features["dem"] >= SUBALPINE_MIN_M
    n_sub = int(subalpine.sum())

    print(f"\nVirtual ensemble inference (count=10) on subalpine belt: {n_sub:,} px ...")
    X_grid_sub = np.column_stack([features[col][subalpine] for col in active_cols]).astype(np.float32)
    ve = suite["final_cb"].virtual_ensembles_predict(
        X_grid_sub, prediction_type="VirtEnsembles", virtual_ensembles_count=10
    )
    ve_margins = np.squeeze(ve, axis=-1) if ve.ndim == 3 else ve
    assert ve_margins.shape == (n_sub, 10)

    p_ens = expit(suite["platt_a"] * ve_margins + suite["platt_b"])
    if pi_real is not None and abs(pi_real - suite["pi_train"]) > 1e-9:
        p_ens = apply_saerens_prior_shift(p_ens, suite["pi_train"], pi_real)

    p_zherep = np.zeros(shape, dtype=np.float32)
    unc_ens = np.zeros(shape, dtype=np.float32)
    p_zherep[subalpine] = p_ens.mean(axis=1).astype(np.float32)
    unc_ens[subalpine] = p_ens.std(axis=1).astype(np.float32)
    clear_obs = features["clear_obs"].astype(np.float32)
    assert not np.isnan(p_zherep).any() and not np.isnan(unc_ens).any() and not np.isnan(clear_obs).any()

    p_s = p_zherep[subalpine]
    u_s = unc_ens[subalpine]
    d_s = features["dem"][subalpine]
    t_s = features["esa_frac_10"][subalpine]
    g_s = features["esa_frac_30"][subalpine]
    b_s = features["esa_frac_60"][subalpine]

    map_global = {
        "subalpine_px": n_sub,
        "share_p_ge_05": round(float((p_s >= 0.5).mean()), 4),
        "share_p_ge_08": round(float((p_s >= 0.8).mean()), 4),
        "mean_p": round(float(p_s.mean()), 4),
        "mean_unc": round(float(u_s.mean()), 4),
        "share_unc_ge_015": round(float((u_s >= 0.15).mean()), 4),
        "clear_obs_min": float(clear_obs[subalpine].min()),
        "clear_obs_p50": float(np.median(clear_obs[subalpine])),
    }
    elev_rows = []
    for lbl, lo, hi in [
        ("1200-1400 m", 1200, 1400),
        ("1400-1500 m", 1400, 1500),
        ("1500-1650 m", 1500, 1650),
        ("1650-1850 m", 1650, 1850),
        (">=1850 m", 1850, 3000),
    ]:
        m = (d_s >= lo) & (d_s < hi)
        if m.any():
            elev_rows.append(
                {
                    "belt": lbl,
                    "px": int(m.sum()),
                    "mean_p": round(float(p_s[m].mean()), 4),
                    "p>=0.5": round(float((p_s[m] >= 0.5).mean()), 4),
                    "p>=0.8": round(float((p_s[m] >= 0.8).mean()), 4),
                    "mean_unc": round(float(u_s[m].mean()), 4),
                }
            )
    esa_rows = []
    for lbl, m in [
        ("ESA Tree (10) >= 0.8", t_s >= 0.8),
        ("ESA Grass (30) >= 0.8", g_s >= 0.8),
        ("ESA Bare/Scree (60) >= 0.5", b_s >= 0.5),
    ]:
        if m.any():
            esa_rows.append(
                {
                    "stratum": lbl,
                    "px": int(m.sum()),
                    "mean_p": round(float(p_s[m].mean()), 4),
                    "p>=0.5": round(float((p_s[m] >= 0.5).mean()), 4),
                    "p>=0.8": round(float((p_s[m] >= 0.8).mean()), 4),
                    "mean_unc": round(float(u_s[m].mean()), 4),
                }
            )
        else:
            esa_rows.append({"stratum": lbl, "px": 0, "mean_p": None, "p>=0.5": None, "p>=0.8": None, "mean_unc": None})

    print(
        f"\n=== 7. SUBALPINE BELT SANITY CHECK ({suite['feature_set']}) ===\n"
        f"p>=0.5: {map_global['share_p_ge_05']:.1%} | p>=0.8: {map_global['share_p_ge_08']:.1%} | "
        f"mean(p)={map_global['mean_p']:.3f} | unc>=0.15: {map_global['share_unc_ge_015']:.1%}"
    )
    print("By elevation belt:")
    print(pd.DataFrame(elev_rows).to_string(index=False))
    print("By ESA class:")
    print(pd.DataFrame(esa_rows).to_string(index=False))
    return p_zherep, unc_ens, clear_obs, {"global": map_global, "by_elevation": elev_rows, "by_esa": esa_rows}


def write_layers_and_manifest(
    *,
    npz_path: Path,
    manifest_path: Path,
    version: str,
    suite: dict,
    p_zherep: np.ndarray,
    unc_ens: np.ndarray,
    clear_obs: np.ndarray,
    test_evaluated: bool,
    test_n: int | None,
    pi_real: float | None,
) -> float:
    with np.load(BASE_V0_NPZ, allow_pickle=False) as base_data:
        payload = {k: base_data[k] for k in base_data.files}
    payload["p_zherep"] = p_zherep
    payload["unc_ens"] = unc_ens
    payload["clear_obs"] = clear_obs
    np.savez_compressed(npz_path, **payload)
    size_mb = npz_path.stat().st_size / (1024 * 1024)

    tf = suite["dem_profile"]["transform"]
    manifest = {
        "version": version,
        "test_evaluated": test_evaluated,
        "n_test_cells": test_n,
        "feature_set": suite["feature_set"],
        "n_features": len(suite["active_cols"]),
        "features": suite["active_cols"],
        "clear_obs_in_ml": False,
        "grid": {
            "crs": "EPSG:32635",
            "width": int(suite["dem_profile"]["width"]),
            "height": int(suite["dem_profile"]["height"]),
            "crsTransform": [float(tf.a), float(tf.b), float(tf.c), float(tf.d), float(tf.e), float(tf.f)],
        },
        "sentinel2": {
            "collection": "COPERNICUS/S2_SR_HARMONIZED + Cloud Score+",
            "seasons": [2024, 2025, 2026],
            "ndmi_formula": "(B8 - B11) / (B8 + B11)",
        },
        "model": {
            "type": "CatBoostClassifier (posterior_sampling=True, virtual_ensembles_count=10)",
            "hyperparams": suite["best_cfg"],
            "final_iterations": suite["final_iters"],
            "calibration": "OOF Platt Scaling (sigmoid) + Saerens et al. (2002) prior shift",
            "platt_a": round(suite["platt_a"], 6),
            "platt_b": round(suite["platt_b"], 6),
            "pi_train": round(suite["pi_train"], 6),
            "pi_real_used": round(pi_real if pi_real is not None else suite["pi_train"], 6),
        },
        "train_summary": {
            "n_polygons_used": int(suite["df"]["fid"].nunique()),
            "n_blocks": int(suite["df"]["block_id"].nunique()),
            "n_pixels": int(len(suite["df"])),
            "dropped_fids": suite["dropped"],
        },
        "source_sha256": {
            "chornohora_s2_30m.tif": sha256_file(S2_TIF),
            "chornohora_fabdem_30m.tif": sha256_file(DEM_TIF),
            "chornohora_esa_frac_30m.tif": sha256_file(ESA_TIF),
            "osm_masks.npz": sha256_file(OSM_NPZ),
            "train_polygons_pilot.gpkg": sha256_file(PILOT_GPKG),
        },
        "artifact_npz": str(npz_path.relative_to(PROJECT_ROOT)),
        "artifact_npz_mb": round(size_mb, 2),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return size_mb


def run_preview(feature_set: str) -> None:
    t0 = time.perf_counter()
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 220)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    suite = fit_train_suite(feature_set)
    p_zherep, unc_ens, clear_obs, sanity = predict_subalpine_map(suite, pi_real=suite["pi_train"])

    # Compare against v0.5 (full+FABDEM) if the pilot report exists
    # [RU] Сравнение с v0.5 (full+FABDEM), если отчёт пилота есть
    v05_cmp = None
    if PILOT_V05_REPORT.exists():
        v05 = json.loads(PILOT_V05_REPORT.read_text(encoding="utf-8"))
        v05_elev = {r["belt"]: r for r in v05["full_map_sanity"]["by_elevation"]}
        v05_esa = {r["stratum"]: r for r in v05["full_map_sanity"]["by_esa"]}
        print("\n=== 8. COMPARISON: v0.6 (s2_only) vs v0.5 (full+FABDEM) BY ELEVATION BELT ===")
        cmp_rows = []
        for r in sanity["by_elevation"]:
            old = v05_elev.get(r["belt"], {})
            cmp_rows.append(
                {
                    "belt": r["belt"],
                    "v05_full_p>=0.5": old.get("p>=0.5"),
                    "v06_s2_p>=0.5": r["p>=0.5"],
                    "v05_mean_p": old.get("mean_p"),
                    "v06_mean_p": r["mean_p"],
                }
            )
        print(pd.DataFrame(cmp_rows).to_string(index=False))
        v05_cmp = {
            "v05_global": v05["full_map_sanity"]["global"],
            "v05_by_esa": v05_esa,
            "elevation_compare": cmp_rows,
        }

    tag = "s2only" if feature_set == "s2_only" else "full"
    npz_path = ART_DIR / f"layers_v0_6_{tag}.npz"
    manifest_path = ART_DIR / f"manifest_v0_6_{tag}.json"
    prob_tif = PREVIEW_DIR / "p_zherep_v0_6.tif"
    unc_tif = PREVIEW_DIR / "unc_ens_v0_6.tif"
    report_json = PREVIEW_DIR / "step2_preview_report.json"

    size_mb = write_layers_and_manifest(
        npz_path=npz_path,
        manifest_path=manifest_path,
        version=f"v0.6-{tag}-preview",
        suite=suite,
        p_zherep=p_zherep,
        unc_ens=unc_ens,
        clear_obs=clear_obs,
        test_evaluated=False,
        test_n=None,
        pi_real=suite["pi_train"],
    )
    save_geotiff(prob_tif, p_zherep, suite["dem_profile"])
    save_geotiff(unc_tif, unc_ens, suite["dem_profile"])

    router_check = verify_router_compatibility(npz_path)

    report = {
        "status": f"step2_preview_{tag}_no_test",
        "warning": "Gold Standard Test (test_cells_blind_150.gpkg) NOT read. Do NOT open p_zherep_v0_6.tif or *_3857.png while labeling remaining blind test cells.",
        "data_summary": {
            "n_polygons_total": suite["polys_total"],
            "n_polygons_used": int(suite["df"]["fid"].nunique()),
            "dropped_fids": suite["dropped"],
            "n_blocks": int(suite["df"]["block_id"].nunique()),
            "n_pixels": int(len(suite["df"])),
            "n_pos_px": int(suite["y"].sum()),
            "base_rate": round(suite["pi_train"], 4),
            "feature_set": feature_set,
            "n_features": len(suite["active_cols"]),
            "features": suite["active_cols"],
            "subtypes_polys": {str(k): int(v) for k, v in suite["df"].groupby("subtype")["fid"].nunique().items()},
        },
        "catboost_grid": suite["cb_grid_rows"],
        "selected_catboost": {**suite["best_cfg"], "median_best_iter": suite["median_best_iter"], "final_iters": suite["final_iters"]},
        "models_cv": suite["model_rows"],
        "ablation_spatial": suite["ablation_rows"],
        "learning_curve_spatial": suite["lc_rows"],
        "calibration": {
            "method": "OOF Platt Scaling (sigmoid) + Saerens prior shift (preview: pi_real == pi_train)",
            "platt_a": round(suite["platt_a"], 6),
            "platt_b": round(suite["platt_b"], 6),
            "before": suite["cal_before"],
            "after": suite["cal_after"],
            "reliability_5bin_before": suite["rel_before"],
            "reliability_5bin_after": suite["rel_after"],
        },
        "top10_feature_importance": [{"feature": c, "importance": round(float(v), 3)} for c, v in suite["top_fi"]],
        "full_map_sanity": sanity,
        "compare_vs_v05": v05_cmp,
        "router_compatibility": router_check,
        "artifacts": {
            "layers_npz": str(npz_path.relative_to(PROJECT_ROOT)),
            "layers_npz_mb": round(size_mb, 2),
            "manifest_json": str(manifest_path.relative_to(PROJECT_ROOT)),
            "p_zherep_tif": str(prob_tif.relative_to(PROJECT_ROOT)),
            "unc_ens_tif": str(unc_tif.relative_to(PROJECT_ROOT)),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] {npz_path} ({size_mb:.2f} MB)")
    print(f"[OK] {manifest_path}")
    print(f"[OK] {report_json}")
    print(f"[OK] Elapsed: {report['elapsed_sec']} s | TEST NOT READ!")


def run_eval_test_once(feature_set: str, confirm_one_shot: bool) -> None:
    if not confirm_one_shot:
        raise SystemExit(
            "REFUSED: --mode eval-test-once unseals the blind test set EXACTLY ONCE. "
            "Add --confirm-one-shot only when labeling is permanently frozen."
        )
    EXP1_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    suite = fit_train_suite(feature_set)
    active_cols = suite["active_cols"]
    features = suite["features"]

    # Unseal the Gold Standard Test set EXACTLY ONCE
    # [RU] Вскрываем тест РОВНО ОДИН РАЗ
    test_cells = gpd.read_file(TEST_GPKG)
    filled = test_cells[test_cells["zherep_hits_0_to_9"] >= 0].copy()
    key_df = pd.read_csv(TEST_KEY_CSV)
    merged = filled.merge(key_df, on="pt_id", how="inner")
    assert len(merged) == len(filled) and len(merged) > 0, "Test merge mismatch"

    blocks = gpd.read_file(BLOCKS_GPKG)
    test_blocks = blocks[blocks["split"] == "test"]
    block_raster = np.full((suite["dem_profile"]["height"], suite["dem_profile"]["width"]), -1, dtype=np.int32)
    for _, b in test_blocks.iterrows():
        block_raster[int(b.r0):int(b.r1), int(b.c0):int(b.c1)] = int(b["block_id"])

    rr = merged["row"].to_numpy(dtype=int)
    cc = merged["col"].to_numpy(dtype=int)
    y_test = (merged["zherep_hits_0_to_9"].to_numpy() >= 5).astype(int)
    hits = merged["zherep_hits_0_to_9"].to_numpy(dtype=int)
    mixed_mask = (hits >= 1) & (hits <= 8)
    strata = merged["stratum"].astype(str).to_numpy()
    b_ids = block_raster[rr, cc]

    stratum_weights = (
        key_df.groupby("stratum")["stratum_weight"].first().astype(float).to_dict()
        if "stratum_weight" in key_df.columns
        else {s: 1.0 for s in np.unique(strata)}
    )
    pi_real, pi_se = olofsson_prevalence(y_test, strata, stratum_weights)
    print(f"\n[ONE-SHOT TEST] n={len(y_test)} (pos={int(y_test.sum())}, mixed={int(mixed_mask.sum())}), pi_real={pi_real:.4f} ± {pi_se:.4f}")

    X_test = np.column_stack([features[col][rr, cc] for col in active_cols]).astype(np.float32)
    df_test_meta = pd.DataFrame({
        "dem": features["dem"][rr, cc],
        "NDVI_sum_mean": features["NDVI_sum_mean"][rr, cc],
        "NDMI_sum_mean": features["NDMI_sum_mean"][rr, cc],
    })

    esa20_t = features["esa_frac_20"][rr, cc].astype(np.float64)
    esa_hi_t = np.where(df_test_meta["dem"].to_numpy() >= 1500.0, features["esa_frac_10"][rr, cc] + esa20_t, 0.0)
    rb_pred_t = predict_rule_based(df_test_meta, suite["final_rule_params"])
    lr_p_t = suite["final_lr"].predict_proba(X_test)[:, 1]
    rf_p_t = suite["final_rf"].predict_proba(X_test)[:, 1]
    cb_raw_m = suite["final_cb"].predict(X_test, prediction_type="RawFormulaVal")
    cb_raw_p = expit(cb_raw_m)
    cb_platt_p = expit(suite["platt_a"] * cb_raw_m + suite["platt_b"])
    cb_saerens_p = apply_saerens_prior_shift(cb_platt_p, suite["pi_train"], pi_real)

    def summarize_test(name: str, probs: np.ndarray | None, preds: np.ndarray, *, binary_only: bool = False) -> dict:
        tp = int(((preds == 1) & (y_test == 1)).sum())
        n_pos = int((y_test == 1).sum())
        n_pred = int((preds == 1).sum())
        rec_ci = wilson_ci(tp, n_pos)
        pre_ci = wilson_ci(tp, n_pred)
        row = {
            "model": name,
            **compute_metrics(y_test, probs, preds, is_binary_only=binary_only),
            "recall_wilson95": [round(rec_ci[0], 4), round(rec_ci[1], 4)],
            "precision_wilson95": [round(pre_ci[0], 4), round(pre_ci[1], 4)],
        }
        if (not binary_only) and probs is not None:
            row.update(block_bootstrap_metrics(y_test, probs, b_ids, n_boot=1000, seed=SEED))
        return row

    test_table = [
        summarize_test("ESA Proxy (Shrub 20)", esa20_t, (esa20_t >= 0.5).astype(int)),
        summarize_test("ESA Proxy (Tree+Shrub h>=1500)", np.clip(esa_hi_t, 0, 1), (esa_hi_t >= 0.5).astype(int)),
        summarize_test("Rule-based Baseline", None, rb_pred_t, binary_only=True),
        summarize_test("LogReg (L2)", lr_p_t, (lr_p_t >= 0.5).astype(int)),
        summarize_test("RandomForest", rf_p_t, (rf_p_t >= 0.5).astype(int)),
        summarize_test("CatBoost (Raw)", cb_raw_p, (cb_raw_p >= 0.5).astype(int)),
        summarize_test("CatBoost (Platt+Saerens)", cb_saerens_p, (cb_saerens_p >= 0.5).astype(int)),
    ]

    mcnemar = {
        "CatBoost_vs_ESA20": mcnemar_exact_p(y_test, (cb_saerens_p >= 0.5).astype(int), (esa20_t >= 0.5).astype(int)),
        "CatBoost_vs_ESA_hi": mcnemar_exact_p(y_test, (cb_saerens_p >= 0.5).astype(int), (esa_hi_t >= 0.5).astype(int)),
        "CatBoost_vs_Rule": mcnemar_exact_p(y_test, (cb_saerens_p >= 0.5).astype(int), rb_pred_t),
        "CatBoost_vs_LogReg": mcnemar_exact_p(y_test, (cb_saerens_p >= 0.5).astype(int), (lr_p_t >= 0.5).astype(int)),
        "CatBoost_vs_RF": mcnemar_exact_p(y_test, (cb_saerens_p >= 0.5).astype(int), (rf_p_t >= 0.5).astype(int)),
    }

    p_zherep, unc_ens, clear_obs, sanity = predict_subalpine_map(suite, pi_real=pi_real)
    npz_v1 = ART_DIR / "layers_v1.npz"
    manifest_v1 = ART_DIR / "manifest.json"
    size_mb = write_layers_and_manifest(
        npz_path=npz_v1,
        manifest_path=manifest_v1,
        version="v1.0",
        suite=suite,
        p_zherep=p_zherep,
        unc_ens=unc_ens,
        clear_obs=clear_obs,
        test_evaluated=True,
        test_n=int(len(y_test)),
        pi_real=pi_real,
    )
    router_check = verify_router_compatibility(npz_v1)

    exp1_report = {
        "status": "exp1_one_shot_test_complete",
        "n_test_cells": int(len(y_test)),
        "n_pos": int(y_test.sum()),
        "n_mixed_1_to_8": int(mixed_mask.sum()),
        "olofsson_pi_real": round(pi_real, 6),
        "olofsson_pi_se": round(pi_se, 6),
        "feature_set": feature_set,
        "test_metrics": test_table,
        "mcnemar_exact": mcnemar,
        "calibration_test": {
            "raw": compute_metrics(y_test, cb_raw_p, (cb_raw_p >= 0.5).astype(int)),
            "platt_only": compute_metrics(y_test, cb_platt_p, (cb_platt_p >= 0.5).astype(int)),
            "platt_saerens": compute_metrics(y_test, cb_saerens_p, (cb_saerens_p >= 0.5).astype(int)),
            "reliability_5bin_after": reliability_bins(y_test, cb_saerens_p, n_bins=5),
        },
        "mixed_cells_summary": {
            "n": int(mixed_mask.sum()),
            "mean_pred_prob": round(float(cb_saerens_p[mixed_mask].mean()), 4) if mixed_mask.any() else None,
            "brier_mixed": round(float(brier_score_loss(y_test[mixed_mask], cb_saerens_p[mixed_mask])), 4) if mixed_mask.any() else None,
        },
        "full_map_sanity": sanity,
        "router_compatibility": router_check,
        "artifacts": {"layers_npz": str(npz_v1.relative_to(PROJECT_ROOT)), "mb": round(size_mb, 2)},
    }
    out_json = EXP1_DIR / "exp1_test_report.json"
    out_json.write_text(json.dumps(exp1_report, ensure_ascii=False, indent=2), encoding="utf-8")
    save_geotiff(EXP1_DIR / "p_zherep_v1.tif", p_zherep, suite["dem_profile"])
    save_geotiff(EXP1_DIR / "unc_ens_v1.tif", unc_ens, suite["dem_profile"])
    print(f"[OK] One-shot Experiment #1 complete: {out_json}, {npz_v1}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2 (Pipeline 2): ML models, calibration, and artifact assembly.")
    parser.add_argument("--mode", choices=["preview", "eval-test-once", "self-test"], default="preview")
    parser.add_argument("--feature-set", choices=["s2_only", "full"], default="s2_only")
    parser.add_argument("--confirm-one-shot", action="store_true")
    args = parser.parse_args()

    if args.mode == "self-test":
        run_self_test()
    elif args.mode == "preview":
        run_preview(args.feature_set)
    elif args.mode == "eval-test-once":
        run_eval_test_once(args.feature_set, args.confirm_one_shot)
    else:
        sys.exit(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()
