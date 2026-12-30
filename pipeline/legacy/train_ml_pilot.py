"""Draft pilot ML pipeline on 40 training polygons (without touching the sealed Gold Standard Test!).

Strictly follows SPEC_v3.md, .agents/rules/gis-ml-pipeline.md, and .agents/rules/experiments.md:
1. Strict isolation from the sealed Gold Standard Test (test_cells_blind_150.gpkg and keys are unread).
2. Evaluation of 5 models (ESA-proxy 20 & Tree+Shrub h>=1500, Rule-based, LogReg L2, RF, CatBoost)
   under Spatial 5-fold StratifiedGroupKFold vs Random 5-fold StratifiedKFold.
3. Ordered Ablation Study and Learning Curve (25% / 50% / 75% / 100% of polygons).
4. OOF Platt Scaling (sigmoid; Isotonic excluded), 5-bin calibration table before/after (no ECE),
   and analytical prior-shift correction (Saerens et al., 2002) with a unit check.
5. CatBoost virtual ensembles (virtual_ensembles_predict, posterior_sampling=True) for
   epistemic uncertainty (unc_ens).
6. Inference over the subalpine belt mask (h >= 1200 m) and export of draft artifact
   data/artifacts/layers_v0_5_pilot.npz (without overwriting layers_v0_esa.npz), report, and GeoTIFFs.

IMPORTANT: Do NOT open p_zherep_pilot.tif / unc_ens_pilot.tif during blind labeling of test cells!

[RU]
Черновой ML-пайплайн на текущих 40 обучающих полигонах (без доступа к слепому тесту!).

Выполняет строго по SPEC_v3.md, .agents/rules/gis-ml-pipeline.md и .agents/rules/experiments.md:
1. Строгую изоляцию от Gold Standard Test (test_cells_blind_150.gpkg и ключи не читаются).
2. Оценку 5 моделей (ESA-proxy 20 и Tree+Shrub h>=1500, Rule-based, LogReg L2, RF, CatBoost)
   в Spatial 5-fold StratifiedGroupKFold vs Random 5-fold StratifiedKFold.
3. Ablation Study в строгом порядке и Learning Curve (25% / 50% / 75% / 100% полигонов).
4. OOF Platt Scaling (sigmoid; Isotonic исключён), 5-биновую таблицу калибровки до/после (без ECE),
   аналитическую функцию поправки Саеренса (2002) с unit-проверкой.
5. Виртуальные ансамбли CatBoost (virtual_ensembles_predict, posterior_sampling=True) -> unc_ens.
6. Инференс по субальпийской маске (h >= 1200 м) и сохранение чернового артефакта
   data/artifacts/layers_v0_5_pilot.npz (layers_v0_esa.npz не перезаписывается) + отчёт и превью GeoTIFF.

ВАЖНО: НЕ открывать p_zherep_pilot.tif / unc_ens_pilot.tif во время доразметки слепых тест-ячеек!
"""

from __future__ import annotations

import json
import sqlite3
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
QGIS_DIR = PROJECT_ROOT / "data" / "qgis"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
ART_DIR = PROJECT_ROOT / "data" / "artifacts"
OUT_DIR = PROJECT_ROOT / "experiments" / "pilot_ml_40poly"

PILOT_GPKG = QGIS_DIR / "train_polygons_pilot.gpkg"
BLOCKS_GPKG = QGIS_DIR / "spatial_blocks_2km.gpkg"
S2_TIF = PROC_DIR / "chornohora_s2_30m.tif"
DEM_TIF = PROC_DIR / "chornohora_fabdem_30m.tif"
ESA_TIF = PROC_DIR / "chornohora_esa_frac_30m.tif"
FABDEM_NPZ = PROC_DIR / "fabdem_derivatives.npz"

BASE_V0_NPZ = ART_DIR / "layers_v0_esa.npz"
OUT_V05_NPZ = ART_DIR / "layers_v0_5_pilot.npz"
OUT_REPORT_JSON = OUT_DIR / "cv_report.json"
OUT_PROB_TIF = OUT_DIR / "p_zherep_pilot.tif"
OUT_UNC_TIF = OUT_DIR / "unc_ens_pilot.tif"

SEED = 42
INNER_BUFFER_M = -15.0
MAX_PX_PER_POLY = 30
SUBALPINE_MIN_M = 1200.0
N_SPLITS = 5
EPS = 1e-6

# 26 ML features strictly per SPEC_v3.md (clear_obs is strictly excluded from ML!).
# [RU] 26 ML-признаков строго по SPEC_v3.md (clear_obs категорически исключён из ML!)
FABDEM_COLS = ["dem", "slope_deg", "aspect_sin", "aspect_cos", "cos_i"]
S2_SUM_MEAN_COLS = [
    "B2_mean", "B3_mean", "B4_mean", "B8_mean", "NDVI_sum_mean",
    "B5_mean", "B6_mean", "B7_mean", "B8A_mean", "B11_mean", "B12_mean", "NDMI_sum_mean",
]
S2_STD_10M_COLS = ["B2_std", "B3_std", "B4_std", "B8_std", "NDVI_sum_std"]
S2_AUTUMN_COLS = ["NDVI_aut_mean", "NDMI_aut_mean", "dNDVI", "dNDMI"]
ALL_ML_COLS = FABDEM_COLS + S2_SUM_MEAN_COLS + S2_STD_10M_COLS + S2_AUTUMN_COLS

ABLATION_SETS: list[tuple[str, list[str]]] = [
    ("1. FABDEM only", FABDEM_COLS),
    ("2. S2 summer (mean)", S2_SUM_MEAN_COLS),
    ("3. S2 summer (mean) + FABDEM", S2_SUM_MEAN_COLS + FABDEM_COLS),
    ("4. + 10m std", S2_SUM_MEAN_COLS + FABDEM_COLS + S2_STD_10M_COLS),
    ("5. + S2 autumn (full)", ALL_ML_COLS),
    ("6. S2 only (no FABDEM)", S2_SUM_MEAN_COLS + S2_STD_10M_COLS + S2_AUTUMN_COLS),
]

RULE_H_MIN = (1450.0, 1500.0, 1550.0)
RULE_H_MAX = (1800.0, 1850.0, 1950.0)
RULE_TAU_NDVI = (0.70, 0.75, 0.78, 0.80, 0.82)
RULE_TAU_NDMI = (0.30, 0.35, 0.40, 0.43)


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


def apply_saerens_prior_shift(probs: np.ndarray, pi_train: float, pi_real: float) -> np.ndarray:
    """Apply analytical logit prior-shift correction (Saerens et al., 2002).

    [RU] Аналитическая поправка логита на сдвиг априорной вероятности (Saerens et al., 2002).
    """
    p = np.clip(np.asarray(probs, dtype=np.float64), EPS, 1.0 - EPS)
    pi_tr = float(np.clip(pi_train, EPS, 1.0 - EPS))
    pi_rl = float(np.clip(pi_real, EPS, 1.0 - EPS))
    delta = np.log((pi_rl * (1.0 - pi_tr)) / (pi_tr * (1.0 - pi_rl)))
    return expit(logit(p) + delta)


def _unit_check_saerens() -> None:
    p = np.array([0.1, 0.3, 0.5, 0.7, 0.9], dtype=np.float64)
    p_same = apply_saerens_prior_shift(p, 0.3, 0.3)
    assert np.allclose(p, p_same, atol=1e-12), "Saerens shift must be identity when pi_real == pi_train"
    p_down = apply_saerens_prior_shift(p, 0.3, 0.1)
    assert np.all(p_down < p) and np.all(np.diff(p_down) > 0), "Saerens shift down must be strictly monotonic"
    p_up = apply_saerens_prior_shift(p, 0.3, 0.6)
    assert np.all(p_up > p) and np.all(np.diff(p_up) > 0), "Saerens shift up must be strictly monotonic"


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

    assert "clear_obs" not in ALL_ML_COLS, "clear_obs MUST NOT be an ML feature!"
    for k in set(ALL_ML_COLS + ["clear_obs", "esa_frac_10", "esa_frac_20", "esa_frac_30", "esa_frac_60"]):
        assert k in features, f"Missing feature layer: {k}"
        assert not np.isnan(features[k]).any(), f"NaN detected in {k}"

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

    # Strict safeguard: no training polygon touches red test blocks.
    # [RU] Жёсткая защита: ни один обучающий полигон не касается красных test-блоков
    leaking = [int(r["fid"]) for _, r in polys.iterrows() if r.geometry.intersects(test_union)]
    assert not leaking, f"LEAKAGE DETECTED! Polygons intersect test blocks: fids={leaking}"

    block_id_raster = np.full(shape, -1, dtype=np.int32)
    for _, b in train_blocks.iterrows():
        block_id_raster[int(b.r0):int(b.r1), int(b.c0):int(b.c1)] = int(b["block_id"])

    valid_domain = (block_id_raster >= 0) & (features["dem"] >= SUBALPINE_MIN_M)
    rng = np.random.default_rng(SEED)
    extract_cols = ALL_ML_COLS + ["clear_obs", "esa_frac_10", "esa_frac_20", "esa_frac_30", "esa_frac_60"]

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

    df = pd.concat(chunks, ignore_index=True)
    return df, dropped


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
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(X, y))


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
    """Train CatBoost with internal spatial early stopping and return raw margins and best_iter.

    [RU] Обучает CatBoost с внутренним spatial early stopping и возвращает raw margin + best_iter.
    """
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


def reliability_bins(y: np.ndarray, probs: np.ndarray, n_bins: int = 5) -> list[dict[str, float | int | str]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            m = (probs >= lo) & (probs <= hi)
        else:
            m = (probs >= lo) & (probs < hi)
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


def main() -> None:
    t0 = time.perf_counter()
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 220)

    _unit_check_saerens()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    print("=== DRAFT ML PIPELINE ON CURRENT 40 POLYGONS (SEALED TEST UNTOUCHED) ===")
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
    X_all = df[ALL_ML_COLS].to_numpy(dtype=np.float32)

    print(
        f"Polygons loaded: {len(polys)} | used: {df['fid'].nunique()} "
        f"(filtered out: {dropped}) | blocks: {df['block_id'].nunique()} "
        f"(pos={df.loc[y==1, 'block_id'].nunique()}, neg={df.loc[y==0, 'block_id'].nunique()})"
    )
    print(f"Pixels: {len(df)} | pos={int(y.sum())} ({y.mean():.1%}), neg={int((y==0).sum())}")
    print(f"Subtypes: {df.groupby('subtype')['fid'].nunique().to_dict()} (by polygon)")
    print(f"[OK] Zero leakage: test_cells_blind_150 and keys were not read; test-block intersections = 0.")

    # --- 1. CatBoost tuning (depth in {4,6}, l2_leaf_reg in {3,10}) via Spatial OOF ---
    # [RU] --- 1. Подбор CatBoost (depth in {4,6}, l2_leaf_reg in {3,10}) по Spatial OOF ---
    sp_splits = make_splits(X_all, y, groups, spatial=True, n_splits=N_SPLITS)
    rnd_splits = make_splits(X_all, y, groups, spatial=False, n_splits=N_SPLITS)

    print(f"\n=== 1. SMALL CatBoost GRID (Spatial {len(sp_splits)}-fold GroupKFold) ===")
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
            cb_grid_rows.append(
                {
                    "depth": depth,
                    "l2_leaf_reg": l2_reg,
                    "med_iter": int(np.median(fold_iters)),
                    **met,
                }
            )
            if key > best_key:
                best_key = key
                best_cfg = {"depth": depth, "l2_leaf_reg": l2_reg}
                best_sp_margins = oof_m.copy()
                best_iters = fold_iters

    print(pd.DataFrame(cb_grid_rows).to_string(index=False))
    median_best_iter = int(np.median(best_iters))
    print(f"Selected for CatBoost: {best_cfg}, median_best_iter={median_best_iter}, fold_iters={best_iters}")

    # --- 2. Comparison of 5 models (Spatial CV vs Random CV) ---
    # [RU] --- 2. Сравнение 5 моделей (Spatial CV vs Random CV) ---
    print(f"\n=== 2. COMPARISON OF 5 MODELS (Spatial {len(sp_splits)}-fold vs Random {len(rnd_splits)}-fold) ===")
    model_rows = []
    rule_fold_params = []

    # 1a. ESA Shrubland (20)
    esa20 = df["esa_frac_20"].to_numpy(dtype=np.float64)
    model_rows.append(
        {"model": "ESA Proxy (Shrub 20)", "cv": "deterministic", **compute_metrics(y, esa20, (esa20 >= 0.5).astype(int))}
    )
    # 1b. ESA Tree+Shrub (h >= 1500)
    esa_hi = np.where(df["dem"].to_numpy() >= 1500.0, df["esa_frac_10"].to_numpy() + esa20, 0.0)
    model_rows.append(
        {
            "model": "ESA Proxy (Tree+Shrub h>=1500)",
            "cv": "deterministic",
            **compute_metrics(y, np.clip(esa_hi, 0.0, 1.0), (esa_hi >= 0.5).astype(int)),
        }
    )

    for cv_name, splits, is_sp in (("Spatial", sp_splits, True), ("Random", rnd_splits, False)):
        # 2. Rule-based
        rb_pred = np.zeros(len(y), dtype=int)
        for tr, va in splits:
            params = fit_rule_based(df.iloc[tr], y[tr])
            if is_sp:
                rule_fold_params.append(params)
            rb_pred[va] = predict_rule_based(df.iloc[va], params)
        model_rows.append(
            {"model": "Rule-based Baseline", "cv": cv_name, **compute_metrics(y, None, rb_pred, is_binary_only=True)}
        )

        # 3. LogReg (L2)
        lr_prob = np.zeros(len(y), dtype=np.float64)
        for tr, va in splits:
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED),
            )
            clf.fit(X_all[tr], y[tr])
            lr_prob[va] = clf.predict_proba(X_all[va])[:, 1]
        model_rows.append(
            {"model": "LogReg (L2)", "cv": cv_name, **compute_metrics(y, lr_prob, (lr_prob >= 0.5).astype(int))}
        )

        # 4. RandomForest
        rf_prob = np.zeros(len(y), dtype=np.float64)
        for tr, va in splits:
            clf = RandomForestClassifier(
                n_estimators=300, max_depth=8, min_samples_leaf=3,
                class_weight="balanced_subsample", random_state=SEED, n_jobs=-1,
            )
            clf.fit(X_all[tr], y[tr])
            rf_prob[va] = clf.predict_proba(X_all[va])[:, 1]
        model_rows.append(
            {"model": "RandomForest", "cv": cv_name, **compute_metrics(y, rf_prob, (rf_prob >= 0.5).astype(int))}
        )

        # 5. CatBoost (winner cfg)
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

    models_df = pd.DataFrame(model_rows)
    print(models_df.to_string(index=False))
    print(f"Median Rule-based thresholds (Spatial folds): {np.median(rule_fold_params, axis=0).tolist()}")

    # --- 3. Ablation Study (CatBoost, Spatial CV) ---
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
    ablation_df = pd.DataFrame(ablation_rows)
    print(ablation_df.to_string(index=False))

    # --- 4. Learning Curve (25% / 50% / 75% / 100% of polygons) ---
    # [RU] --- 4. Learning Curve (25% / 50% / 75% / 100% полигонов) ---
    print("\n=== 4. LEARNING CURVE (CatBoost, Spatial CV by polygon fraction) ===")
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
            Xs = sub_df[ALL_ML_COLS].to_numpy(dtype=np.float32)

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
    lc_df = pd.DataFrame(lc_rows)
    print(lc_df.to_string(index=False))

    # --- 5. OOF Platt Scaling (sigmoid) — before/after table (no ECE) ---
    # [RU] --- 5. OOF Platt Scaling (sigmoid) — таблица до/после (без ECE) ---
    print("\n=== 5. CatBoost CALIBRATION (OOF Platt Scaling, no ECE) ===")
    p_raw = expit(best_sp_margins)
    platt = LogisticRegression(C=1e9, solver="lbfgs", max_iter=1000)
    platt.fit(best_sp_margins.reshape(-1, 1), y)
    platt_a = float(platt.coef_[0, 0])
    platt_b = float(platt.intercept_[0])
    assert platt_a > 0.0, f"Unexpected negative Platt slope: {platt_a}"
    p_cal = expit(platt_a * best_sp_margins + platt_b)

    # In the pilot, pi_real == pi_train (sealed Gold Standard Test stays unopened!).
    # [RU] В пилоте pi_real == pi_train (тест не открываем!)
    pi_train = float(y.mean())
    p_cal_shifted = apply_saerens_prior_shift(p_cal, pi_train, pi_train)
    assert np.allclose(np.clip(p_cal, EPS, 1.0 - EPS), p_cal_shifted, atol=1e-12)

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
    print(f"Platt parameters: a={platt_a:.4f}, b={platt_b:.4f} (pi_train={pi_train:.4f})")
    print(pd.DataFrame([cal_before, cal_after]).to_string(index=False))

    rel_before = reliability_bins(y, p_raw, n_bins=5)
    rel_after = reliability_bins(y, p_cal, n_bins=5)
    print("\n5-bin reliability table (AFTER OOF Platt):")
    print(pd.DataFrame(rel_after).to_string(index=False))

    # --- 6. Final draft CatBoost model + virtual ensembles (Malinin et al., 2021) ---
    # [RU] --- 6. Финальная черновая модель CatBoost + виртуальные ансамбли (Malinin et al., 2021) ---
    final_iters = max(median_best_iter, 200)
    print(f"\n=== 6. TRAINING FINAL DRAFT MODEL (posterior_sampling=True, iterations={final_iters}) ===")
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

    # Top-10 feature importances.
    # [RU] Топ-10 важностей признаков
    fi = final_cb.get_feature_importance()
    top_fi = sorted(zip(ALL_ML_COLS, fi), key=lambda x: x[1], reverse=True)[:10]
    print("Top-10 importances (CatBoost): " + ", ".join(f"{c}={v:.1f}" for c, v in top_fi))

    # --- 7. Inference across the full subalpine belt mask (h >= 1200 m) ---
    # [RU] --- 7. Инференс на всю субальпийскую маску (h >= 1200 м) ---
    subalpine = features["dem"] >= SUBALPINE_MIN_M
    n_sub = int(subalpine.sum())
    print(f"\nVirtual ensemble inference (count=10) over subalpine belt: {n_sub:,} px ...")
    X_grid_sub = np.column_stack([features[col][subalpine] for col in ALL_ML_COLS]).astype(np.float32)
    ve = final_cb.virtual_ensembles_predict(
        X_grid_sub, prediction_type="VirtEnsembles", virtual_ensembles_count=10
    )
    ve_margins = np.squeeze(ve, axis=-1) if ve.ndim == 3 else ve
    assert ve_margins.shape == (n_sub, 10), f"Unexpected virtual ensemble shape: {ve_margins.shape}"

    p_ens = expit(platt_a * ve_margins + platt_b)
    p_zherep = np.zeros(shape, dtype=np.float32)
    unc_ens = np.zeros(shape, dtype=np.float32)
    p_zherep[subalpine] = p_ens.mean(axis=1).astype(np.float32)
    unc_ens[subalpine] = p_ens.std(axis=1).astype(np.float32)
    clear_obs = features["clear_obs"].astype(np.float32)

    assert not np.isnan(p_zherep).any() and not np.isnan(unc_ens).any() and not np.isnan(clear_obs).any()
    assert float(p_zherep.min()) >= 0.0 and float(p_zherep.max()) <= 1.0
    assert float(unc_ens.min()) >= 0.0

    # --- 8. Map sanity check by elevation belt and ESA classes (detecting sampling gaps) ---
    # [RU] --- 8. Проверка карты по высотным поясам и классам ESA (выявление дыр в выборке) ---
    p_s = p_zherep[subalpine]
    u_s = unc_ens[subalpine]
    d_s = features["dem"][subalpine]
    t_s = features["esa_frac_10"][subalpine]
    g_s = features["esa_frac_30"][subalpine]
    b_s = features["esa_frac_60"][subalpine]

    print("\n=== 7. FULL SUBALPINE MAP SANITY CHECK (40 POLYGONS, DRAFT) ===")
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
    print(
        f"Subalpine ({n_sub:,} px): p>=0.5 -> {map_global['share_p_ge_05']:.1%}, "
        f"p>=0.8 -> {map_global['share_p_ge_08']:.1%}, mean(p)={map_global['mean_p']:.3f}, "
        f"mean(unc)={map_global['mean_unc']:.4f}, unc>=0.15 -> {map_global['share_unc_ge_015']:.1%}, "
        f"clear_obs p50={map_global['clear_obs_p50']:.0f} (min={map_global['clear_obs_min']:.0f})"
    )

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
    print("\nBy elevation belt:")
    print(pd.DataFrame(elev_rows).to_string(index=False))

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
    print("\nBy ESA WorldCover class (within subalpine belt):")
    print(pd.DataFrame(esa_rows).to_string(index=False))

    # --- 9. Save draft layers_v0_5_pilot.npz (leaving layers_v0_esa.npz untouched!) ---
    # [RU] --- 9. Сохранение чернового layers_v0_5_pilot.npz (layers_v0_esa.npz не трогаем!) ---
    with np.load(BASE_V0_NPZ, allow_pickle=False) as base_data:
        payload = {k: base_data[k] for k in base_data.files}
    payload["p_zherep"] = p_zherep
    payload["unc_ens"] = unc_ens
    payload["clear_obs"] = clear_obs
    np.savez_compressed(OUT_V05_NPZ, **payload)
    size_mb = OUT_V05_NPZ.stat().st_size / (1024 * 1024)

    save_geotiff(OUT_PROB_TIF, p_zherep, dem_profile)
    save_geotiff(OUT_UNC_TIF, unc_ens, dem_profile)

    report = {
        "status": "pilot_40poly_draft_no_test",
        "warning": "Gold Standard Test (150 blind cells) NOT used. Do NOT open p_zherep_pilot.tif while labeling remaining blind test cells.",
        "data_summary": {
            "source_gpkg": str(PILOT_GPKG.name),
            "n_polygons_total": int(len(polys)),
            "n_polygons_used": int(df["fid"].nunique()),
            "dropped_fids": dropped,
            "n_blocks": int(df["block_id"].nunique()),
            "n_pixels": int(len(df)),
            "n_pos_px": int(y.sum()),
            "base_rate": round(pi_train, 4),
            "inner_buffer_m": INNER_BUFFER_M,
            "max_px_per_poly": MAX_PX_PER_POLY,
            "subtypes_polys": {str(k): int(v) for k, v in df.groupby("subtype")["fid"].nunique().items()},
        },
        "catboost_grid": cb_grid_rows,
        "selected_catboost": {**best_cfg, "median_best_iter": median_best_iter, "final_iters": final_iters},
        "models_cv": model_rows,
        "rule_based_median_params": {
            "h_min": float(np.median(rule_fold_params, axis=0)[0]),
            "h_max": float(np.median(rule_fold_params, axis=0)[1]),
            "tau_ndvi": float(np.median(rule_fold_params, axis=0)[2]),
            "tau_ndmi": float(np.median(rule_fold_params, axis=0)[3]),
        },
        "ablation_spatial": ablation_rows,
        "learning_curve_spatial": lc_rows,
        "calibration": {
            "method": "OOF Platt Scaling (sigmoid) + Saerens prior shift helper (pilot: pi_real == pi_train)",
            "platt_a": round(platt_a, 6),
            "platt_b": round(platt_b, 6),
            "before": cal_before,
            "after": cal_after,
            "reliability_5bin_before": rel_before,
            "reliability_5bin_after": rel_after,
        },
        "top10_feature_importance": [{"feature": c, "importance": round(float(v), 3)} for c, v in top_fi],
        "full_map_sanity": {
            "global": map_global,
            "by_elevation": elev_rows,
            "by_esa": esa_rows,
        },
        "artifacts": {
            "layers_npz": str(OUT_V05_NPZ.relative_to(PROJECT_ROOT)),
            "layers_npz_mb": round(size_mb, 2),
            "p_zherep_tif": str(OUT_PROB_TIF.relative_to(PROJECT_ROOT)),
            "unc_ens_tif": str(OUT_UNC_TIF.relative_to(PROJECT_ROOT)),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    OUT_REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[OK] Draft artifact:    {OUT_V05_NPZ} ({size_mb:.2f} MB)")
    print(f"[OK] Report:            {OUT_REPORT_JSON}")
    print(f"[OK] Preview GeoTIFFs:  {OUT_PROB_TIF.name}, {OUT_UNC_TIF.name} (DO NOT open during blind test labeling!)")
    print(f"[OK] Elapsed time:      {report['elapsed_sec']} s")


if __name__ == "__main__":
    main()
