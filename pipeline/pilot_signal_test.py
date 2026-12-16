"""Пилотный тест на сигнал (Недели 1–2): проверка гипотезы H2 строго на train-блоках.

Проверяет:
1. Строгую изоляцию от test-блоков (0 пересечений, test_cells не читаются вообще).
2. Фильтрацию полигонов/пикселей строго внутрь зелёных train-блоков и субальпийской маски (h >= 1200 м).
3. Сравнение внутренних буферов -15 м (полпикселя) и -30 м (целый пиксель) с контролем псевдоповторов (лимит пикселей на полигон).
4. Spatial StratifiedGroupKFold CV по 2x2 км блокам (vs Random StratifiedKFold CV):
   - Ablation (FABDEM -> S2 лето mean -> S2 лето + FABDEM -> + 10м std -> + S2 осень) + чистый S2 без рельефа.
5. Диагностику самой сложной пары (pinus_mugo vs spruce, где ESA Tree ~ 1.0) и разбор высокогорных/ошибочных полигонов.
6. При наличии полигонов alnus (class_id == 2) — сравнение вариантов alnus -> 1 vs alnus -> 0.
"""

from __future__ import annotations

from pathlib import Path
import sqlite3
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from shapely.ops import unary_union
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    fbeta_score,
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

PILOT_GPKG = QGIS_DIR / "train_polygons_pilot.gpkg"
BLOCKS_GPKG = QGIS_DIR / "spatial_blocks_2km.gpkg"
S2_TIF = PROC_DIR / "chornohora_s2_30m.tif"
DEM_TIF = PROC_DIR / "chornohora_fabdem_30m.tif"
ESA_TIF = PROC_DIR / "chornohora_esa_frac_30m.tif"
FABDEM_NPZ = PROC_DIR / "fabdem_derivatives.npz"

SEED = 42
MAX_PX_PER_POLY = 30
SUBALPINE_MIN_M = 1200.0
N_SPLITS = 5

# Наборы признаков строго по SPEC_v3.md и .agents/rules/gis-ml-pipeline.md (clear_obs исключён из ML!)
FABDEM_COLS = ["dem", "slope_deg", "aspect_sin", "aspect_cos", "cos_i"]
FABDEM_NO_DEM_COLS = ["slope_deg", "aspect_sin", "aspect_cos", "cos_i"]

S2_SUM_MEAN_COLS = [
    "B2_mean", "B3_mean", "B4_mean", "B8_mean", "NDVI_sum_mean",
    "B5_mean", "B6_mean", "B7_mean", "B8A_mean", "B11_mean", "B12_mean", "NDMI_sum_mean",
]
S2_STD_10M_COLS = ["B2_std", "B3_std", "B4_std", "B8_std", "NDVI_sum_std"]
S2_AUTUMN_COLS = ["NDVI_aut_mean", "NDMI_aut_mean", "dNDVI", "dNDMI"]
S2_ALL_COLS = S2_SUM_MEAN_COLS + S2_STD_10M_COLS + S2_AUTUMN_COLS

ABLATION_SETS: list[tuple[str, list[str]]] = [
    ("1. Только FABDEM", FABDEM_COLS),
    ("2. S2 лето (mean)", S2_SUM_MEAN_COLS),
    ("3. S2 лето (mean) + FABDEM", S2_SUM_MEAN_COLS + FABDEM_COLS),
    ("4. + 10м std", S2_SUM_MEAN_COLS + FABDEM_COLS + S2_STD_10M_COLS),
    ("5. + S2 осень (полный)", S2_SUM_MEAN_COLS + FABDEM_COLS + S2_STD_10M_COLS + S2_AUTUMN_COLS),
    ("6. Только S2 (без FABDEM)", S2_ALL_COLS),
]


def read_fids(gpkg_path: Path) -> list[int]:
    conn = sqlite3.connect(gpkg_path)
    try:
        cur = conn.cursor()
        tbl = cur.execute(
            "SELECT table_name FROM gpkg_contents WHERE data_type='features' LIMIT 1"
        ).fetchone()[0]
        return [int(r[0]) for r in cur.execute(f'SELECT fid FROM "{tbl}" ORDER BY fid').fetchall()]
    finally:
        conn.close()


def load_feature_rasters() -> tuple[dict[str, np.ndarray], rasterio.Affine, tuple[int, int]]:
    features: dict[str, np.ndarray] = {}

    with rasterio.open(DEM_TIF) as src:
        dem = src.read(1).astype(np.float32)
        transform = src.transform
        shape = dem.shape
        dem_crs = src.crs
    features["dem"] = dem

    derivs = np.load(FABDEM_NPZ)
    for k in ("slope_deg", "aspect_sin", "aspect_cos", "cos_i"):
        features[k] = derivs[k].astype(np.float32)

    with rasterio.open(S2_TIF) as src:
        assert src.crs == dem_crs and src.transform == transform and src.shape == shape, "Сетка S2 не совпадает с DEM!"
        for idx, desc in enumerate(src.descriptions, start=1):
            if desc:
                features[desc] = src.read(idx).astype(np.float32)

    # Осенние фенологические дельты (clear_obs оставляем только для диагностики, НЕ в ML)
    features["dNDVI"] = features["NDVI_aut_mean"] - features["NDVI_sum_mean"]
    features["dNDMI"] = features["NDMI_aut_mean"] - features["NDMI_sum_mean"]

    with rasterio.open(ESA_TIF) as src:
        assert src.crs == dem_crs and src.transform == transform and src.shape == shape, "Сетка ESA не совпадает с DEM!"
        es_desc = list(src.descriptions)
        features["esa_frac_10"] = src.read(es_desc.index("esa_frac_10") + 1).astype(np.float32)
        features["esa_frac_20"] = src.read(es_desc.index("esa_frac_20") + 1).astype(np.float32)
        features["esa_frac_30"] = src.read(es_desc.index("esa_frac_30") + 1).astype(np.float32)

    # Проверка наличия всех нужных ML-признаков и отсутствия NaN
    required = set(FABDEM_COLS + S2_ALL_COLS + ["clear_obs"])
    missing = required - set(features.keys())
    assert not missing, f"Отсутствуют каналы: {missing}"
    assert "clear_obs" not in FABDEM_COLS and "clear_obs" not in S2_ALL_COLS, "clear_obs нельзя подавать в ML!"
    for k in required:
        assert not np.isnan(features[k]).any(), f"Обнаружены NaN в слое {k}"

    return features, transform, shape


def extract_dataset(
    polys: gpd.GeoDataFrame,
    blocks: gpd.GeoDataFrame,
    features: dict[str, np.ndarray],
    transform: rasterio.Affine,
    shape: tuple[int, int],
    buffer_m: float,
    max_px_per_poly: int | None = MAX_PX_PER_POLY,
    seed: int = SEED,
) -> tuple[pd.DataFrame, list[int]]:
    """Извлекает пиксели внутри train-блоков и субальпики (h >= 1200 м) с буфером и лимитом на полигон."""
    train_blocks = blocks[blocks["split"] == "train"]
    test_blocks = blocks[blocks["split"] == "test"]
    test_union = unary_union(test_blocks.geometry)

    # Жёсткая проверка на отсутствие утечек в test-блоки
    leaking = [int(r["fid"]) for _, r in polys.iterrows() if r.geometry.intersects(test_union)]
    assert not leaking, f"УТЕЧКА! Полигоны пересекаются с красными test-блоками: fids={leaking}"

    # Растр block_id для train-блоков (-1 вне train)
    block_id_raster = np.full(shape, -1, dtype=np.int32)
    for _, b in train_blocks.iterrows():
        block_id_raster[int(b.r0):int(b.r1), int(b.c0):int(b.c1)] = int(b["block_id"])

    subalpine = features["dem"] >= SUBALPINE_MIN_M
    valid_domain = (block_id_raster >= 0) & subalpine

    rng = np.random.default_rng(seed)
    all_cols = FABDEM_COLS + S2_ALL_COLS + ["clear_obs", "esa_frac_10", "esa_frac_20", "esa_frac_30"]

    chunks = []
    dropped_fids = []

    for _, row in polys.iterrows():
        fid = int(row["fid"])
        geom = row.geometry
        if geom is None or geom.is_empty or not geom.is_valid:
            dropped_fids.append(fid)
            continue

        g_buf = geom.buffer(buffer_m) if buffer_m != 0.0 else geom
        if g_buf.is_empty:
            dropped_fids.append(fid)
            continue

        poly_mask = ~geometry_mask([g_buf], out_shape=shape, transform=transform, all_touched=False)
        px_mask = poly_mask & valid_domain
        rr, cc = np.where(px_mask)
        if len(rr) == 0:
            dropped_fids.append(fid)
            continue

        # Контроль псевдоповторов: лимит пикселей на один полигон
        if max_px_per_poly is not None and len(rr) > max_px_per_poly:
            sel = rng.choice(len(rr), size=max_px_per_poly, replace=False)
            rr, cc = rr[sel], cc[sel]

        # Защита: все пиксели должны принадлежать train-блокам
        b_ids = block_id_raster[rr, cc]
        assert (b_ids >= 0).all()

        rec: dict[str, object] = {
            "fid": np.full(len(rr), fid, dtype=np.int32),
            "class_id": np.full(len(rr), int(row["class_id"]), dtype=np.int32),
            "subtype": np.full(len(rr), str(row["subtype"]), dtype=object),
            "block_id": b_ids,
            "row": rr.astype(np.int32),
            "col": cc.astype(np.int32),
            "poly_weight": np.full(len(rr), 1.0 / len(rr), dtype=np.float64),
        }
        for col in all_cols:
            rec[col] = features[col][rr, cc]
        chunks.append(pd.DataFrame(rec))

    df = pd.concat(chunks, ignore_index=True)
    return df, dropped_fids


def make_rf() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=SEED,
        n_jobs=-1,
    )


def make_logreg():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED),
    )


def evaluate_cv(
    df: pd.DataFrame,
    y: np.ndarray,
    feature_cols: list[str],
    *,
    spatial: bool = True,
    model_kind: str = "rf",
    n_splits: int = N_SPLITS,
    use_poly_weights: bool = False,
) -> dict[str, object]:
    X = df[feature_cols].to_numpy(dtype=np.float32)
    groups = df["block_id"].to_numpy()
    sw = df["poly_weight"].to_numpy() if use_poly_weights else None

    # Адаптивное число фолдов, если мало уникальных блоков с положительным/отрицательным классом
    pos_blocks = len(np.unique(groups[y == 1]))
    neg_blocks = len(np.unique(groups[y == 0]))
    eff_splits = min(n_splits, pos_blocks, neg_blocks) if spatial else n_splits
    if eff_splits < 2:
        raise ValueError(f"Слишком мало блоков для CV: pos_blocks={pos_blocks}, neg_blocks={neg_blocks}")

    if spatial:
        splitter = StratifiedGroupKFold(n_splits=eff_splits)
        splits = list(splitter.split(X, y, groups))
    else:
        splitter = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=SEED)
        splits = list(splitter.split(X, y))

    oof_prob = np.full(len(y), np.nan, dtype=np.float64)
    fold_pr, fold_roc = [], []
    importances = []

    for tr_idx, va_idx in splits:
        if spatial:
            # Жёсткий инвариант: ни один пространственный блок не пересекается между train и val
            assert len(set(groups[tr_idx]).intersection(set(groups[va_idx]))) == 0

        clf = make_rf() if model_kind == "rf" else make_logreg()
        if sw is not None:
            if model_kind == "rf":
                clf.fit(X[tr_idx], y[tr_idx], sample_weight=sw[tr_idx])
            else:
                clf.fit(X[tr_idx], y[tr_idx], logisticregression__sample_weight=sw[tr_idx])
        else:
            clf.fit(X[tr_idx], y[tr_idx])

        probs = clf.predict_proba(X[va_idx])[:, 1]
        oof_prob[va_idx] = probs

        if len(np.unique(y[va_idx])) == 2:
            fold_pr.append(average_precision_score(y[va_idx], probs))
            fold_roc.append(roc_auc_score(y[va_idx], probs))
        if model_kind == "rf":
            importances.append(clf.feature_importances_)

    assert not np.isnan(oof_prob).any()
    oof_pred = (oof_prob >= 0.5).astype(int)

    # Полигональная агрегация (средняя вероятность по полигону — устойчиво к разным размерам полигонов)
    tmp = pd.DataFrame({"fid": df["fid"].to_numpy(), "y": y, "prob": oof_prob})
    poly_df = tmp.groupby("fid", as_index=False).agg(y=("y", "first"), prob=("prob", "mean"))
    poly_pr = average_precision_score(poly_df["y"], poly_df["prob"])
    poly_roc = roc_auc_score(poly_df["y"], poly_df["prob"])

    return {
        "n_splits": eff_splits,
        "base_rate": float(y.mean()),
        "pr_auc": float(average_precision_score(y, oof_prob)),
        "roc_auc": float(roc_auc_score(y, oof_prob)),
        "f2": float(fbeta_score(y, oof_pred, beta=2, zero_division=0)),
        "recall": float(recall_score(y, oof_pred, zero_division=0)),
        "precision": float(precision_score(y, oof_pred, zero_division=0)),
        "fold_pr_mean": float(np.mean(fold_pr)) if fold_pr else float("nan"),
        "fold_pr_std": float(np.std(fold_pr)) if fold_pr else float("nan"),
        "poly_pr_auc": float(poly_pr),
        "poly_roc_auc": float(poly_roc),
        "oof_prob": oof_prob,
        "importances": np.mean(importances, axis=0) if importances else None,
    }


def run_ablation_suite(
    title: str,
    df: pd.DataFrame,
    y: np.ndarray,
    *,
    show_random_cv: bool = True,
    show_importances: bool = True,
) -> dict[str, dict[str, object]]:
    n_pos_px = int((y == 1).sum())
    n_neg_px = int((y == 0).sum())
    n_pos_poly = int(df.loc[y == 1, "fid"].nunique())
    n_neg_poly = int(df.loc[y == 0, "fid"].nunique())
    n_pos_blk = int(df.loc[y == 1, "block_id"].nunique())
    n_neg_blk = int(df.loc[y == 0, "block_id"].nunique())

    print(f"\n{'=' * 95}")
    print(f"{title}")
    print(
        f"Пиксели: {len(df)} (pos={n_pos_px} [{y.mean():.1%}], neg={n_neg_px}) | "
        f"Полигоны: pos={n_pos_poly}, neg={n_neg_poly} | Блоки: pos={n_pos_blk}, neg={n_neg_blk}"
    )
    print(f"{'=' * 95}")

    rows = []
    results: dict[str, dict[str, object]] = {}
    for name, cols in ABLATION_SETS:
        res_sp = evaluate_cv(df, y, cols, spatial=True, model_kind="rf")
        results[name] = res_sp
        rec = {
            "Набор признаков": name,
            "k": len(cols),
            "Sp PR-AUC": round(res_sp["pr_auc"], 3),
            "Sp ROC-AUC": round(res_sp["roc_auc"], 3),
            "Poly PR": round(res_sp["poly_pr_auc"], 3),
            "Poly ROC": round(res_sp["poly_roc_auc"], 3),
            "F2": round(res_sp["f2"], 3),
            "Rec": round(res_sp["recall"], 3),
            "Prec": round(res_sp["precision"], 3),
        }
        if show_random_cv:
            res_rnd = evaluate_cv(df, y, cols, spatial=False, model_kind="rf")
            rec["Rnd PR"] = round(res_rnd["pr_auc"], 3)
            rec["Rnd ROC"] = round(res_rnd["roc_auc"], 3)
        rows.append(rec)

    # Быстрый линейный контроль (LogReg на полном S2 без FABDEM и на полном наборе)
    for lr_name, cols in [("LogReg: Только S2", S2_ALL_COLS), ("LogReg: Полный (S2+DEM)", FABDEM_COLS + S2_ALL_COLS)]:
        res_lr = evaluate_cv(df, y, cols, spatial=True, model_kind="logreg")
        rec = {
            "Набор признаков": lr_name,
            "k": len(cols),
            "Sp PR-AUC": round(res_lr["pr_auc"], 3),
            "Sp ROC-AUC": round(res_lr["roc_auc"], 3),
            "Poly PR": round(res_lr["poly_pr_auc"], 3),
            "Poly ROC": round(res_lr["poly_roc_auc"], 3),
            "F2": round(res_lr["f2"], 3),
            "Rec": round(res_lr["recall"], 3),
            "Prec": round(res_lr["precision"], 3),
        }
        if show_random_cv:
            res_lr_rnd = evaluate_cv(df, y, cols, spatial=False, model_kind="logreg")
            rec["Rnd PR"] = round(res_lr_rnd["pr_auc"], 3)
            rec["Rnd ROC"] = round(res_lr_rnd["roc_auc"], 3)
        rows.append(rec)

    res_df = pd.DataFrame(rows)
    print(res_df.to_string(index=False))

    if show_importances:
        full_key = "5. + S2 осень (полный)"
        s2_key = "6. Только S2 (без FABDEM)"
        for key, cols in ((full_key, dict(ABLATION_SETS)[full_key]), (s2_key, dict(ABLATION_SETS)[s2_key])):
            imp = results[key]["importances"]
            top = sorted(zip(cols, imp), key=lambda x: x[1], reverse=True)[:10]
            top_str = ", ".join(f"{c}={v:.3f}" for c, v in top)
            print(f"  Top-10 признаков [{key}]: {top_str}")

    return results


def print_spectral_profiles(df: pd.DataFrame) -> None:
    print("\n=== СПЕКТРАЛЬНЫЕ И РЕЛЬЕФНЫЕ МЕДИАНЫ ПО ПОДТИПАМ (буфер -15 м) ===")
    cols = [
        "dem", "slope_deg", "NDVI_sum_mean", "NDVI_aut_mean", "dNDVI",
        "NDMI_sum_mean", "NDMI_aut_mean", "dNDMI",
        "B5_mean", "B8_mean", "B11_mean", "B12_mean", "NDVI_sum_std", "B8_std", "clear_obs",
    ]
    med = df.groupby("subtype")[cols].median().round(3)
    print(med.to_string())


def print_error_diagnostics(df: pd.DataFrame, y: np.ndarray, results: dict[str, dict[str, object]]) -> None:
    print("\n=== РАЗБОР OOF-ВЕРОЯТНОСТЕЙ ПО ПОЛИГОНАМ (FABDEM vs Полный vs Только S2) ===")
    diag = df[["fid", "subtype", "block_id", "dem", "esa_frac_10"]].copy()
    diag["y"] = y
    diag["p_dem"] = results["1. Только FABDEM"]["oof_prob"]
    diag["p_full"] = results["5. + S2 осень (полный)"]["oof_prob"]
    diag["p_s2"] = results["6. Только S2 (без FABDEM)"]["oof_prob"]

    # Сводка по подтипам
    sub_sum = diag.groupby("subtype").agg(
        n_px=("y", "count"),
        p_dem_med=("p_dem", "median"),
        p_full_med=("p_full", "median"),
        p_s2_med=("p_s2", "median"),
        err_dem=("p_dem", lambda s: float(((s >= 0.5).astype(int) != diag.loc[s.index, "y"]).mean())),
        err_full=("p_full", lambda s: float(((s >= 0.5).astype(int) != diag.loc[s.index, "y"]).mean())),
        err_s2=("p_s2", lambda s: float(((s >= 0.5).astype(int) != diag.loc[s.index, "y"]).mean())),
    ).round(3)
    print(sub_sum.to_string())

    # Топ самых сложных полигонов (где p_dem, p_full или p_s2 ошибаются или на грани)
    poly_diag = diag.groupby(["fid", "subtype", "block_id"], as_index=False).agg(
        n_px=("y", "count"),
        y=("y", "first"),
        h_mean=("dem", "mean"),
        esaT=("esa_frac_10", "mean"),
        p_dem=("p_dem", "mean"),
        p_full=("p_full", "mean"),
        p_s2=("p_s2", "mean"),
    )
    poly_diag["h_mean"] = poly_diag["h_mean"].round(0).astype(int)
    for c in ("esaT", "p_dem", "p_full", "p_s2"):
        poly_diag[c] = poly_diag[c].round(3)

    interesting = poly_diag[
        ((poly_diag["y"] == 0) & ((poly_diag["p_dem"] >= 0.25) | (poly_diag["p_full"] >= 0.25) | (poly_diag["p_s2"] >= 0.25)))
        | ((poly_diag["y"] == 1) & ((poly_diag["p_dem"] <= 0.70) | (poly_diag["p_full"] <= 0.70) | (poly_diag["p_s2"] <= 0.70)))
    ].sort_values(["y", "p_full"], ascending=[True, False])

    print("\nСложные/показательные полигоны (например, высокогорная полонина или верхний ельник):")
    if len(interesting):
        print(interesting.to_string(index=False))
    else:
        print("  Нет полигонов в пограничной зоне.")


def main() -> None:
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 220)

    polys = gpd.read_file(PILOT_GPKG)
    fids = read_fids(PILOT_GPKG)
    polys["fid"] = fids if len(fids) == len(polys) else np.arange(1, len(polys) + 1)
    blocks = gpd.read_file(BLOCKS_GPKG)

    features, transform, shape = load_feature_rasters()

    print("=== ПИЛОТНЫЙ ТЕСТ СИГНАЛА (H2: FABDEM vs Sentinel-2) ===")
    print(f"Источник разметки: {PILOT_GPKG.name} ({len(polys)} полигонов)")
    print(f"Лимит пикселей на полигон: {MAX_PX_PER_POLY} | Порог субальпики: h >= {SUBALPINE_MIN_M:.0f} м")
    print("[OK] Проверка утечек: test_cells не загружаются; пересечения полигонов с test-блоками проверяются жёстким assert.")

    has_alnus = int((polys["class_id"] == 2).sum())
    print(f"Полигонов alnus (class_id == 2): {has_alnus}")

    # 1. Основной прогон на буферах -15 м и -30 м
    datasets: dict[float, pd.DataFrame] = {}
    for buf in (-15.0, -30.0):
        df_buf, dropped = extract_dataset(polys, blocks, features, transform, shape, buffer_m=buf)
        datasets[buf] = df_buf
        print(
            f"\n[Буфер {buf:+.0f} м] Извлечено {len(df_buf)} пикс. из {df_buf['fid'].nunique()} полигонов "
            f"({df_buf['block_id'].nunique()} train-блоков); отфильтровано полигонов: {len(dropped)} {dropped}"
        )
        print(
            f"  clear_obs (только диагностика, не в ML): min={df_buf['clear_obs'].min():.0f}, "
            f"p50={df_buf['clear_obs'].median():.0f}, max={df_buf['clear_obs'].max():.0f}"
        )

    df15 = datasets[-15.0]
    df30 = datasets[-30.0]

    print_spectral_profiles(df15)

    if has_alnus > 0:
        variants = [
            ("alnus -> 1 (включена в стланик)", lambda cid: (cid >= 1).astype(int)),
            ("alnus -> 0 (hard negative)", lambda cid: (cid == 1).astype(int)),
        ]
    else:
        print("\n[INFO] Полигонов alnus пока 0 — сравнение alnus->1 vs alnus->0 запустится автоматически при их добавлении.")
        variants = [("pinus_mugo (1) vs фон (0)", lambda cid: (cid == 1).astype(int))]

    for v_name, target_fn in variants:
        y15 = target_fn(df15["class_id"].to_numpy())
        res15 = run_ablation_suite(
            f"БУФЕР -15 м | {v_name} | Spatial StratifiedGroupKFold vs Random KFold",
            df15,
            y15,
            show_random_cv=True,
            show_importances=True,
        )
        print_error_diagnostics(df15, y15, res15)

        y30 = target_fn(df30["class_id"].to_numpy())
        run_ablation_suite(
            f"БУФЕР -30 м | {v_name} | Spatial StratifiedGroupKFold vs Random KFold",
            df30,
            y30,
            show_random_cv=True,
            show_importances=False,
        )

    # 2. Проверка с весами 1/n_poly (равный вес каждого полигона, буфер -15 м)
    y15_base = (df15["class_id"].to_numpy() == 1).astype(int)
    print(f"\n{'=' * 95}")
    print("КОНТРОЛЬ ВЕСОВ 1/n_poly (равный вес полигона, буфер -15 м, Spatial CV)")
    print(f"{'=' * 95}")
    w_rows = []
    for name, cols in ABLATION_SETS:
        rw = evaluate_cv(df15, y15_base, cols, spatial=True, model_kind="rf", use_poly_weights=True)
        w_rows.append(
            {
                "Набор признаков": name,
                "Sp PR-AUC": round(rw["pr_auc"], 3),
                "Sp ROC-AUC": round(rw["roc_auc"], 3),
                "Poly PR": round(rw["poly_pr_auc"], 3),
                "Poly ROC": round(rw["poly_roc_auc"], 3),
                "F2": round(rw["f2"], 3),
            }
        )
    print(pd.DataFrame(w_rows).to_string(index=False))

    # 3. КРИТИЧЕСКАЯ ДИАГНОСТИКА: pinus_mugo vs spruce (оба имеют ESA Tree ~ 1.0!)
    df_ps = df15[df15["subtype"].isin(["pinus_mugo", "spruce"])].reset_index(drop=True)
    y_ps = (df_ps["subtype"] == "pinus_mugo").astype(int).to_numpy()
    if df_ps.loc[y_ps == 0, "block_id"].nunique() >= 2:
        run_ablation_suite(
            "КЛЮЧЕВАЯ ДИАГНОСТИКА: pinus_mugo vs spruce (оба — ESA Tree = 1.0, буфер -15 м)",
            df_ps,
            y_ps,
            show_random_cv=False,
            show_importances=True,
        )

    # 4. Диагностика: pinus_mugo vs meadow
    df_pm = df15[df15["subtype"].isin(["pinus_mugo", "meadow"])].reset_index(drop=True)
    y_pm = (df_pm["subtype"] == "pinus_mugo").astype(int).to_numpy()
    if df_pm.loc[y_pm == 0, "block_id"].nunique() >= 2:
        run_ablation_suite(
            "ДИАГНОСТИКА: pinus_mugo vs meadow (буфер -15 м)",
            df_pm,
            y_pm,
            show_random_cv=False,
            show_importances=False,
        )


if __name__ == "__main__":
    main()
