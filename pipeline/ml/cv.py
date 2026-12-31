"""Пространственная кросс-валидация (5-fold StratifiedGroupKFold), ablation, learning curve и калибровка."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score, brier_score_loss, fbeta_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from pipeline.core.paths import DEFAULT_PATHS, ProjectPaths
from pipeline.ml.calibration import OOFPlattCalibrator
from pipeline.ml.dataset import (
    SEED,
    compute_polygon_balanced_weights,
    extract_train_dataset,
    load_rasters,
    load_train_polygons_and_blocks,
)
from pipeline.ml.features import ABLATION_SETS, resolve_feature_cols
from pipeline.ml.metrics import EPS, compute_metrics, reliability_bins
from pipeline.ml.models import (
    CatBoostZherepModel,
    EsaProxyModel,
    LogRegModel,
    RandomForestModel,
    RuleBasedModel,
    fit_predict_catboost_fold,
    fit_rule_based,
)

N_SPLITS: int = 5


def make_splits(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    spatial: bool,
    n_splits: int = N_SPLITS,
    seed: int = SEED,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Построить пространственные (StratifiedGroupKFold) или случайные (StratifiedKFold) фолды."""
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


@dataclass
class TrainSuiteResult:
    """Полный результат обучения, CV, калибровки и финальных моделей строго на Train-блоках."""

    feature_set: str
    active_cols: list[str]
    features: dict[str, np.ndarray]
    dem_profile: dict[str, Any]
    polys_total: int
    df: pd.DataFrame
    dropped: list[int]
    y: np.ndarray
    sample_weight: np.ndarray
    pi_train: float
    pi_train_unweighted: float
    cb_grid_rows: list[dict[str, Any]]
    best_cfg: dict[str, Any]
    median_best_iter: int
    final_iters: int
    model_rows: list[dict[str, Any]]
    rule_fold_params: list[tuple[float, float, float, float]]
    final_rule_params: tuple[float, float, float, float]
    ablation_rows: list[dict[str, Any]]
    lc_rows: list[dict[str, Any]]
    calibrator: OOFPlattCalibrator
    cal_before: dict[str, Any]
    cal_after: dict[str, Any]
    rel_before: list[dict[str, Any]]
    rel_after: list[dict[str, Any]]
    top_fi: list[tuple[str, float]]
    final_cb: CatBoostZherepModel
    final_lr: LogRegModel
    final_rf: RandomForestModel


def fit_train_suite(
    feature_set: str,
    *,
    paths: ProjectPaths = DEFAULT_PATHS,
    seed: int = SEED,
) -> TrainSuiteResult:
    """Прогнать обучение, Spatial/Random CV, ablation, learning curve и калибровку СТРОГО на train-блоках."""
    active_cols = resolve_feature_cols(feature_set)
    print(f"=== STEP 2 (feature_set={feature_set}, {len(active_cols)} features, clear_obs excluded) ===")

    polys, blocks = load_train_polygons_and_blocks(paths)
    features, dem_profile = load_rasters(paths)
    transform = dem_profile["transform"]
    shape = (int(dem_profile["height"]), int(dem_profile["width"]))

    df, dropped = extract_train_dataset(polys, blocks, features, transform, shape, seed=seed)
    y = (df["class_id"].to_numpy() == 1).astype(int)
    groups = df["block_id"].to_numpy()
    sample_weight = df["sample_weight"].to_numpy(dtype=np.float64)
    X_all = df[active_cols].to_numpy(dtype=np.float32)

    print(
        f"Polygons: loaded={len(polys)}, used={df['fid'].nunique()} (dropped: {dropped}), "
        f"blocks={df['block_id'].nunique()} (pos={df.loc[y == 1, 'block_id'].nunique()}, "
        f"neg={df.loc[y == 0, 'block_id'].nunique()}), "
        f"px={len(df)} (pos={int(y.sum())}, raw={y.mean():.1%}, "
        f"poly_balanced={float(np.average(y, weights=sample_weight)):.1%})"
    )

    sp_splits = make_splits(X_all, y, groups, spatial=True, n_splits=N_SPLITS, seed=seed)
    rnd_splits = make_splits(X_all, y, groups, spatial=False, n_splits=N_SPLITS, seed=seed)

    # 1. Подбор CatBoost (depth in {4,6}, l2 in {3,10}) по Spatial OOF с polygon-balanced весами
    print(f"\n=== 1. CatBoost GRID SEARCH (Spatial {len(sp_splits)}-fold GroupKFold, {feature_set}) ===")
    cb_grid_rows: list[dict[str, Any]] = []
    best_cfg: dict[str, Any] = {"depth": 4, "l2_leaf_reg": 3.0}
    best_key = (-1.0, -1e9)
    best_sp_margins = np.zeros(len(y), dtype=np.float64)
    best_iters: list[int] = []

    for depth in (4, 6):
        for l2_reg in (3.0, 10.0):
            oof_m = np.full(len(y), np.nan, dtype=np.float64)
            fold_iters: list[int] = []
            for fold_idx, (tr, va) in enumerate(sp_splits):
                m_va, bi = fit_predict_catboost_fold(
                    X_all[tr],
                    y[tr],
                    groups[tr],
                    X_all[va],
                    depth=depth,
                    l2_leaf_reg=l2_reg,
                    spatial=True,
                    sample_weight=sample_weight[tr],
                    seed=seed,
                    fold_idx=fold_idx,
                )
                oof_m[va] = m_va
                fold_iters.append(bi)
            p_oof = expit(oof_m)
            met = compute_metrics(y, p_oof, (p_oof >= 0.5).astype(int), sample_weight=sample_weight)
            key = (float(met["pr_auc"] or 0.0), -float(met["log_loss"] or 1e9))
            cb_grid_rows.append(
                {"depth": depth, "l2_leaf_reg": l2_reg, "med_iter": int(np.median(fold_iters)), **met}
            )
            if key > best_key:
                best_key = key
                best_cfg = {"depth": depth, "l2_leaf_reg": l2_reg}
                best_sp_margins = oof_m.copy()
                best_iters = fold_iters

    print(pd.DataFrame(cb_grid_rows).to_string(index=False))
    median_best_iter = int(np.median(best_iters))
    print(f"Selected: {best_cfg}, median_best_iter={median_best_iter}")

    # 2. Сравнение 5 моделей (Spatial vs Random CV)
    print("\n=== 2. COMPARISON OF 5 MODELS (Spatial vs Random CV, polygon-balanced) ===")
    model_rows: list[dict[str, Any]] = []
    rule_fold_params: list[tuple[float, float, float, float]] = []

    esa20 = EsaProxyModel.predict_shrub20(df)
    model_rows.append(
        {
            "model": "ESA Proxy (Shrub 20)",
            "cv": "deterministic",
            **compute_metrics(
                y,
                esa20,
                (esa20 >= 0.5).astype(int),
                include_proper_scoring=False,
                sample_weight=sample_weight,
            ),
        }
    )
    esa_hi = EsaProxyModel.predict_tree_shrub_high(df)
    model_rows.append(
        {
            "model": "ESA Proxy (Tree+Shrub h>=1500)",
            "cv": "deterministic",
            **compute_metrics(
                y,
                esa_hi,
                (esa_hi >= 0.5).astype(int),
                include_proper_scoring=False,
                sample_weight=sample_weight,
            ),
        }
    )

    for cv_name, splits, is_sp in (("Spatial", sp_splits, True), ("Random", rnd_splits, False)):
        rb_pred = np.zeros(len(y), dtype=int)
        for tr, va in splits:
            rb = RuleBasedModel().fit(df.iloc[tr], y[tr], sample_weight=sample_weight[tr])
            if is_sp:
                rule_fold_params.append(rb.params)
            rb_pred[va] = rb.predict(df.iloc[va])
        model_rows.append(
            {
                "model": "Rule-based Baseline",
                "cv": cv_name,
                **compute_metrics(y, None, rb_pred, is_binary_only=True, sample_weight=sample_weight),
            }
        )

        lr_prob = np.zeros(len(y), dtype=np.float64)
        for tr, va in splits:
            lr_clf = LogRegModel(seed=seed).fit(
                X_all[tr],
                y[tr],
                groups=groups[tr],
                sample_weight=sample_weight[tr],
                spatial=is_sp,
            )
            lr_prob[va] = lr_clf.predict_proba(X_all[va])
        model_rows.append(
            {
                "model": "LogReg (L2, CV-tuned C)",
                "cv": cv_name,
                **compute_metrics(y, lr_prob, (lr_prob >= 0.5).astype(int), sample_weight=sample_weight),
            }
        )

        rf_prob = np.zeros(len(y), dtype=np.float64)
        for tr, va in splits:
            rf_clf = RandomForestModel(seed=seed).fit(X_all[tr], y[tr], sample_weight=sample_weight[tr])
            rf_prob[va] = rf_clf.predict_proba(X_all[va])
        model_rows.append(
            {
                "model": "RandomForest",
                "cv": cv_name,
                **compute_metrics(y, rf_prob, (rf_prob >= 0.5).astype(int), sample_weight=sample_weight),
            }
        )

        if is_sp:
            cb_prob = expit(best_sp_margins)
        else:
            cb_m_rnd = np.full(len(y), np.nan, dtype=np.float64)
            for fold_idx, (tr, va) in enumerate(splits):
                m_va, _ = fit_predict_catboost_fold(
                    X_all[tr],
                    y[tr],
                    groups[tr],
                    X_all[va],
                    depth=int(best_cfg["depth"]),
                    l2_leaf_reg=float(best_cfg["l2_leaf_reg"]),
                    spatial=False,
                    sample_weight=sample_weight[tr],
                    seed=seed,
                    fold_idx=fold_idx,
                )
                cb_m_rnd[va] = m_va
            cb_prob = expit(cb_m_rnd)
        model_rows.append(
            {
                "model": f"CatBoost (d={best_cfg['depth']}, l2={best_cfg['l2_leaf_reg']:.0f})",
                "cv": cv_name,
                **compute_metrics(y, cb_prob, (cb_prob >= 0.5).astype(int), sample_weight=sample_weight),
            }
        )
    print(pd.DataFrame(model_rows).to_string(index=False))

    # 3. 6-шаговая Ablation Study (Spatial CV)
    print("\n=== 3. ABLATION STUDY (CatBoost, Spatial GroupKFold) ===")
    ablation_rows: list[dict[str, Any]] = []
    for name, cols in ABLATION_SETS:
        X_sub = df[cols].to_numpy(dtype=np.float32)
        oof_m = np.full(len(y), np.nan, dtype=np.float64)
        for fold_idx, (tr, va) in enumerate(sp_splits):
            m_va, _ = fit_predict_catboost_fold(
                X_sub[tr],
                y[tr],
                groups[tr],
                X_sub[va],
                depth=int(best_cfg["depth"]),
                l2_leaf_reg=float(best_cfg["l2_leaf_reg"]),
                spatial=True,
                sample_weight=sample_weight[tr],
                seed=seed,
                fold_idx=fold_idx,
            )
            oof_m[va] = m_va
        p_oof = expit(oof_m)
        ablation_rows.append(
            {
                "step": name,
                "k": len(cols),
                **compute_metrics(y, p_oof, (p_oof >= 0.5).astype(int), sample_weight=sample_weight),
            }
        )
    print(pd.DataFrame(ablation_rows).to_string(index=False))

    # 4. Learning Curve (25/50/75/100% полигонов)
    print(f"\n=== 4. LEARNING CURVE (CatBoost, {feature_set}) ===")
    poly_meta = df.groupby("fid", as_index=False).agg(class_id=("class_id", "first"))
    pos_fids = poly_meta.loc[poly_meta["class_id"] == 1, "fid"].to_numpy()
    neg_fids = poly_meta.loc[poly_meta["class_id"] != 1, "fid"].to_numpy()
    lc_rows: list[dict[str, Any]] = []

    for frac in (0.25, 0.50, 0.75, 1.00):
        seeds_to_run = (seed,) if frac == 1.0 else (42, 43, 44)
        pr_list: list[float] = []
        roc_list: list[float] = []
        f2_list: list[float] = []
        n_polys_list: list[int] = []
        n_px_list: list[int] = []
        skipped = 0

        for sd in seeds_to_run:
            if frac == 1.0:
                sel_fids = np.concatenate([pos_fids, neg_fids])
            else:
                r = np.random.default_rng(sd)
                np_k = max(3, int(round(len(pos_fids) * frac)))
                nn_k = max(3, int(round(len(neg_fids) * frac)))
                sel_fids = np.concatenate(
                    [
                        r.choice(pos_fids, size=min(np_k, len(pos_fids)), replace=False),
                        r.choice(neg_fids, size=min(nn_k, len(neg_fids)), replace=False),
                    ]
                )
            sub_df = df[df["fid"].isin(sel_fids)].reset_index(drop=True)
            ys = (sub_df["class_id"].to_numpy() == 1).astype(int)
            gs = sub_df["block_id"].to_numpy()
            sw_s = compute_polygon_balanced_weights(sub_df["fid"].to_numpy())
            Xs = sub_df[active_cols].to_numpy(dtype=np.float32)
            if len(np.unique(gs[ys == 1])) < 3 or len(np.unique(gs[ys == 0])) < 3:
                skipped += 1
                continue
            splits_lc = make_splits(Xs, ys, gs, spatial=True, n_splits=N_SPLITS, seed=sd)
            oof_m = np.full(len(ys), np.nan, dtype=np.float64)
            for fold_idx, (tr, va) in enumerate(splits_lc):
                m_va, _ = fit_predict_catboost_fold(
                    Xs[tr],
                    ys[tr],
                    gs[tr],
                    Xs[va],
                    depth=int(best_cfg["depth"]),
                    l2_leaf_reg=float(best_cfg["l2_leaf_reg"]),
                    spatial=True,
                    sample_weight=sw_s[tr],
                    seed=sd,
                    fold_idx=fold_idx,
                )
                oof_m[va] = m_va
            p_oof = expit(oof_m)
            pr_list.append(float(average_precision_score(ys, p_oof, sample_weight=sw_s)))
            roc_list.append(float(roc_auc_score(ys, p_oof, sample_weight=sw_s)))
            f2_list.append(
                float(fbeta_score(ys, (p_oof >= 0.5).astype(int), beta=2, sample_weight=sw_s, zero_division=0))
            )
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

    # 5. Честная кросс-фит OOF Platt-калибровка (Platt 1999 target smoothing, без ECE)
    print("\n=== 5. CatBoost CALIBRATION (Cross-fit OOF Platt Scaling, no ECE) ===")
    p_raw = expit(best_sp_margins)
    p_cal_oof = OOFPlattCalibrator.cross_fit_oof(
        best_sp_margins, y, sp_splits, sample_weight=sample_weight, use_target_smoothing=True
    )
    calibrator = OOFPlattCalibrator(use_target_smoothing=True).fit(
        best_sp_margins, y, sample_weight=sample_weight
    )
    pi_train = calibrator.pi_train
    pi_train_unweighted = float(y.mean())

    cal_before = {
        "stage": "Raw CatBoost OOF",
        "log_loss": round(float(log_loss(y, np.clip(p_raw, EPS, 1.0 - EPS), sample_weight=sample_weight)), 4),
        "brier": round(float(brier_score_loss(y, p_raw, sample_weight=sample_weight)), 4),
        "pr_auc": round(float(average_precision_score(y, p_raw, sample_weight=sample_weight)), 4),
    }
    cal_after = {
        "stage": "After Cross-fit OOF Platt (pi_real=pi_train)",
        "log_loss": round(float(log_loss(y, np.clip(p_cal_oof, EPS, 1.0 - EPS), sample_weight=sample_weight)), 4),
        "brier": round(float(brier_score_loss(y, p_cal_oof, sample_weight=sample_weight)), 4),
        "pr_auc": round(float(average_precision_score(y, p_cal_oof, sample_weight=sample_weight)), 4),
    }
    print(
        f"Platt (target-smoothed): a={calibrator.a:.4f}, b={calibrator.b:.4f}, "
        f"pi_train_weighted={pi_train:.4f}, pi_train_raw={pi_train_unweighted:.4f}"
    )
    print(pd.DataFrame([cal_before, cal_after]).to_string(index=False))
    rel_before = reliability_bins(y, p_raw, n_bins=5, blocks=groups, sample_weight=sample_weight, seed=seed)
    rel_after = reliability_bins(y, p_cal_oof, n_bins=5, blocks=groups, sample_weight=sample_weight, seed=seed)

    # 6. Финальные модели на полном train (для карты и возможного eval-test-once)
    final_cb = CatBoostZherepModel(
        depth=int(best_cfg["depth"]),
        l2_leaf_reg=float(best_cfg["l2_leaf_reg"]),
        seed=seed,
    )
    final_iters = final_cb.compute_sgld_iterations(median_best_iter)
    print(
        f"\n=== 6. TRAINING FINAL CatBoost (posterior_sampling=True, "
        f"lr={final_cb.learning_rate}, iterations={final_iters}) ==="
    )
    final_cb.fit_final(X_all, y, median_best_iter=median_best_iter, sample_weight=sample_weight)
    top_fi = final_cb.feature_importances(active_cols, top_k=10)
    print("Top-10 feature importances: " + ", ".join(f"{c}={v:.1f}" for c, v in top_fi))

    final_lr = LogRegModel(seed=seed).fit(X_all, y, groups=groups, sample_weight=sample_weight, spatial=True)
    final_rf = RandomForestModel(seed=seed).fit(X_all, y, sample_weight=sample_weight)
    final_rule_params = fit_rule_based(df, y, sample_weight=sample_weight)

    return TrainSuiteResult(
        feature_set=feature_set,
        active_cols=active_cols,
        features=features,
        dem_profile=dem_profile,
        polys_total=int(len(polys)),
        df=df,
        dropped=dropped,
        y=y,
        sample_weight=sample_weight,
        pi_train=pi_train,
        pi_train_unweighted=pi_train_unweighted,
        cb_grid_rows=cb_grid_rows,
        best_cfg=best_cfg,
        median_best_iter=median_best_iter,
        final_iters=final_iters,
        model_rows=model_rows,
        rule_fold_params=rule_fold_params,
        final_rule_params=final_rule_params,
        ablation_rows=ablation_rows,
        lc_rows=lc_rows,
        calibrator=calibrator,
        cal_before=cal_before,
        cal_after=cal_after,
        rel_before=rel_before,
        rel_after=rel_after,
        top_fi=top_fi,
        final_cb=final_cb,
        final_lr=final_lr,
        final_rf=final_rf,
    )
