"""Сценарии Шага 2: self-test, preview (v0.6 без теста) и one-shot eval-test-once (v1.0)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import brier_score_loss

from pipeline.core.geo import CHORNOHORA_GRID, save_geotiff
from pipeline.core.io import sha256_file, sha256_json, write_json_atomic
from pipeline.core.paths import DEFAULT_PATHS, ProjectPaths
from pipeline.ml.calibration import OOFPlattCalibrator, apply_saerens_prior_shift
from pipeline.ml.cv import TrainSuiteResult, fit_train_suite
from pipeline.ml.dataset import BlindTestVault, SEED, compute_polygon_balanced_weights
from pipeline.ml.features import FULL_ML_COLS, S2_ONLY_COLS, validate_feature_list
from pipeline.ml.inference import predict_subalpine_map
from pipeline.ml.metrics import (
    analyze_mixed_density_bins,
    block_bootstrap_metrics,
    build_olofsson_sample_weights,
    compute_metrics,
    mcnemar_exact_p,
    olofsson_prevalence,
    reliability_bins,
    wilson_ci,
)
from pipeline.ml.models import VIRTUAL_ENSEMBLES_COUNT, predict_rule_based


def verify_router_compatibility(
    ml_npz_path: Path,
    *,
    paths: ProjectPaths = DEFAULT_PATHS,
) -> dict[str, Any]:
    """Проверить совместимость собранного NPZ-артефакта с router/cost_model.py напрямую (без importlib-хака)."""
    from router.cost_model import build_graph, load_config, load_layers

    cfg = load_config(paths.cost_config_path)
    esa_layers = load_layers(paths.base_v0_npz)
    ml_layers = load_layers(ml_npz_path)

    if set(ml_layers.keys()) != set(esa_layers.keys()):
        raise ValueError("Keys mismatch vs layers_v0_esa.npz")
    for k in ("dem", "p_zherep", "unc_ens", "clear_obs"):
        if np.isnan(ml_layers[k]).any():
            raise ValueError(f"NaN in {k}")
    if ml_layers["p_zherep"].shape != CHORNOHORA_GRID.shape:
        raise ValueError(f"Unexpected grid shape: {ml_layers['p_zherep'].shape}")
    if float(ml_layers["p_zherep"].min()) < 0.0 or float(ml_layers["p_zherep"].max()) > 1.0:
        raise ValueError("p_zherep out of [0, 1]")
    if float(ml_layers["unc_ens"].min()) < 0.0:
        raise ValueError("unc_ens must be non-negative")

    g_esa = build_graph(esa_layers, cfg, mode="esa")
    g_ml = build_graph(ml_layers, cfg, mode="ml")
    e_esa = g_esa["edge_cost"]
    e_ml = g_ml["edge_cost"]
    finite = np.isfinite(e_esa) & np.isfinite(e_ml)
    gt_cnt = int((e_ml[finite] > e_esa[finite]).sum())
    fin_cnt = int(finite.sum())

    res: dict[str, Any] = {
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


def write_layers_and_manifest(
    *,
    npz_path: Path,
    manifest_path: Path,
    version: str,
    suite: TrainSuiteResult,
    p_zherep: np.ndarray,
    unc_ens: np.ndarray,
    clear_obs: np.ndarray,
    test_evaluated: bool,
    test_n: int | None,
    pi_real: float | None,
    paths: ProjectPaths = DEFAULT_PATHS,
) -> float:
    """Собрать версионированный layers_*.npz поверх базовых слоёв v0 и записать manifest JSON."""
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    with np.load(paths.base_v0_npz, allow_pickle=False) as base_data:
        payload = {k: base_data[k] for k in base_data.files}
    payload["p_zherep"] = p_zherep
    payload["unc_ens"] = unc_ens
    payload["clear_obs"] = clear_obs
    np.savez_compressed(npz_path, **payload)
    size_mb = npz_path.stat().st_size / (1024 * 1024)

    tf = suite.dem_profile["transform"]
    manifest: dict[str, Any] = {
        "version": version,
        "test_evaluated": test_evaluated,
        "n_test_cells": test_n,
        "feature_set": suite.feature_set,
        "n_features": len(suite.active_cols),
        "features": suite.active_cols,
        "clear_obs_in_ml": False,
        "grid": {
            "crs": CHORNOHORA_GRID.crs,
            "width": int(suite.dem_profile["width"]),
            "height": int(suite.dem_profile["height"]),
            "crsTransform": [float(tf.a), float(tf.b), float(tf.c), float(tf.d), float(tf.e), float(tf.f)],
        },
        "sentinel2": {
            "collection": "COPERNICUS/S2_SR_HARMONIZED + Cloud Score+",
            "seasons": [2024, 2025, 2026],
            "ndmi_formula": "(B8 - B11) / (B8 + B11)",
        },
        "model": {
            "type": f"CatBoostClassifier (posterior_sampling=True, virtual_ensembles_count={VIRTUAL_ENSEMBLES_COUNT})",
            "hyperparams": suite.best_cfg,
            "final_learning_rate": suite.final_cb.learning_rate,
            "final_iterations": suite.final_iters,
            "polygon_balanced_weights": True,
            "zero_eval_serving_skew": True,
            "calibration": "OOF Platt Scaling (Platt 1999 target smoothing) + Saerens et al. (2002) prior shift",
            "platt_a": round(suite.calibrator.a, 6),
            "platt_b": round(suite.calibrator.b, 6),
            "pi_train": round(suite.pi_train, 6),
            "pi_train_unweighted": round(suite.pi_train_unweighted, 6),
            "pi_real_used": round(pi_real if pi_real is not None else suite.pi_train, 6),
        },
        "train_summary": {
            "n_polygons_used": int(suite.df["fid"].nunique()),
            "n_blocks": int(suite.df["block_id"].nunique()),
            "n_pixels": int(len(suite.df)),
            "dropped_fids": suite.dropped,
        },
        "source_sha256": {
            "chornohora_s2_30m.tif": sha256_file(paths.s2_tif),
            "chornohora_fabdem_30m.tif": sha256_file(paths.dem_tif),
            "chornohora_esa_frac_30m.tif": sha256_file(paths.esa_tif),
            "osm_masks.npz": sha256_file(paths.osm_npz),
            "train_polygons_pilot.gpkg": sha256_file(paths.train_polygons_gpkg),
        },
        "artifact_npz": str(npz_path.relative_to(paths.root)),
        "artifact_npz_mb": round(size_mb, 2),
    }
    write_json_atomic(manifest_path, manifest)
    return size_mb


def run_self_test() -> None:
    """Быстрый self-test статистик, калибратора, весов и anti-leak гардов (без чтения теста)."""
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
    ow = build_olofsson_sample_weights(s_syn, {"A": 0.2, "B": 0.8})
    assert abs(float(ow.mean()) - 1.0) < 1e-9

    mc = mcnemar_exact_p(
        np.array([1, 1, 1, 0, 0, 0]),
        np.array([1, 1, 1, 0, 0, 0]),
        np.array([0, 0, 0, 0, 0, 0]),
    )
    assert mc["b_a_only"] == 3 and mc["c_b_only"] == 0 and abs(float(mc["p_exact"]) - 0.25) < 1e-6

    rng = np.random.default_rng(7)
    yb = np.array([1] * 20 + [0] * 40)
    pb = np.clip(yb * 0.6 + rng.uniform(0.0, 0.4, size=60), 0.01, 0.99)
    bl = np.repeat(np.arange(10), 6)
    bb = block_bootstrap_metrics(yb, pb, bl, n_boot=200, seed=7)
    assert bb["pr_auc_ci95"][0] <= bb["pr_auc_ci95"][1]
    assert bb["roc_auc_ci95"][0] <= bb["roc_auc_ci95"][1]
    assert bb["f2_ci95"][0] <= bb["f2_ci95"][1]

    # Проверка Platt target smoothing на линейно разделимой выборке
    sep_z = np.array([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0])
    sep_y = np.array([0, 0, 0, 1, 1, 1])
    cal = OOFPlattCalibrator(use_target_smoothing=True).fit(sep_z, sep_y)
    assert 0.0 < cal.a < 10.0

    # Проверка балансировки весов полигонов
    pw = compute_polygon_balanced_weights(np.array([1] * 30 + [2] * 3))
    assert abs(float(pw[:30].sum()) - float(pw[30:].sum())) < 1e-9

    validate_feature_list(S2_ONLY_COLS)
    validate_feature_list(FULL_ML_COLS)
    assert "clear_obs" not in S2_ONLY_COLS and "clear_obs" not in FULL_ML_COLS
    assert "dem" not in S2_ONLY_COLS and "slope_deg" not in S2_ONLY_COLS
    print(
        "[SELF-TEST OK] Saerens, Wilson CI, Olofsson, McNemar, block bootstrap, "
        "Platt target smoothing, polygon weights, feature guards passed."
    )


def run_preview(feature_set: str, *, paths: ProjectPaths = DEFAULT_PATHS) -> None:
    """Полный прогон на Train + сборка артефакта v0.6 (СТРОГО без обращения к тесту)."""
    t0 = time.perf_counter()
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 220)
    paths.preview_dir.mkdir(parents=True, exist_ok=True)
    paths.art_dir.mkdir(parents=True, exist_ok=True)

    suite = fit_train_suite(feature_set, paths=paths)
    p_zherep, unc_ens, clear_obs, sanity = predict_subalpine_map(suite, pi_real=suite.pi_train)

    v05_cmp: dict[str, Any] | None = None
    if paths.pilot_v05_report.exists():
        v05 = json.loads(paths.pilot_v05_report.read_text(encoding="utf-8"))
        v05_elev = {r["belt"]: r for r in v05["full_map_sanity"]["by_elevation"]}
        v05_esa = {r["stratum"]: r for r in v05["full_map_sanity"]["by_esa"]}
        print("\n=== 8. COMPARISON: v0.6 vs v0.5 (full+FABDEM) BY ELEVATION BELT ===")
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
    npz_path = paths.art_dir / f"layers_v0_6_{tag}.npz"
    manifest_path = paths.art_dir / f"manifest_v0_6_{tag}.json"
    prob_tif = paths.preview_dir / "p_zherep_v0_6.tif"
    unc_tif = paths.preview_dir / "unc_ens_v0_6.tif"
    report_json = paths.preview_dir / "step2_preview_report.json"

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
        pi_real=suite.pi_train,
        paths=paths,
    )
    save_geotiff(prob_tif, p_zherep, suite.dem_profile)
    save_geotiff(unc_tif, unc_ens, suite.dem_profile)

    router_check = verify_router_compatibility(npz_path, paths=paths)

    report = {
        "status": f"step2_preview_{tag}_no_test",
        "warning": (
            "Gold Standard Test (test_cells_blind_150.gpkg) NOT read. "
            "Do NOT open p_zherep_v0_6.tif or *_3857.png while labeling remaining blind test cells."
        ),
        "data_summary": {
            "n_polygons_total": suite.polys_total,
            "n_polygons_used": int(suite.df["fid"].nunique()),
            "dropped_fids": suite.dropped,
            "n_blocks": int(suite.df["block_id"].nunique()),
            "n_pixels": int(len(suite.df)),
            "n_pos_px": int(suite.y.sum()),
            "base_rate_weighted": round(suite.pi_train, 4),
            "base_rate_unweighted": round(suite.pi_train_unweighted, 4),
            "polygon_balanced_weights": True,
            "feature_set": feature_set,
            "n_features": len(suite.active_cols),
            "features": suite.active_cols,
            "subtypes_polys": {
                str(k): int(v) for k, v in suite.df.groupby("subtype")["fid"].nunique().items()
            },
        },
        "catboost_grid": suite.cb_grid_rows,
        "selected_catboost": {
            **suite.best_cfg,
            "median_best_iter": suite.median_best_iter,
            "final_learning_rate": suite.final_cb.learning_rate,
            "final_iters": suite.final_iters,
        },
        "models_cv": suite.model_rows,
        "ablation_spatial": suite.ablation_rows,
        "learning_curve_spatial": suite.lc_rows,
        "calibration": {
            "method": "Cross-fit OOF Platt Scaling (Platt 1999 target smoothing) + Saerens prior shift (preview: pi_real == pi_train)",
            "platt_a": round(suite.calibrator.a, 6),
            "platt_b": round(suite.calibrator.b, 6),
            "before": suite.cal_before,
            "after": suite.cal_after,
            "reliability_5bin_before": suite.rel_before,
            "reliability_5bin_after": suite.rel_after,
        },
        "top10_feature_importance": [
            {"feature": c, "importance": round(float(v), 3)} for c, v in suite.top_fi
        ],
        "full_map_sanity": sanity,
        "compare_vs_v05": v05_cmp,
        "router_compatibility": router_check,
        "artifacts": {
            "layers_npz": str(npz_path.relative_to(paths.root)),
            "layers_npz_mb": round(size_mb, 2),
            "manifest_json": str(manifest_path.relative_to(paths.root)),
            "p_zherep_tif": str(prob_tif.relative_to(paths.root)),
            "unc_ens_tif": str(unc_tif.relative_to(paths.root)),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    write_json_atomic(report_json, report)
    print(f"\n[OK] {npz_path} ({size_mb:.2f} MB)")
    print(f"[OK] {manifest_path}")
    print(f"[OK] {report_json}")
    print(f"[OK] Elapsed: {report['elapsed_sec']} s | TEST NOT READ!")


def run_eval_test_once(
    feature_set: str,
    confirm_one_shot: bool,
    *,
    paths: ProjectPaths = DEFAULT_PATHS,
) -> None:
    """Однократная оценка на закрытом Gold Standard Test с Olofsson-взвешиванием и сборкой layers_v1.npz."""
    if not confirm_one_shot:
        raise SystemExit(
            "REFUSED: --mode eval-test-once unseals the blind test set EXACTLY ONCE. "
            "Add --confirm-one-shot only when labeling is permanently frozen."
        )

    paths.exp1_dir.mkdir(parents=True, exist_ok=True)
    paths.art_dir.mkdir(parents=True, exist_ok=True)

    suite = fit_train_suite(feature_set, paths=paths)
    active_cols = suite.active_cols
    features = suite.features
    grid_shape = (int(suite.dem_profile["height"]), int(suite.dem_profile["width"]))

    model_config_hash = sha256_json(
        {
            "feature_set": feature_set,
            "best_cfg": suite.best_cfg,
            "final_iters": suite.final_iters,
            "calibrator": suite.calibrator.to_dict(),
            "train_gpkg_sha256": sha256_file(paths.train_polygons_gpkg),
        }
    )

    vault = BlindTestVault(paths)
    bundle = vault.unseal_once(
        confirm_one_shot=True,
        feature_set=feature_set,
        grid_shape=grid_shape,
        model_config_hash=model_config_hash,
    )

    pi_real, pi_se = olofsson_prevalence(bundle.y_test, bundle.strata, bundle.stratum_weights)
    print(
        f"\n[ONE-SHOT TEST] n={len(bundle.y_test)} (pos={int(bundle.y_test.sum())}, "
        f"mixed={int(bundle.mixed_mask.sum())}), pi_real={pi_real:.4f} ± {pi_se:.4f}"
    )

    rr, cc = bundle.rr, bundle.cc
    X_test = np.column_stack([features[col][rr, cc] for col in active_cols]).astype(np.float32)
    df_test_meta = pd.DataFrame(
        {
            "dem": features["dem"][rr, cc],
            "NDVI_sum_mean": features["NDVI_sum_mean"][rr, cc],
            "NDMI_sum_mean": features["NDMI_sum_mean"][rr, cc],
        }
    )

    esa20_t = features["esa_frac_20"][rr, cc].astype(np.float64)
    esa_hi_t = np.clip(
        np.where(df_test_meta["dem"].to_numpy() >= 1500.0, features["esa_frac_10"][rr, cc] + esa20_t, 0.0),
        0.0,
        1.0,
    )
    rb_pred_t = predict_rule_based(df_test_meta, suite.final_rule_params)
    lr_p_t = suite.final_lr.predict_proba(X_test)
    rf_p_t = suite.final_rf.predict_proba(X_test)

    cb_raw_m = suite.final_cb.predict_raw_margins(X_test)
    cb_raw_p = expit(cb_raw_m)
    cb_platt_p = suite.calibrator.predict_proba(cb_raw_m, pi_real=None)
    cb_saerens_p = suite.calibrator.predict_proba(cb_raw_m, pi_real=pi_real)

    y_test = bundle.y_test
    b_ids = bundle.block_ids
    olofsson_w = bundle.olofsson_sample_weights

    def summarize_test(
        name: str,
        probs: np.ndarray | None,
        preds: np.ndarray,
        *,
        sample_weight: np.ndarray | None,
        binary_only: bool = False,
        include_proper_scoring: bool = True,
    ) -> dict[str, Any]:
        tp = int(((preds == 1) & (y_test == 1)).sum())
        n_pos = int((y_test == 1).sum())
        n_pred = int((preds == 1).sum())
        rec_ci = wilson_ci(tp, n_pos)
        pre_ci = wilson_ci(tp, n_pred)
        row: dict[str, Any] = {
            "model": name,
            **compute_metrics(
                y_test,
                probs,
                preds,
                is_binary_only=binary_only,
                include_proper_scoring=include_proper_scoring,
                sample_weight=sample_weight,
            ),
            "recall_wilson95_unweighted": [round(rec_ci[0], 4), round(rec_ci[1], 4)],
            "precision_wilson95_unweighted": [round(pre_ci[0], 4), round(pre_ci[1], 4)],
        }
        if (not binary_only) and probs is not None:
            row.update(
                block_bootstrap_metrics(
                    y_test, probs, b_ids, n_boot=1000, seed=SEED, sample_weight=sample_weight
                )
            )
        return row

    model_specs: list[tuple[str, np.ndarray | None, np.ndarray, bool, bool]] = [
        ("ESA Proxy (Shrub 20)", esa20_t, (esa20_t >= 0.5).astype(int), False, False),
        ("ESA Proxy (Tree+Shrub h>=1500)", esa_hi_t, (esa_hi_t >= 0.5).astype(int), False, False),
        ("Rule-based Baseline", None, rb_pred_t, True, False),
        ("LogReg (L2, CV-tuned C)", lr_p_t, (lr_p_t >= 0.5).astype(int), False, True),
        ("RandomForest", rf_p_t, (rf_p_t >= 0.5).astype(int), False, True),
        ("CatBoost (Raw)", cb_raw_p, (cb_raw_p >= 0.5).astype(int), False, True),
        ("CatBoost (Platt+Saerens)", cb_saerens_p, (cb_saerens_p >= 0.5).astype(int), False, True),
    ]

    test_table_weighted = [
        summarize_test(
            name,
            probs,
            preds,
            sample_weight=olofsson_w,
            binary_only=bin_only,
            include_proper_scoring=proper,
        )
        for name, probs, preds, bin_only, proper in model_specs
    ]
    test_table_unweighted = [
        summarize_test(
            name,
            probs,
            preds,
            sample_weight=None,
            binary_only=bin_only,
            include_proper_scoring=proper,
        )
        for name, probs, preds, bin_only, proper in model_specs
    ]

    mcnemar = {
        "CatBoost_vs_ESA20": mcnemar_exact_p(y_test, (cb_saerens_p >= 0.5).astype(int), (esa20_t >= 0.5).astype(int)),
        "CatBoost_vs_ESA_hi": mcnemar_exact_p(y_test, (cb_saerens_p >= 0.5).astype(int), (esa_hi_t >= 0.5).astype(int)),
        "CatBoost_vs_Rule": mcnemar_exact_p(y_test, (cb_saerens_p >= 0.5).astype(int), rb_pred_t),
        "CatBoost_vs_LogReg": mcnemar_exact_p(y_test, (cb_saerens_p >= 0.5).astype(int), (lr_p_t >= 0.5).astype(int)),
        "CatBoost_vs_RF": mcnemar_exact_p(y_test, (cb_saerens_p >= 0.5).astype(int), (rf_p_t >= 0.5).astype(int)),
    }

    p_zherep, unc_ens, clear_obs, sanity = predict_subalpine_map(suite, pi_real=pi_real)
    npz_v1 = paths.art_dir / "layers_v1.npz"
    manifest_v1 = paths.art_dir / "manifest.json"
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
        paths=paths,
    )
    router_check = verify_router_compatibility(npz_v1, paths=paths)

    mixed_mask = bundle.mixed_mask
    density_bins = analyze_mixed_density_bins(bundle.hits_0_to_9, cb_saerens_p)

    exp1_report = {
        "status": "exp1_one_shot_test_complete",
        "freeze_signature": bundle.freeze_signature,
        "n_test_cells": int(len(y_test)),
        "n_pos": int(y_test.sum()),
        "n_mixed_1_to_8": int(mixed_mask.sum()),
        "olofsson_pi_real": round(pi_real, 6),
        "olofsson_pi_se": round(pi_se, 6),
        "feature_set": feature_set,
        "test_metrics": test_table_weighted,
        "test_metrics_unweighted": test_table_unweighted,
        "mcnemar_exact": mcnemar,
        "calibration_test": {
            "raw": compute_metrics(y_test, cb_raw_p, (cb_raw_p >= 0.5).astype(int), sample_weight=olofsson_w),
            "platt_only": compute_metrics(
                y_test, cb_platt_p, (cb_platt_p >= 0.5).astype(int), sample_weight=olofsson_w
            ),
            "platt_saerens": compute_metrics(
                y_test, cb_saerens_p, (cb_saerens_p >= 0.5).astype(int), sample_weight=olofsson_w
            ),
            "reliability_5bin_after": reliability_bins(
                y_test, cb_saerens_p, n_bins=5, blocks=b_ids, sample_weight=olofsson_w, seed=SEED
            ),
        },
        "mixed_cells_summary": {
            "n": int(mixed_mask.sum()),
            "mean_pred_prob": round(float(cb_saerens_p[mixed_mask].mean()), 4) if mixed_mask.any() else None,
            "brier_mixed": (
                round(float(brier_score_loss(y_test[mixed_mask], cb_saerens_p[mixed_mask])), 4)
                if mixed_mask.any()
                else None
            ),
        },
        "density_bins_0_to_9": density_bins,
        "full_map_sanity": sanity,
        "router_compatibility": router_check,
        "artifacts": {"layers_npz": str(npz_v1.relative_to(paths.root)), "mb": round(size_mb, 2)},
    }
    out_json = paths.exp1_dir / "exp1_test_report.json"
    write_json_atomic(out_json, exp1_report)
    save_geotiff(paths.exp1_dir / "p_zherep_v1.tif", p_zherep, suite.dem_profile)
    save_geotiff(paths.exp1_dir / "unc_ens_v1.tif", unc_ens, suite.dem_profile)
    print(f"[OK] One-shot Experiment #1 complete: {out_json}, {npz_v1}")
