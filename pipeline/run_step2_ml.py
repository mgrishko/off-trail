"""Production CLI entrypoint for Step 2 (Pipeline 2): ML models, calibration, artifacts, and test protection.

Modes:
  --mode self-test                          Unit tests for statistics/calibration (no test access).
  --mode preview --feature-set s2_only      Full Train run + v0.6 artifact build (NO test access!).
  --mode eval-test-once --confirm-one-shot  One-shot evaluation on the sealed test set -> layers_v1.npz.

Implementation lives in pipeline/core/ and pipeline/ml/; this module provides the thin CLI
and backward-compatible public re-exports.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parent.parent)
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from pipeline.core.geo import read_fids, save_geotiff
from pipeline.core.io import sha256_file
from pipeline.ml.calibration import OOFPlattCalibrator, apply_saerens_prior_shift
from pipeline.ml.cv import N_SPLITS, TrainSuiteResult, fit_train_suite, make_splits
from pipeline.ml.dataset import (
    INNER_BUFFER_M,
    MAX_PX_PER_POLY,
    SEED,
    SUBALPINE_MIN_M,
    BlindTestVault,
    DataLeakageError,
    compute_polygon_balanced_weights,
    extract_train_dataset,
    load_rasters,
)
from pipeline.ml.features import (
    ABLATION_SETS,
    FABDEM_COLS,
    FULL_ML_COLS,
    S2_AUTUMN_COLS,
    S2_ONLY_COLS,
    S2_STD_10M_COLS,
    S2_SUM_MEAN_COLS,
)
from pipeline.ml.inference import predict_subalpine_map
from pipeline.ml.metrics import (
    EPS,
    analyze_mixed_density_bins,
    block_bootstrap_metrics,
    build_olofsson_sample_weights,
    compute_metrics,
    mcnemar_exact_p,
    olofsson_prevalence,
    reliability_bins,
    wilson_ci,
)
from pipeline.ml.models import (
    CatBoostZherepModel,
    EsaProxyModel,
    LogRegModel,
    RandomForestModel,
    RuleBasedModel,
    fit_predict_catboost_fold,
    fit_rule_based,
    predict_rule_based,
)
from pipeline.ml.workflow import (
    run_eval_test_once,
    run_preview,
    run_self_test,
    verify_router_compatibility,
    write_layers_and_manifest,
)

__all__ = [
    "ABLATION_SETS",
    "BlindTestVault",
    "CatBoostZherepModel",
    "DataLeakageError",
    "EPS",
    "EsaProxyModel",
    "FABDEM_COLS",
    "FULL_ML_COLS",
    "INNER_BUFFER_M",
    "LogRegModel",
    "MAX_PX_PER_POLY",
    "N_SPLITS",
    "OOFPlattCalibrator",
    "RandomForestModel",
    "RuleBasedModel",
    "S2_AUTUMN_COLS",
    "S2_ONLY_COLS",
    "S2_STD_10M_COLS",
    "S2_SUM_MEAN_COLS",
    "SEED",
    "SUBALPINE_MIN_M",
    "TrainSuiteResult",
    "analyze_mixed_density_bins",
    "apply_saerens_prior_shift",
    "block_bootstrap_metrics",
    "build_olofsson_sample_weights",
    "compute_metrics",
    "compute_polygon_balanced_weights",
    "extract_train_dataset",
    "fit_predict_catboost_fold",
    "fit_rule_based",
    "fit_train_suite",
    "load_rasters",
    "main",
    "make_splits",
    "mcnemar_exact_p",
    "olofsson_prevalence",
    "predict_rule_based",
    "predict_subalpine_map",
    "read_fids",
    "reliability_bins",
    "run_eval_test_once",
    "run_preview",
    "run_self_test",
    "save_geotiff",
    "sha256_file",
    "verify_router_compatibility",
    "wilson_ci",
    "write_layers_and_manifest",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step 2 (Pipeline 2): ML models, calibration, and artifact assembly."
    )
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
