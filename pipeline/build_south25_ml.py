"""Zero-shot ML transfer from Chornohora (833x1133) to Chornohora+ south25 (1666x1133).

Trains strictly on DEFAULT_PATHS (Chornohora 833x1133 + shared data/qgis/train_polygons_pilot.gpkg
and spatial_blocks_2km.gpkg with polygon-balanced weights, NEVER reading test_cells_blind_150.gpkg),
then performs zero-shot inference across the full 1666x1133 subalpine domain and builds
data/artifacts/south25/layers_v0_6_s2only.npz + manifest_v0_6_s2only.json.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parent.parent)
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from pipeline.core.geo import CHORNOHORA_GRID, save_geotiff
from pipeline.core.io import write_json_atomic
from pipeline.core.paths import DEFAULT_PATHS, SOUTH25_PATHS
from pipeline.ml.cv import fit_train_suite
from pipeline.ml.dataset import SUBALPINE_MIN_M, load_rasters
from pipeline.ml.inference import predict_subalpine_map
from pipeline.ml.workflow import verify_router_compatibility, write_layers_and_manifest

NORTH_ROWS = CHORNOHORA_GRID.height  # 833


def summarize_half(
    name: str,
    p_zherep: np.ndarray,
    unc_ens: np.ndarray,
    dem: np.ndarray,
    r_slice: slice,
) -> dict[str, Any]:
    sub = dem[r_slice] >= SUBALPINE_MIN_M
    p_s = p_zherep[r_slice][sub]
    u_s = unc_ens[r_slice][sub]
    return {
        "region": name,
        "subalpine_px": int(sub.sum()),
        "mean_p": round(float(p_s.mean()), 4),
        "share_p_ge_05": round(float((p_s >= 0.5).mean()), 4),
        "share_p_ge_08": round(float((p_s >= 0.8).mean()), 4),
        "mean_unc": round(float(u_s.mean()), 4),
        "unc_p95": round(float(np.percentile(u_s, 95)), 4),
        "share_unc_ge_015": round(float((u_s >= 0.15).mean()), 4),
    }


def run_zero_shot_south25(feature_set: str) -> None:
    t0 = time.perf_counter()
    SOUTH25_PATHS.preview_dir.mkdir(parents=True, exist_ok=True)
    SOUTH25_PATHS.art_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fit strictly on Chornohora ID training data (100% identical to main branch, 0 test access)
    print("=== STEP 1: FIT MODEL STRICTLY ON CHORNOHORA (833x1133, SHARED TRAIN LABELS) ===")
    suite_ch = fit_train_suite(feature_set, paths=DEFAULT_PATHS)

    # 2. Load south25 (1666x1133) rasters and run zero-shot inference across the full extended domain
    print("\n=== STEP 2: ZERO-SHOT INFERENCE ON CHORNOHORA+ SOUTH25 (1666x1133) ===")
    s25_features, s25_dem_profile = load_rasters(SOUTH25_PATHS)
    suite_s25 = replace(suite_ch, features=s25_features, dem_profile=s25_dem_profile)
    p_zherep, unc_ens, clear_obs, sanity = predict_subalpine_map(suite_s25, pi_real=suite_ch.pi_train)

    # 3. Comparative diagnostics: North (Chornohora ID) vs South (Marmarosy + Chyvchyny OOD)
    north_diag = summarize_half("Chornohora ID (rows[:833])", p_zherep, unc_ens, s25_features["dem"], slice(0, NORTH_ROWS))
    south_diag = summarize_half("Marmarosy+Chyvchyny OOD (rows[833:])", p_zherep, unc_ens, s25_features["dem"], slice(NORTH_ROWS, None))
    print("\n=== NORTH (ID) vs SOUTH (ZERO-SHOT OOD) DIAGNOSTICS ===")
    print(pd.DataFrame([north_diag, south_diag]).to_string(index=False))

    north_p_diff: dict[str, float] | None = None
    tag = "s2only" if feature_set == "s2_only" else "full"
    base_ml_npz = DEFAULT_PATHS.art_dir / f"layers_v0_6_{tag}.npz"
    if not base_ml_npz.exists():
        sibling_base = SOUTH25_PATHS.root.parent / "off-trail-project" / "data" / "artifacts" / f"layers_v0_6_{tag}.npz"
        if sibling_base.exists():
            base_ml_npz = sibling_base
    if base_ml_npz.exists():
        with np.load(base_ml_npz, allow_pickle=False) as base_d:
            base_p = base_d["p_zherep"].astype(np.float32)
        diff = np.abs(p_zherep[:NORTH_ROWS] - base_p)
        north_p_diff = {
            "median_abs_diff": round(float(np.median(diff)), 6),
            "p99_abs_diff": round(float(np.percentile(diff, 99)), 6),
            "max_abs_diff": round(float(diff.max()), 6),
        }
        print(
            f"[NORTH CONSISTENCY vs {base_ml_npz.name}] "
            f"median={north_p_diff['median_abs_diff']:.6f}, "
            f"p99={north_p_diff['p99_abs_diff']:.6f}, "
            f"max={north_p_diff['max_abs_diff']:.6f}"
        )

    # 4. Write south25 artifact, manifest, preview GeoTIFFs, and router compatibility report
    npz_path = SOUTH25_PATHS.art_dir / f"layers_v0_6_{tag}.npz"
    manifest_path = SOUTH25_PATHS.art_dir / f"manifest_v0_6_{tag}.json"
    prob_tif = SOUTH25_PATHS.preview_dir / "p_zherep_v0_6.tif"
    unc_tif = SOUTH25_PATHS.preview_dir / "unc_ens_v0_6.tif"
    report_json = SOUTH25_PATHS.preview_dir / "south25_preview_report.json"

    size_mb = write_layers_and_manifest(
        npz_path=npz_path,
        manifest_path=manifest_path,
        version=f"south25-v0.6-{tag}-zeroshot-preview",
        suite=suite_s25,
        p_zherep=p_zherep,
        unc_ens=unc_ens,
        clear_obs=clear_obs,
        test_evaluated=False,
        test_n=None,
        pi_real=suite_ch.pi_train,
        paths=SOUTH25_PATHS,
    )
    save_geotiff(prob_tif, p_zherep, s25_dem_profile)
    save_geotiff(unc_tif, unc_ens, s25_dem_profile)

    router_check = verify_router_compatibility(npz_path, paths=SOUTH25_PATHS)

    report = {
        "status": f"south25_zeroshot_preview_{tag}_no_test",
        "warning": (
            "Gold Standard Test (test_cells_blind_150.gpkg) NOT read. "
            "Do NOT open p_zherep_v0_6.tif or *_3857.png over Chornohora while labeling remaining blind test cells."
        ),
        "transfer_mode": "zero_shot_from_chornohora_train_blocks",
        "train_summary": {
            "n_polygons_used": int(suite_ch.df["fid"].nunique()),
            "n_blocks": int(suite_ch.df["block_id"].nunique()),
            "n_pixels": int(len(suite_ch.df)),
            "pi_train": round(suite_ch.pi_train, 6),
            "feature_set": feature_set,
        },
        "north_vs_south": [north_diag, south_diag],
        "north_p_zherep_diff_vs_chornohora": north_p_diff,
        "full_map_sanity": sanity,
        "router_compatibility": router_check,
        "artifacts": {
            "layers_npz": str(npz_path.relative_to(SOUTH25_PATHS.root)),
            "layers_npz_mb": round(size_mb, 2),
            "manifest_json": str(manifest_path.relative_to(SOUTH25_PATHS.root)),
            "p_zherep_tif": str(prob_tif.relative_to(SOUTH25_PATHS.root)),
            "unc_ens_tif": str(unc_tif.relative_to(SOUTH25_PATHS.root)),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    write_json_atomic(report_json, report)
    print(f"\n[OK] {npz_path} ({size_mb:.2f} MB)")
    print(f"[OK] {manifest_path}")
    print(f"[OK] {report_json}")
    print(f"[OK] Elapsed: {report['elapsed_sec']} s | TEST NOT READ!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot ML transfer onto Chornohora+ south25 (1666x1133).")
    parser.add_argument("--feature-set", choices=["s2_only", "full"], default="s2_only")
    args = parser.parse_args()
    run_zero_shot_south25(args.feature_set)


if __name__ == "__main__":
    main()
