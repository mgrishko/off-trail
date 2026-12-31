"""Validate GEE south25 rasters (1666x1133), compute FABDEM derivatives, rasterize OSM, and build layers_v0_esa.npz.

Reads from data/raw/south25/ and writes strictly to data/processed/south25/ and data/artifacts/south25/.
NEVER modifies top-level data/processed/chornohora_* or data/qgis/* files.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine
from scipy.ndimage import label
import tifffile
import yaml

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parent.parent)
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from pipeline.build_layers_v0 import ESA_CLASSES, compute_impassable, snap_in_component
from pipeline.core.geo import CHORNOHORA_GRID, SOUTH25_GRID, SOUTH25_PEAKS_RC
from pipeline.core.paths import DEFAULT_PATHS, SOUTH25_PATHS
from pipeline.prepare_step2_qgis import compute_terrain_derivatives
from pipeline.rasterize_osm import (
    load_geometries,
    prepare_linear_geometries,
    prepare_polygon_geometries,
    rasterize_mask,
)

PROJECT_ROOT = SOUTH25_PATHS.root
RAW_SOUTH_DIR = PROJECT_ROOT / "data" / "raw" / "south25"
OSM_SOUTH_DIR = RAW_SOUTH_DIR / "osm"
PROC_SOUTH_DIR = SOUTH25_PATHS.proc_dir
ART_SOUTH_DIR = SOUTH25_PATHS.art_dir

EXPECTED_SHAPE = SOUTH25_GRID.shape  # (1666, 1133)
EXPECTED_CRS = SOUTH25_GRID.crs
EXPECTED_TRANSFORM = Affine(*SOUTH25_GRID.affine_tuple)
NORTH_ROWS = CHORNOHORA_GRID.height  # 833

RAW_FILES = {
    "s2": (RAW_SOUTH_DIR / "south25_s2_30m.tif", SOUTH25_PATHS.s2_tif, 20),
    "dem": (RAW_SOUTH_DIR / "south25_fabdem_30m.tif", SOUTH25_PATHS.dem_tif, 1),
    "esa": (RAW_SOUTH_DIR / "south25_esa_frac_30m.tif", SOUTH25_PATHS.esa_tif, 11),
}

BASE_CHORNOHORA_FILES = {
    "s2": DEFAULT_PATHS.s2_tif,
    "dem": DEFAULT_PATHS.dem_tif,
    "esa": DEFAULT_PATHS.esa_tif,
}


def validate_and_compress_rasters() -> dict[str, dict]:
    PROC_SOUTH_DIR.mkdir(parents=True, exist_ok=True)
    profiles = {}
    regression_summary: dict[str, dict] = {}

    for key, (src_path, dst_path, expected_bands) in RAW_FILES.items():
        if not src_path.exists():
            raise FileNotFoundError(f"Missing raw GEE raster: {src_path}")

        with rasterio.open(src_path) as src:
            assert (src.height, src.width) == EXPECTED_SHAPE, (
                f"{key}: expected shape {EXPECTED_SHAPE}, got {(src.height, src.width)}"
            )
            assert src.count == expected_bands, f"{key}: expected {expected_bands} bands, got {src.count}"
            assert src.crs is not None and src.crs.to_string() == EXPECTED_CRS, (
                f"{key}: expected CRS {EXPECTED_CRS}, got {src.crs}"
            )
            assert src.transform == EXPECTED_TRANSFORM, (
                f"{key}: expected transform {EXPECTED_TRANSFORM}, got {src.transform}"
            )

            data = src.read().astype(np.float32)
            nan_pct = float(np.isnan(data).mean() * 100.0)
            print(
                f"[{key.upper()}] {src_path.name}: shape={data.shape}, "
                f"X_MIN={src.transform.c:.0f}, Y_MAX={src.transform.f:.0f}, NaN={nan_pct:.4f}%"
            )
            assert nan_pct == 0.0, f"NaNs detected in {key} ({nan_pct:.4f}%)!"

            if key == "esa":
                fsum = data.sum(axis=0)
                print(f"  ESA fraction sum: min={float(fsum.min()):.6f}, max={float(fsum.max()):.6f}")
                assert float(fsum.min()) >= 0.99 and float(fsum.max()) <= 1.01, "ESA fraction sum out of [0.99, 1.01]"

            profile = src.profile.copy()
            profile.update(dtype="float32", compress="deflate", nodata=None)
            with rasterio.open(dst_path, "w", **profile) as dst:
                dst.write(data)
                for i, desc in enumerate(src.descriptions, start=1):
                    if desc:
                        dst.set_band_description(i, desc)

            profiles[key] = (src.crs.to_string(), src.width, src.height, src.transform)

            # Pixel-by-pixel regression check on northern rows[0:833] vs Chornohora baseline
            base_path = BASE_CHORNOHORA_FILES[key]
            if base_path.exists():
                with rasterio.open(base_path) as base_src:
                    base_data = base_src.read().astype(np.float32)
                    assert base_src.descriptions == src.descriptions, (
                        f"{key}: band descriptions mismatch vs Chornohora: {src.descriptions} != {base_src.descriptions}"
                    )
                north_slice = data[:, :NORTH_ROWS, :]
                abs_diff = np.abs(north_slice - base_data)
                per_band: dict[str, dict[str, float]] = {}
                for b_idx, desc in enumerate(src.descriptions):
                    b_name = desc or f"band_{b_idx + 1}"
                    bd = abs_diff[b_idx]
                    per_band[b_name] = {
                        "max_abs_diff": round(float(bd.max()), 6),
                        "p99_abs_diff": round(float(np.percentile(bd, 99)), 6),
                        "median_abs_diff": round(float(np.median(bd)), 6),
                    }
                overall_max = float(abs_diff.max())
                overall_p99 = float(np.percentile(abs_diff, 99))
                overall_med = float(np.median(abs_diff))
                regression_summary[key] = {
                    "max_abs_diff": round(overall_max, 6),
                    "p99_abs_diff": round(overall_p99, 6),
                    "median_abs_diff": round(overall_med, 6),
                    "per_band": per_band,
                }
                print(
                    f"  [NORTH REGRESSION rows[0:833]] {key}: "
                    f"median={overall_med:.6f}, p99={overall_p99:.6f}, max={overall_max:.6f}"
                )

    assert profiles["s2"] == profiles["dem"] == profiles["esa"], "Raster grid mismatch across S2/DEM/ESA!"
    reg_path = PROC_SOUTH_DIR / "north_regression_check.json"
    reg_path.write_text(json.dumps(regression_summary, indent=2), encoding="utf-8")
    print(f"[OK] Saved processed rasters and regression check -> {reg_path}")
    return regression_summary


def build_terrain_and_phenology_diagnostics() -> dict[str, np.ndarray]:
    with rasterio.open(SOUTH25_PATHS.dem_tif) as src:
        dem = src.read(1).astype(np.float32)

    derivs = compute_terrain_derivatives(dem, cellsize=float(SOUTH25_GRID.cell_size_m))
    np.savez_compressed(SOUTH25_PATHS.fabdem_npz, **derivs)
    print(f"[OK] Saved 1666x1133 FABDEM derivatives -> {SOUTH25_PATHS.fabdem_npz}")

    with rasterio.open(SOUTH25_PATHS.s2_tif) as s2, rasterio.open(SOUTH25_PATHS.esa_tif) as es:
        s2_desc = list(s2.descriptions)
        es_desc = list(es.descriptions)
        ndvi_sum = s2.read(s2_desc.index("NDVI_sum_mean") + 1)
        ndvi_aut = s2.read(s2_desc.index("NDVI_aut_mean") + 1)
        esa_tree = es.read(es_desc.index("esa_frac_10") + 1)
        esa_grass = es.read(es_desc.index("esa_frac_30") + 1)

    print("\n=== AUTUMN PHENOLOGY DIAGNOSTICS (NDVI_aut - NDVI_sum, h >= 1500 m) ===")
    for region_name, r_slice in (("Chornohora (rows[:833])", slice(0, NORTH_ROWS)), ("Marmarosy+Chyvchyny (rows[833:])", slice(NORTH_ROWS, None))):
        d_r = dem[r_slice]
        ns_r = ndvi_sum[r_slice]
        na_r = ndvi_aut[r_slice]
        et_r = esa_tree[r_slice]
        eg_r = esa_grass[r_slice]
        hi_grass = (d_r >= 1500.0) & (eg_r >= 0.8)
        hi_tree = (d_r >= 1500.0) & (et_r >= 0.8)
        print(f"  {region_name}:")
        print(
            f"    Grass >= 0.8 (n={int(hi_grass.sum()):5d}): sum_p50={np.median(ns_r[hi_grass]):.3f}, "
            f"aut_p50={np.median(na_r[hi_grass]):.3f}, delta={np.median((na_r - ns_r)[hi_grass]):+.3f}"
        )
        print(
            f"    Tree  >= 0.8 (n={int(hi_tree.sum()):5d}): sum_p50={np.median(ns_r[hi_tree]):.3f}, "
            f"aut_p50={np.median(na_r[hi_tree]):.3f}, delta={np.median((na_r - ns_r)[hi_tree]):+.3f}"
        )
    return derivs


def rasterize_south25_osm() -> dict[str, np.ndarray]:
    with rasterio.open(SOUTH25_PATHS.dem_tif) as src:
        out_shape = (src.height, src.width)
        transform = src.transform
        crs = src.crs
        dem = src.read(1)

    assert out_shape == EXPECTED_SHAPE
    masks: dict[str, np.ndarray] = {}

    for key, fname, all_touched in (
        ("trail", "trails.gpkg", False),
        ("road", "roads.gpkg", False),
        ("cliff", "cliffs.gpkg", True),
    ):
        gdf = load_geometries(OSM_SOUTH_DIR / fname, crs)
        masks[key] = rasterize_mask(prepare_linear_geometries(gdf), out_shape, transform, all_touched=all_touched)

    lakes_gdf = load_geometries(OSM_SOUTH_DIR / "lakes.gpkg", crs, only_natural_water=True)
    lakes_polys = lakes_gdf[lakes_gdf.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    if "water" in lakes_polys.columns:
        is_river_poly = lakes_polys["water"].astype(str) == "river"
    else:
        is_river_poly = np.zeros(len(lakes_polys), dtype=bool)

    still_lake_mask = rasterize_mask(
        prepare_polygon_geometries(lakes_polys[~is_river_poly]), out_shape, transform, all_touched=False
    )
    river_poly_mask = rasterize_mask(
        prepare_polygon_geometries(lakes_polys[is_river_poly]), out_shape, transform, all_touched=False
    )

    water_gdf = load_geometries(OSM_SOUTH_DIR / "water.gpkg", crs)
    water_line_mask = rasterize_mask(prepare_linear_geometries(water_gdf), out_shape, transform, all_touched=False)
    if "waterway" in water_gdf.columns:
        major_water_gdf = water_gdf[water_gdf["waterway"].astype(str) == "river"]
    else:
        major_water_gdf = water_gdf.iloc[0:0]
    major_river_line_mask = rasterize_mask(
        prepare_linear_geometries(major_water_gdf), out_shape, transform, all_touched=False
    )

    masks["water"] = water_line_mask | river_poly_mask
    masks["major_river"] = river_poly_mask | major_river_line_mask
    masks["lake"] = still_lake_mask

    prot_gdf = load_geometries(OSM_SOUTH_DIR / "protected.gpkg", crs)
    masks["protected"] = rasterize_mask(prepare_polygon_geometries(prot_gdf), out_shape, transform, all_touched=False)

    np.savez_compressed(SOUTH25_PATHS.osm_npz, **masks)
    subalpine = dem >= SOUTH25_GRID.subalpine_min_m
    total_px = out_shape[0] * out_shape[1]

    print(f"\n[OK] OSM masks saved to {SOUTH25_PATHS.osm_npz}")
    print(f"{'mask':<12} {'total_px':>9} {'north_px':>9} {'south_px':>9} {'grid_%':>8} {'subalp_px':>10}")
    print("-" * 64)
    for key, mask in masks.items():
        assert mask.shape == EXPECTED_SHAPE and mask.dtype == np.bool_
        n_north = int(mask[:NORTH_ROWS].sum())
        n_south = int(mask[NORTH_ROWS:].sum())
        n_tot = n_north + n_south
        assert n_north > 0, f"{key}: empty in northern half!"
        assert n_south > 0, f"{key}: empty in southern half!"
        sub_px = int((mask & subalpine).sum())
        print(f"{key:<12} {n_tot:9d} {n_north:9d} {n_south:9d} {100.0 * n_tot / total_px:7.3f}% {sub_px:10d}")

    return masks


def build_layers_v0_esa(derivs: dict[str, np.ndarray], osm: dict[str, np.ndarray]) -> None:
    with open(SOUTH25_PATHS.cost_config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    dem = tifffile.imread(SOUTH25_PATHS.dem_tif).astype(np.float32)
    assert dem.shape == EXPECTED_SHAPE and not np.isnan(dem).any()

    esa_hwc = tifffile.imread(SOUTH25_PATHS.esa_tif).astype(np.float32)
    if esa_hwc.shape[:2] == EXPECTED_SHAPE and esa_hwc.shape[2] == len(ESA_CLASSES):
        esa_frac = np.transpose(esa_hwc, (2, 0, 1)).copy()
    elif esa_hwc.shape == (len(ESA_CLASSES), *EXPECTED_SHAPE):
        esa_frac = esa_hwc.copy()
    else:
        raise ValueError(f"Unexpected ESA shape: {esa_hwc.shape}")
    assert not np.isnan(esa_frac).any()

    slope_max = derivs["slope_max_deg"].astype(np.float32)
    trail = osm["trail"].astype(np.bool_)
    road = osm["road"].astype(np.bool_)
    cliff = osm["cliff"].astype(np.bool_)
    water = osm["water"].astype(np.bool_)
    major_river = osm["major_river"].astype(np.bool_)
    lake = osm["lake"].astype(np.bool_)
    protected = osm["protected"].astype(np.bool_)

    min_elev = float(cfg["subalpine"]["min_elevation_m"])
    subalpine = (dem >= min_elev).astype(np.bool_)

    p_zherep = np.zeros(EXPECTED_SHAPE, dtype=np.float32)
    unc_ens = np.zeros(EXPECTED_SHAPE, dtype=np.float32)
    clear_obs = np.zeros(EXPECTED_SHAPE, dtype=np.float32)

    impassable = compute_impassable(slope_max, cliff, lake, trail, road, cfg, esa_frac[7])
    passable = ~impassable

    struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8)
    comp4, n_comp4 = label(passable, structure=struct4)
    comp4 = comp4.astype(np.int32)

    counts4 = np.bincount(comp4.ravel())
    counts4[0] = 0
    largest_id4 = int(np.argmax(counts4))
    largest_share4 = float(counts4[largest_id4] / max(int(passable.sum()), 1))

    print("\n=== SOUTH25 BASE LAYERS v0 (ESA-only) DIAGNOSTICS ===")
    print(f"Grid: {EXPECTED_SHAPE}, total={passable.size:,}, passable={int(passable.sum()):,} ({100.0 * passable.mean():.2f}%)")
    print(f"4-connected components: {n_comp4} | largest #{largest_id4}: {int(counts4[largest_id4]):,} ({100.0 * largest_share4:.4f}%)")
    print("Check of 16 Chornohora + Marmarosy/Chyvchyny peaks in largest 4-connected component:")
    isolated_peaks: list[str] = []
    for pname, r, c in SOUTH25_PEAKS_RC:
        direct_cid = int(comp4[r, c])
        snapped = snap_in_component(r, c, comp4, largest_id4, max_radius=15)
        if direct_cid == largest_id4:
            status = f"OK (H={dem[r, c]:.1f}m, cliff={bool(cliff[r, c])}, slope_max={slope_max[r, c]:.1f} deg)"
        elif snapped is not None:
            sr, sc, dist_m = snapped
            status = f"SNAP -> ({sr}, {sc}) offset {dist_m:.1f}m (orig cid={direct_cid}, cliff={bool(cliff[r, c])}, slope_max={slope_max[r, c]:.1f} deg)"
        else:
            status = f"ISOLATED! cid={direct_cid}"
            isolated_peaks.append(pname)
        print(f"  - {pname:34s} ({r:4d}, {c:4d}): {status}")

    assert not isolated_peaks, f"Isolated peaks detected: {isolated_peaks}"

    ART_SOUTH_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SOUTH25_PATHS.base_v0_npz
    np.savez_compressed(
        out_path,
        dem=dem,
        slope_max=slope_max,
        p_zherep=p_zherep,
        unc_ens=unc_ens,
        clear_obs=clear_obs,
        esa_frac=esa_frac,
        esa_classes=ESA_CLASSES,
        trail=trail,
        road=road,
        water=water,
        major_river=major_river,
        lake=lake,
        cliff=cliff,
        protected=protected,
        subalpine=subalpine,
        component_id=comp4,
        affine=np.array(SOUTH25_GRID.affine_tuple, dtype=np.float64),
        crs=np.array(SOUTH25_GRID.crs),
    )
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[OK] Saved {out_path} ({size_mb:.2f} MB)")


def main() -> None:
    validate_and_compress_rasters()
    derivs = build_terrain_and_phenology_diagnostics()
    osm = rasterize_south25_osm()
    build_layers_v0_esa(derivs, osm)


if __name__ == "__main__":
    main()
