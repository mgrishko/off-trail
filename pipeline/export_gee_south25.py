"""Google Earth Engine export for the extended Chornohora+ (+24.99 km south) grid.

Grid: EPSG:32635, 30x30 m, 1133x1666 cells (33.99 x 49.98 km = 1698.8 km2).
Coverage: E [300000..333990], N [5296020..5346000] (single MGRS tile 35ULP, 0% NaN).
Northern rows [0:833] align pixel-for-pixel (0.000 m shift) with Chornohora 1133x833.

Usage:
  /opt/anaconda3/envs/tf/bin/python pipeline/export_gee_south25.py --launch
  /opt/anaconda3/envs/tf/bin/python pipeline/export_gee_south25.py --launch-south-only
  /opt/anaconda3/envs/tf/bin/python pipeline/export_gee_south25.py --status
  .venv/bin/python pipeline/export_gee_south25.py --stitch-s2
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "data" / "raw" / "south25"
TASKS_JSON = OUT_DIR / "gee_tasks.json"

PROJECT_ID = "prime-elf-343308"
DRIVE_FOLDER = "offtrail_south25_v3"

CRS = "EPSG:32635"
X_MIN = 300000
Y_MAX = 5346000
WIDTH = 1133
HEIGHT = 1666
DIMENSIONS = f"{WIDTH}x{HEIGHT}"

NORTH_HEIGHT = 833
SOUTH_HEIGHT = 833
SOUTH_Y_MAX = Y_MAX - NORTH_HEIGHT * 30  # 5321010
SOUTH_DIMENSIONS = f"{WIDTH}x{SOUTH_HEIGHT}"

TRANSFORM_30M = [30, 0, X_MIN, 0, -30, Y_MAX]
TRANSFORM_10M = [10, 0, X_MIN, 0, -10, Y_MAX]
TRANSFORM_20M = [20, 0, X_MIN, 0, -20, Y_MAX]

SOUTH_TRANSFORM_30M = [30, 0, X_MIN, 0, -30, SOUTH_Y_MAX]
SOUTH_TRANSFORM_10M = [10, 0, X_MIN, 0, -10, SOUTH_Y_MAX]
SOUTH_TRANSFORM_20M = [20, 0, X_MIN, 0, -20, SOUTH_Y_MAX]

YEARS = [2024, 2025, 2026]
ESA_CLASSES = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]


def _build_s2_components(ee, y_max: int, height: int, t10: list[int], t20: list[int]):
    roi = ee.Geometry.Rectangle(
        [X_MIN - 1000, y_max - height * 30 - 1000, X_MIN + WIDTH * 30 + 1000, y_max + 1000],
        proj=CRS,
        evenOdd=False,
    )

    def get_s2_masked_collection(start_md: str, end_md: str, years: list[int], filter_snow: bool = False):
        s2 = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(roi)
            .filter(ee.Filter.stringStartsWith("MGRS_TILE", "35"))
        )
        cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED").filterBounds(roi)

        cols = []
        for y in years:
            f = ee.Filter.date(f"{y}-{start_md}", f"{y}-{end_md}")
            cols.append(s2.filter(f).linkCollection(cs, ["cs_cdf"]))

        merged = cols[0]
        for c in cols[1:]:
            merged = merged.merge(c)

        def _mask(img):
            clear = img.select("cs_cdf").gte(0.60)
            if filter_snow:
                ndsi = img.normalizedDifference(["B3", "B11"])
                clear = clear.And(ndsi.lt(0.20))
            return img.updateMask(clear).divide(10000.0)

        return merged.map(_mask)

    s2_sum_col = get_s2_masked_collection("07-01", "09-15", YEARS, filter_snow=False)
    s2_sum_med = s2_sum_col.median()

    s2_10m = (
        s2_sum_med.select(["B2", "B3", "B4", "B8"])
        .addBands(s2_sum_med.normalizedDifference(["B8", "B4"]).rename("NDVI"))
        .setDefaultProjection(crs=CRS, crsTransform=t10)
    )
    s2_10m_mean = s2_10m.reduceResolution(reducer=ee.Reducer.mean(), maxPixels=64).rename(
        ["B2_mean", "B3_mean", "B4_mean", "B8_mean", "NDVI_sum_mean"]
    )
    s2_10m_std = s2_10m.reduceResolution(reducer=ee.Reducer.stdDev(), maxPixels=64).rename(
        ["B2_std", "B3_std", "B4_std", "B8_std", "NDVI_sum_std"]
    )

    s2_20m = (
        s2_sum_med.select(["B5", "B6", "B7", "B8A", "B11", "B12"])
        .addBands(s2_sum_med.normalizedDifference(["B8", "B11"]).rename("NDMI"))
        .setDefaultProjection(crs=CRS, crsTransform=t20)
    )
    s2_20m_mean = s2_20m.reduceResolution(reducer=ee.Reducer.mean(), maxPixels=64).rename(
        ["B5_mean", "B6_mean", "B7_mean", "B8A_mean", "B11_mean", "B12_mean", "NDMI_sum_mean"]
    )

    clear_obs = (
        s2_sum_col.select("B4")
        .count()
        .setDefaultProjection(crs=CRS, crsTransform=t10)
        .reduceResolution(reducer=ee.Reducer.min(), maxPixels=64)
        .rename("clear_obs")
        .toFloat()
    )

    s2_aut_med = get_s2_masked_collection("09-20", "10-20", YEARS, filter_snow=True).median()
    aut_ndvi = (
        s2_aut_med.normalizedDifference(["B8", "B4"])
        .setDefaultProjection(crs=CRS, crsTransform=t10)
        .reduceResolution(reducer=ee.Reducer.mean(), maxPixels=64)
        .rename("NDVI_aut_mean")
    )
    aut_ndmi = (
        s2_aut_med.normalizedDifference(["B8", "B11"])
        .setDefaultProjection(crs=CRS, crsTransform=t20)
        .reduceResolution(reducer=ee.Reducer.mean(), maxPixels=64)
        .rename("NDMI_aut_mean")
    )

    return roi, s2_10m_mean, s2_20m_mean, s2_10m_std, aut_ndvi, aut_ndmi, clear_obs


def build_exports():
    import ee

    roi, s2_10m_mean, s2_20m_mean, s2_10m_std, aut_ndvi, aut_ndmi, clear_obs = _build_s2_components(
        ee, Y_MAX, HEIGHT, TRANSFORM_10M, TRANSFORM_20M
    )
    s2_stack = ee.Image.cat(
        [s2_10m_mean, s2_20m_mean, s2_10m_std, aut_ndvi, aut_ndmi, clear_obs]
    ).toFloat()

    fabdem_col = ee.ImageCollection("projects/sat-io/open-datasets/FABDEM").filterBounds(roi)
    fabdem_proj = fabdem_col.first().projection()
    fabdem = (
        fabdem_col.mosaic()
        .setDefaultProjection(fabdem_proj)
        .resample("bilinear")
        .rename("dem")
        .toFloat()
    )

    esa = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    esa_fracs = ee.Image.cat(
        [
            esa.eq(code)
            .toFloat()
            .reduceResolution(reducer=ee.Reducer.mean(), bestEffort=True, maxPixels=64)
            .rename(f"esa_frac_{code}")
            for code in ESA_CLASSES
        ]
    ).toFloat()

    return [
        ("south25_s2_30m", s2_stack),
        ("south25_fabdem_30m", fabdem),
        ("south25_esa_frac_30m", esa_fracs),
    ]


def launch_exports() -> None:
    import ee

    ee.Initialize(project=PROJECT_ID)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    exports = build_exports()

    records: list[dict[str, str]] = []
    for name, img in exports:
        local_tif = OUT_DIR / f"{name}.tif"
        if local_tif.exists():
            print(f"[SKIP] {local_tif.name} already exists locally ({local_tif.stat().st_size / (1024 * 1024):.2f} MB)")
            continue
        task = ee.batch.Export.image.toDrive(
            image=img,
            description=name,
            folder=DRIVE_FOLDER,
            fileNamePrefix=name,
            crs=CRS,
            crsTransform=TRANSFORM_30M,
            dimensions=DIMENSIONS,
            fileFormat="GeoTIFF",
            maxPixels=1e9,
        )
        task.start()
        print(f"Started export task: {name} (id={task.id})")
        records.append({"name": name, "task_id": str(task.id), "folder": DRIVE_FOLDER})

    payload = {
        "launched_at_utc": datetime.now(timezone.utc).isoformat(),
        "project": PROJECT_ID,
        "crs": CRS,
        "crsTransform": TRANSFORM_30M,
        "dimensions": DIMENSIONS,
        "tasks": records,
    }
    TASKS_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved task metadata to {TASKS_JSON}")


def launch_south_only_s2() -> None:
    """Export ONLY the southern half (1133x833, Y_MAX=5321010) split into 2 fast parallel GEE tasks."""
    import ee

    ee.Initialize(project=PROJECT_ID)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _, s2_10m_mean, s2_20m_mean, s2_10m_std, aut_ndvi, aut_ndmi, clear_obs = _build_s2_components(
        ee, SOUTH_Y_MAX, SOUTH_HEIGHT, SOUTH_TRANSFORM_10M, SOUTH_TRANSFORM_20M
    )

    part1 = ee.Image.cat([s2_10m_mean, s2_10m_std, aut_ndvi, aut_ndmi, clear_obs]).toFloat()
    part2 = s2_20m_mean.toFloat()

    records: list[dict[str, str]] = []
    for name, img in (
        ("south25_s2_part1_10m_aut", part1),
        ("south25_s2_part2_20m", part2),
    ):
        task = ee.batch.Export.image.toDrive(
            image=img,
            description=name,
            folder=DRIVE_FOLDER,
            fileNamePrefix=name,
            crs=CRS,
            crsTransform=SOUTH_TRANSFORM_30M,
            dimensions=SOUTH_DIMENSIONS,
            fileFormat="GeoTIFF",
            maxPixels=1e9,
        )
        task.start()
        print(f"Started fast south-only export task: {name} (id={task.id})")
        records.append({"name": name, "task_id": str(task.id), "folder": DRIVE_FOLDER})

    payload = {
        "launched_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "south_only_s2_split",
        "project": PROJECT_ID,
        "crs": CRS,
        "crsTransform": SOUTH_TRANSFORM_30M,
        "dimensions": SOUTH_DIMENSIONS,
        "tasks": records,
    }
    TASKS_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved task metadata to {TASKS_JSON}")


def stitch_south_only_s2() -> None:
    """Stitch Chornohora northern S2 (rows[0:833]) + 2 southern S2 parts (rows[833:1666]) into south25_s2_30m.tif."""
    import numpy as np
    import rasterio
    from rasterio.transform import Affine

    north_tif = PROJECT_ROOT / "data" / "processed" / "chornohora_s2_30m.tif"
    p1_tif = OUT_DIR / "south25_s2_part1_10m_aut.tif"
    p2_tif = OUT_DIR / "south25_s2_part2_20m.tif"
    out_tif = OUT_DIR / "south25_s2_30m.tif"

    for p in (north_tif, p1_tif, p2_tif):
        if not p.exists():
            raise FileNotFoundError(f"Missing S2 input for stitching: {p}")

    expected_south_tf = Affine(*SOUTH_TRANSFORM_30M)
    with rasterio.open(north_tif) as src_n:
        north_data = src_n.read().astype(np.float32)
        band_names = list(src_n.descriptions)
        assert north_data.shape == (20, NORTH_HEIGHT, WIDTH), f"Unexpected north shape: {north_data.shape}"
        assert src_n.crs.to_string() == CRS

    south_bands: dict[str, np.ndarray] = {}
    for p in (p1_tif, p2_tif):
        with rasterio.open(p) as src:
            assert (src.height, src.width) == (SOUTH_HEIGHT, WIDTH), f"{p.name}: bad shape {(src.height, src.width)}"
            assert src.crs.to_string() == CRS, f"{p.name}: bad CRS {src.crs}"
            assert src.transform == expected_south_tf, f"{p.name}: bad transform {src.transform}"
            for idx, desc in enumerate(src.descriptions, start=1):
                if not desc:
                    raise ValueError(f"{p.name}: missing band description at band {idx}")
                arr = src.read(idx).astype(np.float32)
                assert not np.isnan(arr).any(), f"NaN detected in {p.name} band {desc}"
                south_bands[desc] = arr

    missing = [b for b in band_names if b not in south_bands]
    if missing:
        raise ValueError(f"Missing southern S2 bands: {missing}")

    south_data = np.stack([south_bands[b] for b in band_names], axis=0).astype(np.float32)
    full_data = np.concatenate([north_data, south_data], axis=1)
    assert full_data.shape == (20, HEIGHT, WIDTH)
    assert not np.isnan(full_data).any(), "NaNs detected in stitched south25_s2_30m.tif"

    profile = {
        "driver": "GTiff",
        "height": HEIGHT,
        "width": WIDTH,
        "count": len(band_names),
        "dtype": "float32",
        "crs": CRS,
        "transform": Affine(*TRANSFORM_30M),
        "compress": "deflate",
        "nodata": None,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_tif, "w", **profile) as dst:
        dst.write(full_data)
        for idx, desc in enumerate(band_names, start=1):
            dst.set_band_description(idx, desc)

    size_mb = out_tif.stat().st_size / (1024 * 1024)
    print(f"[OK] Stitched {out_tif} ({full_data.shape}, 0% NaN, {size_mb:.2f} MB)")


def check_status() -> None:
    import ee

    if not TASKS_JSON.exists():
        raise FileNotFoundError(f"Task metadata not found: {TASKS_JSON}. Run --launch first.")
    ee.Initialize(project=PROJECT_ID)
    data = json.loads(TASKS_JSON.read_text(encoding="utf-8"))

    all_done = True
    for rec in data["tasks"]:
        tid = rec["task_id"]
        name = rec["name"]
        statuses = ee.data.getTaskStatus([tid])
        st = statuses[0] if statuses else {}
        state = st.get("state", "UNKNOWN")
        err = st.get("error_message", "")
        extra = f" | error={err}" if err else ""
        print(f"  {name:24s} id={tid} state={state}{extra}")
        if state != "COMPLETED":
            all_done = False

    print(f"ALL_COMPLETED={all_done}")


def main() -> None:
    parser = argparse.ArgumentParser(description="GEE export for Chornohora+ (+24.99 km south, 1133x1666).")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--launch", action="store_true", help="Start all 3 full-grid Drive export tasks")
    group.add_argument(
        "--launch-south-only",
        action="store_true",
        help="Start 2 fast parallel GEE tasks for ONLY the southern half (1133x833) S2",
    )
    group.add_argument("--status", action="store_true", help="Query status of launched tasks")
    group.add_argument(
        "--stitch-s2",
        action="store_true",
        help="Stitch Chornohora northern S2 + 2 southern S2 GeoTIFFs into south25_s2_30m.tif",
    )
    args = parser.parse_args()

    if args.launch:
        launch_exports()
    elif args.launch_south_only:
        launch_south_only_s2()
    elif args.status:
        check_status()
    elif args.stitch_s2:
        stitch_south_only_s2()


if __name__ == "__main__":
    main()
