"""Clip & merge Ukraine + Romania OSM extracts and export EPSG:32635 GeoPackages for Chornohora+ (south25).

Grid bounds: E [300000..333990], N [5296020..5346000] (EPSG:32635, 1133x1666).
BBOX with ~2 km margin: 24.27,47.76,24.83,48.27.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import geopandas as gpd
from shapely.geometry import box

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
SOUTH_RAW_DIR = RAW_DIR / "south25"
OUT_DIR = SOUTH_RAW_DIR / "osm"

UA_PBF = RAW_DIR / "ukraine-261203-internal.osm.pbf"
RO_PBF = RAW_DIR / "romania-latest.osm.pbf"
UA_CLIP_PBF = SOUTH_RAW_DIR / "ua_south25.osm.pbf"
RO_CLIP_PBF = SOUTH_RAW_DIR / "ro_south25.osm.pbf"
MERGED_PBF = SOUTH_RAW_DIR / "south25_merged.osm.pbf"

BBOX_STR = "24.27,47.76,24.83,48.27"
CLIP_BOX = box(299000, 5295020, 334990, 5347000)
CHORNOHORA_Y_MIN = 5321010.0

LAYERS: dict[str, list[str]] = {
    "trails": ["w/highway=path,track,footway"],
    "roads": ["w/highway=unclassified,service,residential,tertiary"],
    "water": ["w/waterway=river,stream"],
    "lakes": ["wr/natural=water"],
    "cliffs": ["wr/natural=cliff"],
    "protected": [
        "wr/boundary=protected_area,national_park",
        "wr/leisure=nature_reserve",
    ],
    "border": ["w/boundary=administrative"],
}

KEEP_COLS = [
    "name",
    "highway",
    "waterway",
    "water",
    "natural",
    "boundary",
    "admin_level",
    "leisure",
    "geometry",
]


def resolve_osmium() -> str:
    """Locate the osmium CLI binary."""
    for candidate in (
        shutil.which("osmium"),
        str(Path(sys.executable).parent / "osmium"),
        "/opt/anaconda3/envs/tf/bin/osmium",
        "/opt/homebrew/bin/osmium",
    ):
        if candidate and Path(candidate).is_file():
            return candidate
    raise FileNotFoundError("osmium binary not found in PATH, Python env, conda, or Homebrew.")


def clip_and_merge(osmium_bin: str) -> None:
    SOUTH_RAW_DIR.mkdir(parents=True, exist_ok=True)
    for src_pbf in (UA_PBF, RO_PBF):
        if not src_pbf.exists():
            raise FileNotFoundError(f"Missing OSM PBF input: {src_pbf}")

    print(f"[1/3] Clipping Ukraine PBF to {BBOX_STR} ...")
    subprocess.run(
        [osmium_bin, "extract", "-b", BBOX_STR, str(UA_PBF), "-o", str(UA_CLIP_PBF), "-O"],
        check=True,
    )
    print(f"[2/3] Clipping Romania PBF to {BBOX_STR} ...")
    subprocess.run(
        [osmium_bin, "extract", "-b", BBOX_STR, str(RO_PBF), "-o", str(RO_CLIP_PBF), "-O"],
        check=True,
    )
    print(f"[3/3] Merging clips into {MERGED_PBF} ...")
    subprocess.run(
        [osmium_bin, "merge", str(UA_CLIP_PBF), str(RO_CLIP_PBF), "-o", str(MERGED_PBF), "-O"],
        check=True,
    )
    print(f"[OK] Merged PBF size: {MERGED_PBF.stat().st_size / (1024 * 1024):.2f} MB")


def extract_layer(name: str, filters: list[str], tmp_dir: Path, osmium_bin: str) -> None:
    tmp_pbf = tmp_dir / f"{name}.osm.pbf"
    tmp_geojson = tmp_dir / f"{name}.geojson"

    # Cross-border admin_level=2 relations can appear in two different versions across UA/RO snapshots
    # of different dates; read border from a single country clip (RO_CLIP_PBF) to avoid duplicate relation IDs.
    src_pbf = RO_CLIP_PBF if name == "border" else MERGED_PBF

    subprocess.run(
        [osmium_bin, "tags-filter", str(src_pbf), *filters, "-o", str(tmp_pbf), "-O"],
        check=True,
    )
    subprocess.run(
        [osmium_bin, "export", str(tmp_pbf), "-o", str(tmp_geojson), "-O"],
        check=True,
    )

    gdf = gpd.read_file(tmp_geojson)
    if gdf.empty:
        print(f"[WARN] {name}: 0 features")
        return

    if name == "border":
        if "admin_level" in gdf.columns:
            gdf = gdf[gdf["admin_level"].astype(str) == "2"].copy()
        else:
            gdf = gdf.iloc[0:0].copy()
        if gdf.empty:
            print(f"[WARN] {name}: 0 admin_level=2 features")
            return

    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")

    gdf = gdf.to_crs("EPSG:32635")
    gdf = gpd.clip(gdf, CLIP_BOX)
    gdf = gdf[gdf.geometry.notna() & (~gdf.geometry.is_empty)].reset_index(drop=True)

    cols = [c for c in KEEP_COLS if c in gdf.columns]
    gdf = gdf[cols]
    for c in cols:
        if c != "geometry":
            gdf[c] = gdf[c].astype(str)

    out_path = OUT_DIR / f"{name}.gpkg"
    gdf.to_file(out_path, driver="GPKG")

    cy = gdf.geometry.centroid.y
    n_north = int((cy >= CHORNOHORA_Y_MIN).sum())
    n_south = int((cy < CHORNOHORA_Y_MIN).sum())
    print(f"[OK] {name:10s}: total={len(gdf):6d} (north={n_north:5d}, south={n_south:5d}) -> {out_path}")


def main() -> None:
    skip_clip = "--skip-clip" in sys.argv[1:]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    osmium_bin = resolve_osmium()
    print(f"Using osmium: {osmium_bin}")
    if not (skip_clip and MERGED_PBF.exists() and RO_CLIP_PBF.exists()):
        clip_and_merge(osmium_bin)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for name, filters in LAYERS.items():
            extract_layer(name, filters, tmp_dir, osmium_bin)


if __name__ == "__main__":
    main()
