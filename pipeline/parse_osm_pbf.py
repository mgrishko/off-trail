import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import geopandas as gpd
from shapely.geometry import box

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PBF_PATH = PROJECT_ROOT / "data" / "raw" / "chornohora.osm.pbf"
OUT_DIR = PROJECT_ROOT / "data" / "raw" / "osm"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# GEE EPSG:32635 grid bounds (E: 294000..333990, N: 5321010..5346000) with a 1 km margin
# [RU] Границы сетки GEE EPSG:32635 (E: 294000..333990, N: 5321010..5346000) с запасом 1 км
CLIP_BOX = box(293000, 5320010, 334990, 5347000)

LAYERS = {
    "trails": ["w/highway=path,track,footway"],
    "roads": ["w/highway=unclassified,service,residential,tertiary"],
    "water": ["w/waterway=river,stream"],
    "lakes": ["wr/natural=water"],
    "cliffs": ["wr/natural=cliff"],
    "protected": [
        "wr/boundary=protected_area,national_park",
        "wr/leisure=nature_reserve",
    ],
}

KEEP_COLS = ["name", "highway", "waterway", "water", "natural", "boundary", "leisure", "geometry"]


def resolve_osmium() -> str:
    """Locate the osmium binary in PATH or next to the active Python interpreter.

    [RU] Найти бинарник osmium в PATH или рядом с текущим интерпретатором Python.
    """
    found = shutil.which("osmium")
    if found:
        return found
    candidate = Path(sys.executable).parent / "osmium"
    if candidate.is_file():
        return str(candidate)
    raise FileNotFoundError("osmium binary not found in PATH or alongside the Python interpreter.")


def extract_layer(name: str, filters: list[str], tmp_dir: Path, osmium_bin: str) -> None:
    tmp_pbf = tmp_dir / f"{name}.osm.pbf"
    tmp_geojson = tmp_dir / f"{name}.geojson"

    subprocess.run(
        [osmium_bin, "tags-filter", str(PBF_PATH), *filters, "-o", str(tmp_pbf), "-O"],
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
    print(f"[OK] {name}: {len(gdf)} features -> {out_path}")


def main() -> None:
    if not PBF_PATH.exists():
        raise FileNotFoundError(f"Clip the OSM dump to {PBF_PATH} first")

    osmium_bin = resolve_osmium()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for name, filters in LAYERS.items():
            extract_layer(name, filters, tmp_dir, osmium_bin)


if __name__ == "__main__":
    main()