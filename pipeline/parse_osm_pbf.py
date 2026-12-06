import subprocess
import tempfile
from pathlib import Path

import geopandas as gpd
from shapely.geometry import box

PROJECT_ROOT = Path("/Users/mgrishko/study/diploma/off-trail-project")
PBF_PATH = PROJECT_ROOT / "data" / "raw" / "chornohora.osm.pbf"
OUT_DIR = PROJECT_ROOT / "data" / "raw" / "osm"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Границы сетки GEE EPSG:32635 (E: 294000..333990, N: 5321010..5346000) с запасом 1 км
CLIP_BOX = box(293000, 5320010, 334990, 5347000)

LAYERS = {
    "trails": ["w/highway=path,track,footway"],
    "water": ["w/waterway=river,stream"],
    "cliffs": ["wr/natural=cliff"],
    "protected": [
        "wr/boundary=protected_area,national_park",
        "wr/leisure=nature_reserve",
    ],
}

KEEP_COLS = ["name", "highway", "waterway", "natural", "boundary", "leisure", "geometry"]


def extract_layer(name: str, filters: list[str], tmp_dir: Path) -> None:
    tmp_pbf = tmp_dir / f"{name}.osm.pbf"
    tmp_geojson = tmp_dir / f"{name}.geojson"

    subprocess.run(
        ["osmium", "tags-filter", str(PBF_PATH), *filters, "-o", str(tmp_pbf), "-O"],
        check=True,
    )
    subprocess.run(
        ["osmium", "export", str(tmp_pbf), "-o", str(tmp_geojson), "-O"],
        check=True,
    )

    gdf = gpd.read_file(tmp_geojson)
    if gdf.empty:
        print(f"[WARN] {name}: 0 объектов")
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
    print(f"[OK] {name}: {len(gdf)} объектов -> {out_path}")


def main() -> None:
    if not PBF_PATH.exists():
        raise FileNotFoundError(f"Сначала обрежь дамп в {PBF_PATH}")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for name, filters in LAYERS.items():
            extract_layer(name, filters, tmp_dir)


if __name__ == "__main__":
    main()