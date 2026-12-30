from pathlib import Path
import osmnx as ox
import geopandas as gpd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "data" / "raw" / "osm"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Bounding box matching the GEE 1333x833 grid (EPSG:32635: E 294000..333990, N 5321010..5346000)
# with ~1 km margin. Order: (west, south, east, north).
# [RU] BBOX под сетку GEE 1333x833 (EPSG:32635: E 294000..333990, N 5321010..5346000) с запасом ~1 км
# [RU] Порядок: (west, south, east, north)
BBOX = (24.22, 47.99, 24.79, 48.26)

LAYERS = {
    "trails": {"highway": ["path", "track", "footway"]},
    "water": {"waterway": ["river", "stream"]},
    "cliffs": {"natural": ["cliff"]},
    "protected": {"boundary": ["protected_area"], "leisure": ["nature_reserve"]},
}

KEEP_COLS = ["name", "highway", "waterway", "natural", "boundary", "leisure", "geometry"]


def fetch_features(bbox: tuple[float, float, float, float], tags: dict) -> gpd.GeoDataFrame:
    west, south, east, north = bbox
    major_ver = int(ox.__version__.split(".")[0])
    if major_ver >= 2:
        return ox.features_from_bbox(bbox=(west, south, east, north), tags=tags)
    return ox.features_from_bbox(north=north, south=south, east=east, west=west, tags=tags)


def main():
    print(f"osmnx v{ox.__version__} | Output dir: {OUT_DIR}")
    for name, tags in LAYERS.items():
        try:
            gdf = fetch_features(BBOX, tags)
        except Exception as e:
            print(f"[WARN] {name}: failed to download or 0 features ({e})")
            continue

        if gdf.empty:
            print(f"[WARN] {name}: 0 features")
            continue

        gdf = gdf.to_crs("EPSG:32635").reset_index(drop=True)
        cols = [c for c in KEEP_COLS if c in gdf.columns]
        gdf = gdf[cols]

        # Cast non-geometry columns to strings so GeoPackage export does not fail on OSM list values.
        # [RU] Приводим не-геометрические колонки к строкам, чтобы GPKG не падал на списках из OSM
        for c in cols:
            if c != "geometry":
                gdf[c] = gdf[c].astype(str)

        out_path = OUT_DIR / f"{name}.gpkg"
        gdf.to_file(out_path, driver="GPKG")
        print(f"[OK] {name}: {len(gdf)} features -> {out_path}")


if __name__ == "__main__":
    main()