"""Rasterize OSM vector layers onto the exact 30 m Chornohora grid (833x1133, EPSG:32635).

[RU] Растеризация векторных слоёв OSM под точную 30-метровую сетку Черногоры (833x1133, EPSG:32635).
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from shapely.geometry.base import BaseGeometry

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REF_RASTER = PROJECT_ROOT / "data" / "processed" / "chornohora_fabdem_30m.tif"
OSM_DIR = PROJECT_ROOT / "data" / "raw" / "osm"
OUT_PATH = PROJECT_ROOT / "data" / "processed" / "osm_masks.npz"

EXPECTED_SHAPE = (833, 1133)
EXPECTED_CRS = "EPSG:32635"


def load_geometries(gpkg_path: Path, target_crs: rasterio.crs.CRS, *, only_natural_water: bool = False) -> gpd.GeoDataFrame:
    """Load a GPKG layer, reproject to the target CRS, and drop empty or point geometries.

    [RU] Загрузить GPKG, привести к целевой CRS, отбросить пустые и точечные геометрии.
    """
    if not gpkg_path.exists():
        raise FileNotFoundError(f"OSM layer not found: {gpkg_path}")

    gdf = gpd.read_file(gpkg_path)
    if gdf.empty:
        return gdf

    if gdf.crs is None:
        gdf = gdf.set_crs(target_crs)
    elif gdf.crs != target_crs:
        gdf = gdf.to_crs(target_crs)

    if only_natural_water and "natural" in gdf.columns:
        gdf = gdf[gdf["natural"].astype(str) == "water"].copy()

    gdf = gdf[gdf.geometry.notna() & (~gdf.geometry.is_empty)].copy()
    if gdf.empty:
        return gdf

    # Explode any GeometryCollection features to safely filter out Point/MultiPoint geometries
    # [RU] Раскрываем GeometryCollection, если они есть, чтобы безопасно отфильтровать Point/MultiPoint
    if (gdf.geom_type == "GeometryCollection").any():
        gdf = gdf.explode(index_parts=False).reset_index(drop=True)
        gdf = gdf[gdf.geometry.notna() & (~gdf.geometry.is_empty)].copy()

    gdf = gdf[~gdf.geom_type.isin(["Point", "MultiPoint"])].reset_index(drop=True)
    return gdf


def _to_boundary_if_polygon(geom: BaseGeometry) -> BaseGeometry:
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        return geom.boundary
    return geom


def prepare_linear_geometries(gdf: gpd.GeoDataFrame) -> list[BaseGeometry]:
    """Prepare linear geometries by converting Polygon/MultiPolygon features to geometry.boundary.

    [RU] Подготовить линейные геометрии: Polygon/MultiPolygon переводятся в geometry.boundary.
    """
    if gdf.empty:
        return []
    geoms = [_to_boundary_if_polygon(g) for g in gdf.geometry]
    return [g for g in geoms if g is not None and not g.is_empty]


def prepare_polygon_geometries(gdf: gpd.GeoDataFrame) -> list[BaseGeometry]:
    """Keep only areal geometries (Polygon/MultiPolygon).

    [RU] Оставить только площадные геометрии (Polygon/MultiPolygon).
    """
    if gdf.empty:
        return []
    polys = gdf[gdf.geom_type.isin(["Polygon", "MultiPolygon"])]
    return [g for g in polys.geometry if g is not None and not g.is_empty]


def rasterize_mask(
    geoms: list[BaseGeometry],
    out_shape: tuple[int, int],
    transform: rasterio.Affine,
    *,
    all_touched: bool = False,
) -> np.ndarray:
    """Rasterize a list of geometries into a boolean mask of the given shape.

    [RU] Растеризовать список геометрий в булеву маску заданной формы.
    """
    if not geoms:
        return np.zeros(out_shape, dtype=np.bool_)

    burned = rasterize(
        [(geom, 1) for geom in geoms],
        out_shape=out_shape,
        transform=transform,
        fill=0,
        all_touched=all_touched,
        dtype="uint8",
    )
    return burned.astype(np.bool_)


def main() -> None:
    if not REF_RASTER.exists():
        raise FileNotFoundError(f"Reference raster not found: {REF_RASTER}")

    with rasterio.open(REF_RASTER) as src:
        out_shape = (src.height, src.width)
        transform = src.transform
        crs = src.crs
        dem = src.read(1)

    assert out_shape == EXPECTED_SHAPE, f"Expected grid shape {EXPECTED_SHAPE}, got {out_shape}"
    assert crs is not None and crs.to_string() == EXPECTED_CRS, (
        f"Expected CRS {EXPECTED_CRS}, got {crs}"
    )

    # Linear layers: drop Point geometries and use boundary for Polygon/MultiPolygon.
    # Use all_touched=False for trails/roads (8-connected line rasterization in GDAL/rasterio).
    # Use all_touched=True for cliffs (solid barrier with no diagonal leaks).
    # [RU] Линейные слои: Point отброшены, у Polygon/MultiPolygon берётся boundary
    # [RU] Для trails/roads all_touched=False (8-связная растеризация линий в GDAL/rasterio)
    # [RU] Для cliffs all_touched=True (сплошной барьер без диагональных утечек)
    linear_specs = [
        ("trail", OSM_DIR / "trails.gpkg", False),
        ("road", OSM_DIR / "roads.gpkg", False),
        ("cliff", OSM_DIR / "cliffs.gpkg", True),
    ]

    masks: dict[str, np.ndarray] = {}

    for key, path, all_touched in linear_specs:
        gdf = load_geometries(path, crs)
        geoms = prepare_linear_geometries(gdf)
        masks[key] = rasterize_mask(geoms, out_shape, transform, all_touched=all_touched)

    # Split lakes.gpkg (natural=water): river polygons (water == 'river') go into
    # the water penalty and major_river masks, while standing water bodies become the lake (inf) barrier.
    # [RU] Разделяем lakes.gpkg (natural=water): полигоны русел (water == 'river')
    # [RU] идут в водный штраф water и в major_river, а стоячие водоёмы -> барьер lake (inf)
    lakes_gdf = load_geometries(OSM_DIR / "lakes.gpkg", crs, only_natural_water=True)
    lakes_polys = lakes_gdf[lakes_gdf.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    if "water" in lakes_polys.columns:
        is_river_poly = lakes_polys["water"].astype(str) == "river"
    else:
        is_river_poly = np.zeros(len(lakes_polys), dtype=bool)

    still_lake_geoms = prepare_polygon_geometries(lakes_polys[~is_river_poly])
    river_poly_geoms = prepare_polygon_geometries(lakes_polys[is_river_poly])
    still_lake_mask = rasterize_mask(still_lake_geoms, out_shape, transform, all_touched=False)
    river_poly_mask = rasterize_mask(river_poly_geoms, out_shape, transform, all_touched=False)

    # Waterways (waterway=river,stream): merge linear channels and streams with river polygons
    # [RU] Водные линии (waterway=river,stream): русла и ручьи объединяем с полигонами рек
    water_gdf = load_geometries(OSM_DIR / "water.gpkg", crs)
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

    # Protected areas (Polygon/MultiPolygon)
    # [RU] Охраняемые территории (Polygon/MultiPolygon)
    prot_gdf = load_geometries(OSM_DIR / "protected.gpkg", crs)
    masks["protected"] = rasterize_mask(prepare_polygon_geometries(prot_gdf), out_shape, transform, all_touched=False)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_PATH, **masks)

    subalpine = dem >= 1200.0
    total_px = out_shape[0] * out_shape[1]
    print(f"[OK] OSM masks saved to {OUT_PATH}")
    print(f"{'mask':<12} {'shape':<12} {'dtype':<8} {'true_px':>9} {'grid_%':>8} {'subalp_px':>10}")
    print("-" * 65)
    for key, mask in masks.items():
        assert mask.shape == EXPECTED_SHAPE, f"{key}: invalid shape {mask.shape}"
        assert mask.dtype == np.bool_, f"{key}: invalid dtype {mask.dtype}"
        true_px = int(mask.sum())
        assert true_px > 0, f"{key}: empty mask (0 True pixels)"
        subalp_px = int((mask & subalpine).sum())
        pct = 100.0 * true_px / total_px
        print(f"{key:<12} {str(mask.shape):<12} {str(mask.dtype):<8} {true_px:9d} {pct:7.3f}% {subalp_px:10d}")


if __name__ == "__main__":
    main()
