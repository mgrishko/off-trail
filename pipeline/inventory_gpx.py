"""Inventory GPX tracks (Huawei Health, etc.) and find off-trail segments >= 300 m (SPEC_v3.md §7.2).

[RU] Инвентаризация GPX-треков (Huawei Health и др.) и поиск off-trail сегментов >= 300 м (SPEC_v3.md §7.2).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import geopandas as gpd
import numpy as np
import rasterio
from pyproj import Transformer
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_GPX_DIR = PROJECT_ROOT / "data" / "raw" / "gpx"
OSM_DIR = PROJECT_ROOT / "data" / "raw" / "osm"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
QGIS_DIR = PROJECT_ROOT / "data" / "qgis"

TRAIL_BUFFER_M = 30.0
MIN_OFFTRAIL_SEG_M = 300.0
SUBALPINE_MIN_M = 1200.0


def parse_gpx_points(gpx_path: Path) -> tuple[list[tuple[float, float, float | None, str | None]], str]:
    """Read GPX 1.0 / 1.1 and return (lat, lon, ele, time) points with track type/name.

    [RU] Читает GPX 1.0 / 1.1 и возвращает список (lat, lon, ele, time) + тип/название трека.
    """
    tree = ET.parse(gpx_path)
    root = tree.getroot()
    ns_uri = root.tag.split("}")[0].strip("{") if "}" in root.tag else ""
    prefix = f"{{{ns_uri}}}" if ns_uri else ""

    trk_type = ""
    for tag in ("name", "type"):
        el = root.find(f".//{prefix}trk/{prefix}{tag}")
        if el is not None and el.text and el.text.strip():
            trk_type = f"{trk_type} {el.text.strip()}".strip()

    pts: list[tuple[float, float, float | None, str | None]] = []
    for pt in root.findall(f".//{prefix}trkpt"):
        lat = float(pt.attrib["lat"])
        lon = float(pt.attrib["lon"])
        ele_el = pt.find(f"{prefix}ele")
        tim_el = pt.find(f"{prefix}time")
        ele = float(ele_el.text) if (ele_el is not None and ele_el.text) else None
        tim = tim_el.text.strip() if (tim_el is not None and tim_el.text) else None
        pts.append((lat, lon, ele, tim))
    return pts, trk_type or "unknown"


def extract_offtrail_segments(
    xs: np.ndarray,
    ys: np.ndarray,
    is_offtrail: np.ndarray,
    in_grid: np.ndarray,
    in_subalpine: np.ndarray,
    min_len_m: float = MIN_OFFTRAIL_SEG_M,
) -> list[dict[str, float | int]]:
    """Slice contiguous off-trail segments within the grid and compute their lengths.

    [RU] Нарезает непрерывные участки off-trail внутри сетки и считает их длину.
    """
    segs: list[dict[str, float | int]] = []
    valid = is_offtrail & in_grid
    n = len(valid)
    i = 0
    while i < n:
        if not valid[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and valid[j + 1]:
            j += 1
        if j > i:
            dx = np.diff(xs[i : j + 1])
            dy = np.diff(ys[i : j + 1])
            length_m = float(np.hypot(dx, dy).sum())
            sub_frac = float(in_subalpine[i : j + 1].mean())
            if length_m >= min_len_m:
                segs.append(
                    {
                        "i0": i,
                        "i1": j,
                        "n_pts": j - i + 1,
                        "length_m": length_m,
                        "subalpine_frac": sub_frac,
                    }
                )
        i = j + 1
    return segs


def main() -> None:
    parser = argparse.ArgumentParser(description="Inventory GPX tracks for Experiment #2")
    parser.add_argument("files", nargs="*", help="Paths to GPX files (default: data/raw/gpx/*.gpx)")
    args = parser.parse_args()

    if args.files:
        gpx_files = [Path(f) for f in args.files]
    else:
        gpx_files = sorted(RAW_GPX_DIR.glob("*.gpx")) if RAW_GPX_DIR.exists() else []

    if not gpx_files:
        print(f"No GPX files found (expected in {RAW_GPX_DIR} or as CLI arguments).")
        return

    with rasterio.open(PROC_DIR / "chornohora_fabdem_30m.tif") as src:
        dem = src.read(1)
        transform = src.transform
        bounds = src.bounds
        rows, cols = dem.shape

    # 30 m buffer around OSM trails and access roads
    # [RU] Буфер 30 м вокруг троп и подъездных дорог OSM
    osm_geoms = []
    for name in ("trails.gpkg", "roads.gpkg"):
        p = OSM_DIR / name
        if p.exists():
            g = gpd.read_file(p).to_crs("EPSG:32635")
            g = g[g.geometry.notna() & (~g.geometry.is_empty)]
            osm_geoms.extend(g.geometry.tolist())
    osm_trails_buf = unary_union(osm_geoms).buffer(TRAIL_BUFFER_M)

    peaks = gpd.read_file(QGIS_DIR / "landmarks_peaks.gpkg").to_crs("EPSG:32635")
    blocks = gpd.read_file(QGIS_DIR / "spatial_blocks_2km.gpkg").to_crs("EPSG:32635")
    test_union = unary_union(blocks[blocks["split"] == "test"].geometry)

    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32635", always_xy=True)

    total_segs = 0
    total_off_m = 0.0

    print(f"=== GPX INVENTORY (OSM trail buffer = {TRAIL_BUFFER_M:.0f} m, segment threshold >= {MIN_OFFTRAIL_SEG_M:.0f} m) ===")
    for gpx_path in gpx_files:
        pts, trk_type = parse_gpx_points(gpx_path)
        if len(pts) < 2:
            print(f"[SKIP] {gpx_path.name}: too few points ({len(pts)})")
            continue

        lats = np.array([p[0] for p in pts], dtype=np.float64)
        lons = np.array([p[1] for p in pts], dtype=np.float64)
        xs, ys = transformer.transform(lons, lats)
        xs = np.asarray(xs, dtype=np.float64)
        ys = np.asarray(ys, dtype=np.float64)

        step_m = np.hypot(np.diff(xs), np.diff(ys))
        total_len_m = float(step_m.sum())
        in_grid = (xs >= bounds.left) & (xs <= bounds.right) & (ys >= bounds.bottom) & (ys <= bounds.top)

        # Elevation from FABDEM
        # [RU] Высота по FABDEM
        col_idx = np.floor((xs - transform.c) / transform.a).astype(int)
        row_idx = np.floor((ys - transform.f) / transform.e).astype(int)
        valid_rc = in_grid & (row_idx >= 0) & (row_idx < rows) & (col_idx >= 0) & (col_idx < cols)
        h_dem = np.full(len(pts), np.nan, dtype=np.float32)
        h_dem[valid_rc] = dem[row_idx[valid_rc], col_idx[valid_rc]]
        in_subalpine = valid_rc & (h_dem >= SUBALPINE_MIN_M)

        # Check whether points fall inside the 30 m OSM trail/road buffer (vectorized GeoSeries check)
        # [RU] Проверка попадания в 30-метровый буфер троп/дорог OSM
        # [RU] (подвыборка / векторная проверка через GeoSeries)
        pt_gs = gpd.GeoSeries([Point(x, y) for x, y in zip(xs, ys)], crs="EPSG:32635")
        on_trail = pt_gs.within(osm_trails_buf).to_numpy()
        is_offtrail = ~on_trail

        # Total off-trail length within the grid
        # [RU] Общая длина вне троп (внутри сетки)
        seg_off_mask = (is_offtrail[:-1] & is_offtrail[1:] & in_grid[:-1] & in_grid[1:])
        offtrail_total_m = float(step_m[seg_off_mask].sum())

        segs = extract_offtrail_segments(xs, ys, is_offtrail, in_grid, in_subalpine)

        # Nearest peak to the track midpoint
        # [RU] Ближайшая вершина к середине трека
        mid_pt = Point(float(np.median(xs)), float(np.median(ys)))
        dists = peaks.geometry.distance(mid_pt)
        p_idx = dists.idxmin()
        near_peak = f"{peaks.loc[p_idx, 'name']} ({dists.loc[p_idx] / 1000:.1f} km)"

        line = LineString(zip(xs, ys))
        touches_test = bool(line.intersects(test_union))

        eles = [p[2] for p in pts if p[2] is not None]
        ele_str = f"{min(eles):.0f}..{max(eles):.0f} m (GPX)" if eles else "none"
        dem_str = f"{np.nanmin(h_dem):.0f}..{np.nanmax(h_dem):.0f} m (DEM)" if valid_rc.any() else "outside grid"

        print(f"\nFile: {gpx_path.name} | type: {trk_type} | points: {len(pts)} | date: {(pts[0][3] or '')[:10]}")
        print(f"  Length: {total_len_m / 1000:.2f} km | in Chornohora grid: {in_grid.mean():.1%} | subalpine belt >=1200 m: {in_subalpine.mean():.1%}")
        print(f"  Elevation: {ele_str} | {dem_str} | landmark: {near_peak} | intersects test blocks: {touches_test}")
        print(
            f"  Outside 30m OSM trail/road buffer: {offtrail_total_m:.0f} m ({offtrail_total_m / max(total_len_m, 1):.1%}) | "
            f"contiguous off-trail segments >= {MIN_OFFTRAIL_SEG_M:.0f} m: {len(segs)}"
        )
        for k, s in enumerate(segs, 1):
            print(f"    Segment #{k}: {s['length_m']:.0f} m ({s['n_pts']} points, subalpine belt {s['subalpine_frac']:.0%})")
            total_segs += 1
            total_off_m += float(s["length_m"])

    print(f"\n=== TOTAL: files={len(gpx_files)}, off-trail segments >= 300 m = {total_segs} (total {total_off_m / 1000:.2f} km) ===")


if __name__ == "__main__":
    main()
