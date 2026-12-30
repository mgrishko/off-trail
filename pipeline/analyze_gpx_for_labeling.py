"""Analyze personal (24) and public OSM (>=2019) GPX tracks for Step 1 labeling and export QGIS layers.

Outputs in `data/raw/gpx/curated/` (gitignored):
  - `personal_24_tracks.gpkg`         — 24 personal tracks (EPSG:32635, vehicle tails >15 km/h trimmed);
  - `osm_public_2019plus_tracks.gpkg` — clean summer pedestrian OSM tracks (>=2019, stitched by `<url>`);
  - `gpx_labeling_coverage.json`      — train/test block coverage summary (personal + OSM + 7 off-trail).

Strict rule (SPEC_v3.md §4.1): GPX tracks are NEVER converted automatically into training labels;
they are loaded in QGIS strictly as a read-only field reference over Google/Esri imagery.

[RU]
Анализ личных (24) и открытых OSM (>=2019) GPX-треков для разметки Шага 1 и экспорт слоёв в QGIS.

Создаёт в data/raw/gpx/curated/ (в .gitignore):
  - personal_24_tracks.gpkg         — 24 личных трека (EPSG:32635, без авто-хвостов >15 км/ч);
  - osm_public_2019plus_tracks.gpkg — чистые летние пешеходные треки OSM (>=2019, сшитые по <url>);
  - gpx_labeling_coverage.json      — сводка покрытия train/test-блоков (личные + OSM + 7 off-trail).

Строгое правило SPEC_v3.md §4.1: GPX-треки НЕ превращаются автоматически в обучающие метки,
а подключаются в QGIS как read-only полевой ориентир поверх снимков Google/Esri.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.mask import mask
from shapely.geometry import LineString, MultiLineString

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_GPX_DIR = PROJECT_ROOT / "data" / "raw" / "gpx"
OSM_GPX_DIR = RAW_GPX_DIR / "osm_public"
CURATED_DIR = RAW_GPX_DIR / "curated"
QGIS_DIR = PROJECT_ROOT / "data" / "qgis"
PROC_DIR = PROJECT_ROOT / "data" / "processed"

MIN_YEAR = 2019
SUMMER_MONTHS = {5, 6, 7, 8, 9, 10}
MAX_GAP_S = 120.0
MAX_STEP_M = 60.0
MAX_PEDESTRIAN_MPS = 3.5  # 12.6 km/h | [RU] 12.6 км/ч


def parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.strip().replace("Z", "+00:00"))
    except ValueError:
        return None


def parse_personal_gpx(gpx_path: Path):
    root = ET.parse(gpx_path).getroot()
    ns = root.tag.split("}")[0].strip("{") if "}" in root.tag else ""
    pre = f"{{{ns}}}" if ns else ""
    typ_el = root.find(f".//{pre}trk/{pre}type")
    trk_type = typ_el.text.strip() if (typ_el is not None and typ_el.text) else "Hike"
    pts = []
    for pt in root.findall(f".//{pre}trkpt"):
        lat = float(pt.attrib["lat"])
        lon = float(pt.attrib["lon"])
        ele_el = pt.find(f"{pre}ele")
        t_el = pt.find(f"{pre}time")
        ele = float(ele_el.text) if (ele_el is not None and ele_el.text) else np.nan
        t = parse_iso(t_el.text) if (t_el is not None and t_el.text) else None
        pts.append((lat, lon, ele, t))
    return trk_type, pts


def trim_vehicle_tail(xs: np.ndarray, ys: np.ndarray, ts: list[datetime]) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Trim the trailing track segment at sustained speed > 15 km/h over a 10-s window.

    [RU] Обрезает хвост трека при устойчивой скорости > 15 км/ч на 10-с окне.
    """
    step = np.hypot(np.diff(xs), np.diff(ys))
    total_km = float(step.sum() / 1000.0)
    t_sec = np.array([t.timestamp() for t in ts], dtype=np.float64)
    cs_d = np.concatenate([[0.0], np.cumsum(step)])

    cut_idx = len(xs)
    for i in range(10, len(xs)):
        dt = t_sec[i] - t_sec[i - 10]
        dd = cs_d[i] - cs_d[i - 10]
        if dt > 3.0 and (dd / dt) > 4.2:
            cut_idx = i - 10
            break

    xs_c, ys_c = xs[:cut_idx], ys[:cut_idx]
    hike_km = float(np.hypot(np.diff(xs_c), np.diff(ys_c)).sum() / 1000.0) if len(xs_c) > 1 else 0.0
    return xs_c, ys_c, hike_km, max(0.0, total_km - hike_km)


def split_pedestrian_lines(
    xs: np.ndarray, ys: np.ndarray, ts: list[datetime]
) -> tuple[list[LineString], float]:
    """Extract clean pedestrian lines free of pauses >120 s, jumps >60 m, and vehicle speed >12.6 km/h.

    [RU] Извлекает чистые пешеходные линии без пауз >120 с, скачков >60 м и авто >12.6 км/ч.
    """
    n = len(xs)
    if n < 5:
        return [], 0.0
    t_sec = np.array([t.timestamp() for t in ts], dtype=np.float64)
    dt = np.diff(t_sec)
    step = np.hypot(np.diff(xs), np.diff(ys))
    speed = np.where(dt > 0, step / np.maximum(dt, 1e-6), np.inf)

    win = min(10, len(step))
    if win >= 3:
        cs_d = np.concatenate([[0.0], np.cumsum(step)])
        cs_t = np.concatenate([[0.0], np.cumsum(np.maximum(dt, 0.0))])
        i0 = np.maximum(0, np.arange(len(step)) - win + 1)
        i1 = np.arange(1, len(step) + 1)
        win_d = cs_d[i1] - cs_d[i0]
        win_t = cs_t[i1] - cs_t[i0]
        win_speed = np.where(win_t > 2.0, win_d / np.maximum(win_t, 1e-6), speed)
    else:
        win_speed = speed

    good = (
        (dt > 0.0)
        & (dt <= MAX_GAP_S)
        & (step <= MAX_STEP_M)
        & (speed <= MAX_PEDESTRIAN_MPS * 1.4)
        & (win_speed <= MAX_PEDESTRIAN_MPS)
    )

    lines: list[LineString] = []
    total_m = 0.0
    i = 0
    while i < n - 1:
        if not good[i]:
            i += 1
            continue
        j = i
        while j + 1 < n - 1 and good[j + 1]:
            j += 1
        if (j + 1) - i >= 5:
            sub_x = xs[i : j + 2]
            sub_y = ys[i : j + 2]
            seg_m = float(np.hypot(np.diff(sub_x), np.diff(sub_y)).sum())
            if seg_m >= 150.0:
                lines.append(LineString(zip(sub_x, sub_y)).simplify(10.0, preserve_topology=False))
                total_m += seg_m
        i = j + 1
    return lines, total_m / 1000.0


def build_osm_public_layer(
    transformer: Transformer, dem: np.ndarray, transform, bounds, test_union
) -> gpd.GeoDataFrame:
    """Stitch and export clean summer pedestrian OSM tracks (>=2019) inside the Chornohora grid.

    [RU] Сшивает и экспортирует чистые летние пешеходные треки OSM (>=2019) в сетке Черногоры.
    """
    rows, cols = dem.shape
    by_url: dict[str, dict] = {}
    if OSM_GPX_DIR.exists():
        for p in sorted(OSM_GPX_DIR.glob("*.gpx")):
            try:
                root = ET.parse(p).getroot()
            except ET.ParseError:
                continue
            ns = root.tag.split("}")[0].strip("{") if "}" in root.tag else ""
            pre = f"{{{ns}}}" if ns else ""
            for trk in root.findall(f".//{pre}trk"):
                name_el = trk.find(f"{pre}name")
                url_el = trk.find(f"{pre}url")
                trk_name = (name_el.text or "").strip() if name_el is not None else p.name
                trk_url = (url_el.text or "").strip() if url_el is not None else ""
                if not trk_url:
                    continue
                rec = by_url.setdefault(trk_url, {"name": trk_name, "pts": []})
                for pt in trk.findall(f".//{pre}trkpt"):
                    try:
                        lat = float(pt.attrib["lat"])
                        lon = float(pt.attrib["lon"])
                    except (KeyError, ValueError):
                        continue
                    t_el = pt.find(f"{pre}time")
                    t_dt = parse_iso(t_el.text) if (t_el is not None and t_el.text) else None
                    if t_dt is not None:
                        rec["pts"].append((lat, lon, t_dt))

    out_rows = []
    for trk_url, rec in sorted(by_url.items()):
        pts = rec["pts"]
        if len(pts) < 10:
            continue
        pts.sort(key=lambda x: x[2].timestamp())
        # Deduplicate points along the west/east tile seam
        # [RU] Дедуп на стыке тайлов west/east
        dedup = [pts[0]]
        for pt in pts[1:]:
            if pt[2] != dedup[-1][2] or pt[0] != dedup[-1][0] or pt[1] != dedup[-1][1]:
                dedup.append(pt)
        mid_t = dedup[len(dedup) // 2][2]
        if mid_t.year < MIN_YEAR or mid_t.month not in SUMMER_MONTHS:
            continue

        lats = np.array([q[0] for q in dedup], dtype=np.float64)
        lons = np.array([q[1] for q in dedup], dtype=np.float64)
        ts = [q[2] for q in dedup]
        xs, ys = transformer.transform(lons, lats)
        xs = np.asarray(xs, dtype=np.float64)
        ys = np.asarray(ys, dtype=np.float64)

        in_grid = (xs >= bounds.left) & (xs <= bounds.right) & (ys >= bounds.bottom) & (ys <= bounds.top)
        if in_grid.sum() < 10:
            continue
        col_i = np.floor((xs - transform.c) / transform.a).astype(int)
        row_i = np.floor((ys - transform.f) / transform.e).astype(int)
        valid_rc = in_grid & (row_i >= 0) & (row_i < rows) & (col_i >= 0) & (col_i < cols)
        h_dem = np.full(len(xs), np.nan, dtype=np.float32)
        h_dem[valid_rc] = dem[row_i[valid_rc], col_i[valid_rc]]
        if not (valid_rc & (h_dem >= 1200.0)).any():
            continue

        lines, hike_km = split_pedestrian_lines(xs, ys, ts)
        if not lines or hike_km < 0.3:
            continue
        geom = lines[0] if len(lines) == 1 else MultiLineString(lines)
        out_rows.append(
            {
                "trk_url": trk_url,
                "trk_name": rec["name"],
                "date": mid_t.strftime("%Y-%m-%d"),
                "year": int(mid_t.year),
                "hike_km": round(hike_km, 2),
                "ele_min_dem": int(round(float(np.nanmin(h_dem[valid_rc])))),
                "ele_max_dem": int(round(float(np.nanmax(h_dem[valid_rc])))),
                "touches_test": bool(geom.intersects(test_union)),
                "geometry": geom,
            }
        )

    gdf = gpd.GeoDataFrame(out_rows, crs="EPSG:32635")
    out_path = CURATED_DIR / "osm_public_2019plus_tracks.gpkg"
    gdf.to_file(out_path, driver="GPKG")
    print(f"[OK] Saved public OSM GPX layer (>=2019, summer): {out_path} ({len(gdf)} tracks, {gdf['hike_km'].sum():.2f} km hiking)")
    return gdf


def main() -> None:
    CURATED_DIR.mkdir(parents=True, exist_ok=True)
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32635", always_xy=True)

    blocks = gpd.read_file(QGIS_DIR / "spatial_blocks_2km.gpkg").to_crs("EPSG:32635")
    polys = gpd.read_file(QGIS_DIR / "train_polygons_pilot.gpkg").to_crs("EPSG:32635")
    peaks = gpd.read_file(QGIS_DIR / "landmarks_peaks.gpkg").to_crs("EPSG:32635")
    offtrail_gdf = gpd.read_file(CURATED_DIR / "offtrail_segments_v1.gpkg").to_crs("EPSG:32635")
    test_union = blocks[blocks["split"] == "test"].geometry.union_all()

    with rasterio.open(PROC_DIR / "chornohora_fabdem_30m.tif") as src_dem, rasterio.open(
        PROC_DIR / "chornohora_esa_frac_30m.tif"
    ) as src_esa:
        dem = src_dem.read(1).astype(np.float32)
        transform = src_dem.transform
        bounds = src_dem.bounds

        # 1. Personal 24 GPX tracks
        # [RU] 1. Личные 24 трека
        raw_recs = []
        for p in sorted(RAW_GPX_DIR.glob("*.gpx")):
            trk_type, pts = parse_personal_gpx(p)
            lats = np.array([q[0] for q in pts], dtype=np.float64)
            lons = np.array([q[1] for q in pts], dtype=np.float64)
            eles = np.array([q[2] for q in pts], dtype=np.float64)
            ts = [q[3] for q in pts]
            xs, ys = transformer.transform(lons, lats)
            xs = np.asarray(xs, dtype=np.float64)
            ys = np.asarray(ys, dtype=np.float64)

            xs_c, ys_c, hike_km, trimmed_km = trim_vehicle_tail(xs, ys, ts)
            eles_c = eles[: len(xs_c)]
            geom = LineString(zip(xs_c, ys_c)).simplify(5.0, preserve_topology=False)
            raw_recs.append(
                {
                    "filename": p.name,
                    "t0": ts[0],
                    "t1": ts[len(xs_c) - 1],
                    "date": ts[0].strftime("%Y-%m-%d"),
                    "season": "summer" if ts[0].month in SUMMER_MONTHS else "winter",
                    "trk_type": trk_type,
                    "hike_km": round(hike_km, 2),
                    "trimmed_km": round(trimmed_km, 2),
                    "ele_min": int(round(float(np.nanmin(eles_c)))),
                    "ele_max": int(round(float(np.nanmax(eles_c)))),
                    "geometry": geom,
                }
            )

        raw_recs.sort(key=lambda r: r["t0"])
        trip_id = 0
        prev_t1 = None
        for r in raw_recs:
            if prev_t1 is None or (r["t0"] - prev_t1).total_seconds() > 48 * 3600:
                trip_id += 1
            r["trip_id"] = trip_id
            r["label"] = f"#{trip_id} {r['date']} ({r['hike_km']} km)"
            prev_t1 = r["t1"]

        tracks_gdf = gpd.GeoDataFrame(
            [
                {
                    "trip_id": r["trip_id"],
                    "filename": r["filename"],
                    "date": r["date"],
                    "season": r["season"],
                    "trk_type": r["trk_type"],
                    "hike_km": r["hike_km"],
                    "trimmed_km": r["trimmed_km"],
                    "ele_min": r["ele_min"],
                    "ele_max": r["ele_max"],
                    "touches_test": bool(r["geometry"].intersects(test_union)),
                    "label": r["label"],
                    "geometry": r["geometry"],
                }
                for r in raw_recs
            ],
            crs="EPSG:32635",
        )
        out_pers = CURATED_DIR / "personal_24_tracks.gpkg"
        tracks_gdf.to_file(out_pers, driver="GPKG")
        print(f"[OK] Saved personal GPX layer: {out_pers} ({len(tracks_gdf)} tracks, {tracks_gdf['hike_km'].sum():.2f} km hiking)")

        # 2. Public OSM GPX >= 2019 (summer, pedestrian, subalpine belt)
        # [RU] 2. Открытые OSM GPX >= 2019 (лето, пешеходные, субальпика)
        osm_gdf = build_osm_public_layer(transformer, dem, transform, bounds, test_union)

        # 3. Map the 7 off-trail segments (>=2019) to spatial blocks
        # [RU] 3. Привязка 7 off-trail сегментов (>=2019) к пространственным блокам
        print("\n=== MAPPING 7 OFF-TRAIL SEGMENTS (>=2019) TO SPATIAL BLOCKS ===")
        offtrail_summary = []
        for _, seg in offtrail_gdf.iterrows():
            hit = blocks[blocks.geometry.intersects(seg.geometry)]
            tr_ids = sorted(int(x) for x in hit[hit["split"] == "train"]["block_id"].tolist())
            te_ids = sorted(int(x) for x in hit[hit["split"] == "test"]["block_id"].tolist())
            offtrail_summary.append(
                {
                    "seg_id": seg["seg_id"],
                    "source": seg["source"],
                    "date": seg["date"],
                    "length_m": float(seg["length_m"]),
                    "near_peak": seg["near_peak"],
                    "train_blocks": tr_ids,
                    "test_blocks": te_ids,
                }
            )
            print(
                f"  {seg['seg_id']} ({seg['source']:10s}, {seg['date']}, {seg['length_m']:6.0f} m, {seg['near_peak']}) -> "
                f"train_blocks={tr_ids}, test_blocks={te_ids}"
            )

        # 4. Coverage summary for 82 train blocks: personal + public OSM (>=2019)
        # [RU] 4. Сводка покрытия 82 train-блоков: личные + открытые OSM (>=2019)
        summer_pers = tracks_gdf[tracks_gdf["season"] == "summer"]
        pers_union = summer_pers.geometry.union_all()
        osm_union = osm_gdf.geometry.union_all() if not osm_gdf.empty else None
        train_blocks = blocks[blocks["split"] == "train"].copy()

        pers_ids = set(int(x) for x in train_blocks[train_blocks.geometry.intersects(pers_union)]["block_id"])
        osm_ids = (
            set(int(x) for x in train_blocks[train_blocks.geometry.intersects(osm_union)]["block_id"])
            if osm_union is not None
            else set()
        )
        both_ids = pers_ids | osm_ids
        osm_only_ids = osm_ids - pers_ids

        labeled_ids = set(
            int(b["block_id"])
            for _, b in train_blocks.iterrows()
            if polys.geometry.centroid.within(b.geometry).any()
        )

        print("\n=== COVERAGE OF 82 TRAIN BLOCKS (PERSONAL + PUBLIC OSM >=2019) ===")
        print(f"  Personal summer tracks (22):  {len(pers_ids)} / {len(train_blocks)} train blocks")
        print(f"  Public OSM >=2019 ({len(osm_gdf)}):     {len(osm_ids)} / {len(train_blocks)} train blocks (+{len(osm_only_ids)} new beyond personal!)")
        print(f"  Combined GPX coverage:        {len(both_ids)} / {len(train_blocks)} train blocks")
        print(f"  Currently labeled:            {len(both_ids & labeled_ids)} | unlabeled with GPX: {len(both_ids - labeled_ids)}")

        # Top unlabeled train blocks covered ONLY by public OSM >=2019 (1400-1850 m belt >= 40%)
        # [RU] Топ пустых train-блоков, покрытых ТОЛЬКО открытыми OSM >=2019 (где пояс 1400-1850 >= 40%)
        osm_only_empty = []
        for _, b in train_blocks[train_blocks["block_id"].isin(osm_only_ids - labeled_ids)].iterrows():
            geom = b.geometry
            bid = int(b["block_id"])
            dem_arr, _ = mask(src_dem, [geom], crop=True, nodata=np.nan)
            esa_arr, _ = mask(src_esa, [geom], crop=True, nodata=np.nan)
            h = dem_arr[0]
            valid = np.isfinite(h) & (h > 0)
            belt = valid & (h >= 1400.0) & (h <= 1850.0)
            belt_pct = float(belt.sum() / max(valid.sum(), 1) * 100.0)
            if belt_pct < 35.0:
                continue
            tree_pct = float(np.nanmean(esa_arr[0][belt]) * 100.0) if belt.any() else 0.0
            grass_pct = float(np.nanmean(esa_arr[2][belt]) * 100.0) if belt.any() else 0.0
            clip_osm = osm_gdf.clip(geom)
            osm_km = float(clip_osm.geometry.length.sum() / 1000.0) if not clip_osm.empty else 0.0
            ot_in = [s["seg_id"] for s in offtrail_summary if bid in s["train_blocks"]]
            c = geom.centroid
            dists = peaks.geometry.distance(c)
            p_i = dists.idxmin()
            near_pk = f"{peaks.loc[p_i, 'name']} ({dists.loc[p_i]/1000:.1f} km)"
            osm_only_empty.append(
                {
                    "block_id": bid,
                    "macroslope": str(b["macroslope"]),
                    "belt_pct": round(belt_pct, 1),
                    "h_min": int(round(float(np.nanmin(h[valid])))),
                    "h_max": int(round(float(np.nanmax(h[valid])))),
                    "tree_pct": round(tree_pct, 1),
                    "grass_pct": round(grass_pct, 1),
                    "osm_gpx_km": round(osm_km, 2),
                    "offtrail_ids": ot_in,
                    "near_peak": near_pk,
                }
            )
        osm_only_empty.sort(key=lambda r: (-len(r["offtrail_ids"]), -r["belt_pct"], -r["osm_gpx_km"]))

        print(f"\n=== EXTRA UNLABELED TRAIN BLOCKS WITH PUBLIC OSM >=2019 (belt >=35%, not hiked personally: {len(osm_only_empty)}) ===")
        for r in osm_only_empty[:12]:
            ot_s = f" | off-trail={r['offtrail_ids']}" if r["offtrail_ids"] else ""
            print(
                f"  block={r['block_id']:3d} ({r['macroslope']:5s}) | belt 1400-1850={r['belt_pct']:4.1f}% (h={r['h_min']}..{r['h_max']}m) | "
                f"ESA T/G={r['tree_pct']:4.1f}/{r['grass_pct']:4.1f}% | OSM GPX={r['osm_gpx_km']:5.2f} km | {r['near_peak']}{ot_s}"
            )

        summary_path = CURATED_DIR / "gpx_labeling_coverage.json"
        summary_path.write_text(
            json.dumps(
                {
                    "personal_tracks": len(tracks_gdf),
                    "personal_hike_km": round(float(tracks_gdf["hike_km"].sum()), 2),
                    "osm_2019plus_tracks": len(osm_gdf),
                    "osm_2019plus_hike_km": round(float(osm_gdf["hike_km"].sum()), 2),
                    "train_blocks_personal_summer": sorted(pers_ids),
                    "train_blocks_osm_2019plus": sorted(osm_ids),
                    "train_blocks_combined": sorted(both_ids),
                    "offtrail_segments_blocks": offtrail_summary,
                    "osm_only_empty_priority": osm_only_empty,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\n[OK] Updated summary saved: {summary_path}")


if __name__ == "__main__":
    main()
