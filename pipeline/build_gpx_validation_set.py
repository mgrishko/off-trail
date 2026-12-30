"""Build a clean validation set of summer subalpine off-trail GPX segments (SPEC_v3.md §7.2).

Combines:
  1) Personal verified GPX tracks from `data/raw/gpx/*.gpx` (recorded in `personal_24_manifest.json`);
  2) Public OpenStreetMap GPS traces from `data/raw/gpx/osm_public/*.gpx` (`fetch_osm_gpx.py`),
     stitching track fragments by `<url>` across 5,000-point pages and the west/east tile seam.

Fixed protocol criteria (no threshold tuning, SPEC_v3.md §0, §1, §7.2):
  - OSM trail & access-road buffer: 30 m (`trails.gpkg` + `roads.gpkg`).
  - Continuous off-trail segment length: >= 300 m.
  - ML domain: 100% inside the Chornohora EPSG:32635 grid and subalpine belt (`h_DEM >= 1200 m`).
  - Recency: recording year >= `--min-year` (default 2019; optional 2016).
  - Seasonality: strictly summer/snow-free season (May-October; valid timestamps required).
  - Pedestrian integrity: split on gap > 120 s, step > 60 m, or speed > 12.6 km/h (3.5 m/s);
    reject sparse tracks (median step > 35 m) and GPS drift clouds (net displacement < 200 m
    or tortuosity L/D > 4.0); out-and-back loops are split at the farthest turnaround point.
  - Spatial deduplication of overlapping tracks.

All outputs are saved strictly in `data/raw/gpx/curated/` (gitignored).

[RU]
Сборка чистого валидационного набора летних субальпийских off-trail GPX-сегментов (SPEC_v3.md §7.2).

Объединяет:
  1) Личные верифицированные GPX-треки из data/raw/gpx/*.gpx (фиксируется personal_24_manifest.json);
  2) Публичные GPS-треки OpenStreetMap из data/raw/gpx/osm_public/*.gpx (fetch_osm_gpx.py),
     со сшивкой фрагментов одного трека (по <url>) через границы 5000-точечных страниц
     и стык тайлов west/east.

Строгие зафиксированные критерии (без подгонки порогов, SPEC_v3.md §0, §1, §7.2):
  - Буфер троп и подъездных дорог OSM: 30 м (trails.gpkg + roads.gpkg).
  - Длина непрерывного off-trail сегмента: >= 300 м.
  - Домен ML: 100% внутри рабочей сетки Черногоры EPSG:32635 и субальпики h_DEM >= 1200 м.
  - Актуальность: год записи >= --min-year (по умолчанию 2019; опционально 2016).
  - Сезонность: строго летний/бесснежный сезон (май–октябрь, требуются валидные метки времени).
  - Пешеходная целостность: разрыв по паузе > 120 с, шагу > 60 м или скорости > 12.6 км/ч (3.5 м/с);
    отбрасываются разреженные треки (медианный шаг > 35 м) и «облака дрейфа» (прямое смещение < 200 м
    или извилистость L/D > 4.0); петли туда-обратно делятся в дальней точке разворота.
  - Пространственная дедупликация совпадающих треков.

Все результаты сохраняются строго в data/raw/gpx/curated/ (под .gitignore).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import shapely
from pyproj import Transformer
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_GPX_DIR = PROJECT_ROOT / "data" / "raw" / "gpx"
OSM_GPX_DIR = RAW_GPX_DIR / "osm_public"
CURATED_DIR = RAW_GPX_DIR / "curated"
OSM_DIR = PROJECT_ROOT / "data" / "raw" / "osm"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
QGIS_DIR = PROJECT_ROOT / "data" / "qgis"

# Fixed protocol constants (SPEC_v3.md §0, §1, §7.2)
# [RU] Зафиксированные константы протокола (SPEC_v3.md §0, §1, §7.2)
TRAIL_BUFFER_M = 30.0
MIN_OFFTRAIL_SEG_M = 300.0
SUBALPINE_MIN_M = 1200.0
SUMMER_MONTHS = {5, 6, 7, 8, 9, 10}
MAX_GAP_S = 120.0
MAX_STEP_M = 60.0
# 12.6 km/h — filters out vehicle transfers and bike/ATV tracks
# [RU] 12.6 км/ч — отсекает авто-трансферы и вело/квадро
MAX_PEDESTRIAN_MPS = 3.5
MAX_MEDIAN_STEP_M = 35.0
MIN_NET_DISP_M = 200.0
MAX_TORTUOSITY = 4.0


def parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.strip().replace("Z", "+00:00"))
    except ValueError:
        return None


def iter_gpx_trksegs(gpx_path: Path):
    """Yield (trk_name, trk_url, trk_type, pts) for each <trkseg> in a GPX file.

    [RU] Итерирует по (trk_name, trk_url, trk_type, pts) для каждого <trkseg> в GPX-файле.
    """
    try:
        root = ET.parse(gpx_path).getroot()
    except ET.ParseError:
        return
    ns_uri = root.tag.split("}")[0].strip("{") if "}" in root.tag else ""
    pre = f"{{{ns_uri}}}" if ns_uri else ""

    for trk_idx, trk in enumerate(root.findall(f".//{pre}trk")):
        name_el = trk.find(f"{pre}name")
        url_el = trk.find(f"{pre}url")
        type_el = trk.find(f"{pre}type")
        trk_name = (name_el.text or "").strip() if name_el is not None else gpx_path.name
        trk_url = (url_el.text or "").strip() if url_el is not None else ""
        trk_type = (type_el.text or "").strip() if type_el is not None else ""

        for seg_idx, seg in enumerate(trk.findall(f"{pre}trkseg")):
            pts = []
            for pt in seg.findall(f"{pre}trkpt"):
                try:
                    lat = float(pt.attrib["lat"])
                    lon = float(pt.attrib["lon"])
                except (KeyError, ValueError):
                    continue
                if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0) or (lat == 0.0 and lon == 0.0):
                    continue
                ele_el = pt.find(f"{pre}ele")
                tim_el = pt.find(f"{pre}time")
                ele = float(ele_el.text) if (ele_el is not None and ele_el.text) else np.nan
                t_dt = parse_iso(tim_el.text) if (tim_el is not None and tim_el.text) else None
                pts.append((lat, lon, ele, t_dt))
            if len(pts) >= 5:
                yield f"{trk_name}#t{trk_idx}s{seg_idx}", trk_url, trk_type or "unknown", pts


def split_pedestrian_runs(
    xs: np.ndarray, ys: np.ndarray, ts: list[datetime | None]
) -> list[tuple[int, int]]:
    """Split a point sequence into continuous pedestrian runs free of pauses and vehicle tails.

    [RU] Разбивает последовательность точек на непрерывные пешеходные участки без пауз и авто-хвостов.
    """
    n = len(xs)
    if n < 5 or any(t is None for t in ts):
        return []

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

    good_edge = (
        (dt > 0.0)
        & (dt <= MAX_GAP_S)
        & (step <= MAX_STEP_M)
        & (speed <= MAX_PEDESTRIAN_MPS * 1.4)
        & (win_speed <= MAX_PEDESTRIAN_MPS)
    )

    runs: list[tuple[int, int]] = []
    i = 0
    while i < n - 1:
        if not good_edge[i]:
            i += 1
            continue
        j = i
        while j + 1 < n - 1 and good_edge[j + 1]:
            j += 1
        if (j + 1) - i >= 5:
            runs.append((i, j + 1))
        i = j + 1
    return runs


def maybe_split_loop(
    xs: np.ndarray, ys: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """Split an out-and-back loop (net < 150 m, radius >= 250 m) at its farthest turnaround point.

    [RU] Если off-trail сегмент — петля туда-обратно (net < 150 м, radius >= 250 м), делит в дальней точке.
    """
    net = float(np.hypot(xs[-1] - xs[0], ys[-1] - ys[0]))
    if net >= 150.0:
        return [(xs, ys, "one_way")]
    dists = np.hypot(xs - xs[0], ys - ys[0])
    far_idx = int(np.argmax(dists))
    if float(dists[far_idx]) < 250.0 or far_idx < 3 or far_idx > len(xs) - 4:
        return [(xs, ys, "loop_short")]
    return [
        (xs[: far_idx + 1], ys[: far_idx + 1], "loop_out"),
        (xs[far_idx:], ys[far_idx:], "loop_back"),
    ]


def is_duplicate_segment(seg_a: dict, seg_b: dict) -> bool:
    """Check whether two segments share the same spatial corridor (forward or reversed).

    [RU] Проверяет, совпадает ли пространственный коридор двух сегментов
    (прямо или в обратном направлении).
    """
    la: LineString = seg_a["geom"]
    lb: LineString = seg_b["geom"]
    a0, a1 = Point(la.coords[0]), Point(la.coords[-1])
    b0, b1 = Point(lb.coords[0]), Point(lb.coords[-1])
    same_dir = a0.distance(b0) < 80.0 and a1.distance(b1) < 80.0
    rev_dir = a0.distance(b1) < 80.0 and a1.distance(b0) < 80.0
    if not (same_dir or rev_dir):
        inter_len = la.intersection(lb.buffer(35.0)).length
        min_len = min(la.length, lb.length)
        if min_len > 0 and (inter_len / min_len) >= 0.85 and seg_a["date"] == seg_b["date"]:
            return True
        return False
    sample_pts = [la.interpolate(f, normalized=True) for f in np.linspace(0.0, 1.0, 11)]
    med_d = float(np.median([lb.distance(p) for p in sample_pts]))
    return med_d < 40.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Build off-trail GPX validation dataset (SPEC_v3.md §7.2)")
    parser.add_argument("--min-year", type=int, default=2019, help="Minimum track recording year (default: 2019)")
    args = parser.parse_args()
    min_year = args.min_year

    CURATED_DIR.mkdir(parents=True, exist_ok=True)

    with rasterio.open(PROC_DIR / "chornohora_fabdem_30m.tif") as src:
        dem = src.read(1).astype(np.float32)
        transform = src.transform
        bounds = src.bounds
        rows, cols = dem.shape

    osm_geoms = []
    for name in ("trails.gpkg", "roads.gpkg"):
        p = OSM_DIR / name
        if p.exists():
            g = gpd.read_file(p).to_crs("EPSG:32635")
            g = g[g.geometry.notna() & (~g.geometry.is_empty)]
            osm_geoms.extend(g.geometry.tolist())
    osm_buf = unary_union(osm_geoms).buffer(TRAIL_BUFFER_M)

    peaks = gpd.read_file(QGIS_DIR / "landmarks_peaks.gpkg").to_crs("EPSG:32635")
    blocks = gpd.read_file(QGIS_DIR / "spatial_blocks_2km.gpkg").to_crs("EPSG:32635")
    test_union = unary_union(blocks[blocks["split"] == "test"].geometry)

    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32635", always_xy=True)

    stats = {
        "min_year": min_year,
        "personal_files": 0,
        "osm_pages": 0,
        "stitched_osm_traces": 0,
        "raw_tracks_checked": 0,
        "skipped_no_time": 0,
        "skipped_old_year": 0,
        "skipped_winter": 0,
        "pedestrian_runs": 0,
        "candidates_ge_300m": 0,
        "rejected_sparse": 0,
        "rejected_drift_or_loop": 0,
        "deduplicated_dropped": 0,
        "final_segments": 0,
    }

    personal_manifest = []
    candidates = []

    def evaluate_track(
        source: str,
        file_name: str,
        seg_label: str,
        trk_url: str,
        trk_type: str,
        pts: list[tuple[float, float, float, datetime | None]],
        file_meta: dict | None = None,
    ) -> None:
        stats["raw_tracks_checked"] += 1
        lats = np.array([p[0] for p in pts], dtype=np.float64)
        lons = np.array([p[1] for p in pts], dtype=np.float64)
        ts = [p[3] for p in pts]
        xs, ys = transformer.transform(lons, lats)
        xs = np.asarray(xs, dtype=np.float64)
        ys = np.asarray(ys, dtype=np.float64)

        raw_km = float(np.hypot(np.diff(xs), np.diff(ys)).sum() / 1000.0)
        if file_meta is not None:
            file_meta["raw_points"] += len(pts)
            file_meta["raw_km"] = round(file_meta["raw_km"] + raw_km, 2)
            file_meta["trk_type"] = trk_type

        if any(t is None for t in ts):
            stats["skipped_no_time"] += 1
            return

        # Determine recording year and season from the median trackpoint
        # [RU] Год и сезон определяем по медианной точке
        mid_t = ts[len(ts) // 2]
        date_str = mid_t.strftime("%Y-%m-%d")
        is_summer = mid_t.month in SUMMER_MONTHS
        if file_meta is not None:
            file_meta["date"] = date_str
            file_meta["season"] = "summer" if is_summer else "winter"

        runs = split_pedestrian_runs(xs, ys, ts)
        ped_km = sum(
            float(np.hypot(np.diff(xs[r0 : r1 + 1]), np.diff(ys[r0 : r1 + 1])).sum() / 1000.0)
            for r0, r1 in runs
        )
        if file_meta is not None:
            file_meta["pedestrian_km"] = round(file_meta["pedestrian_km"] + ped_km, 2)
            file_meta["trimmed_vehicle_km"] = round(max(0.0, file_meta["raw_km"] - file_meta["pedestrian_km"]), 2)

        if mid_t.year < min_year:
            stats["skipped_old_year"] += 1
            return

        if not is_summer:
            stats["skipped_winter"] += 1
            return

        stats["pedestrian_runs"] += len(runs)

        in_grid = (xs >= bounds.left) & (xs <= bounds.right) & (ys >= bounds.bottom) & (ys <= bounds.top)
        if not in_grid.any():
            return

        col_idx = np.floor((xs - transform.c) / transform.a).astype(int)
        row_idx = np.floor((ys - transform.f) / transform.e).astype(int)
        valid_rc = in_grid & (row_idx >= 0) & (row_idx < rows) & (col_idx >= 0) & (col_idx < cols)
        h_dem = np.full(len(pts), np.nan, dtype=np.float32)
        h_dem[valid_rc] = dem[row_idx[valid_rc], col_idx[valid_rc]]
        in_subalpine = valid_rc & (h_dem >= SUBALPINE_MIN_M)
        if not in_subalpine.any():
            return

        is_off = np.zeros(len(pts), dtype=bool)
        sub_idx = np.where(in_subalpine)[0]
        is_off[sub_idx] = ~shapely.contains_xy(osm_buf, xs[sub_idx], ys[sub_idx])

        for r0, r1 in runs:
            i = r0
            while i <= r1:
                if not is_off[i]:
                    i += 1
                    continue
                j = i
                while j + 1 <= r1 and is_off[j + 1]:
                    j += 1
                if j > i:
                    seg_xs = xs[i : j + 1]
                    seg_ys = ys[i : j + 1]
                    seg_len = float(np.hypot(np.diff(seg_xs), np.diff(seg_ys)).sum())
                    if seg_len >= MIN_OFFTRAIL_SEG_M:
                        stats["candidates_ge_300m"] += 1
                        seg_date = ts[i].strftime("%Y-%m-%d")
                        if ts[i].year < min_year or ts[i].month not in SUMMER_MONTHS:
                            i = j + 1
                            continue
                        for sub_xs, sub_ys, leg_kind in maybe_split_loop(seg_xs, seg_ys):
                            steps = np.hypot(np.diff(sub_xs), np.diff(sub_ys))
                            length_m = float(steps.sum())
                            if length_m < MIN_OFFTRAIL_SEG_M:
                                continue
                            med_step = float(np.median(steps))
                            if med_step > MAX_MEDIAN_STEP_M:
                                stats["rejected_sparse"] += 1
                                continue
                            net_disp = float(np.hypot(sub_xs[-1] - sub_xs[0], sub_ys[-1] - sub_ys[0]))
                            tort = length_m / max(net_disp, 1e-6)
                            if net_disp < MIN_NET_DISP_M or tort > MAX_TORTUOSITY:
                                stats["rejected_drift_or_loop"] += 1
                                continue

                            line = LineString(zip(sub_xs, sub_ys))
                            mid_pt = line.interpolate(0.5, normalized=True)
                            dists = peaks.geometry.distance(mid_pt)
                            p_idx = dists.idxmin()
                            near_peak = f"{peaks.loc[p_idx, 'name']} ({dists.loc[p_idx] / 1000:.1f} km)"

                            c_i = np.clip(np.floor((sub_xs - transform.c) / transform.a).astype(int), 0, cols - 1)
                            r_i = np.clip(np.floor((sub_ys - transform.f) / transform.e).astype(int), 0, rows - 1)
                            hs = dem[r_i, c_i]

                            candidates.append(
                                {
                                    "source": source,
                                    "file": file_name,
                                    "trk_label": seg_label,
                                    "trk_url": trk_url,
                                    "date": seg_date,
                                    "leg_kind": leg_kind,
                                    "n_pts": int(len(sub_xs)),
                                    "length_m": round(length_m, 1),
                                    "net_disp_m": round(net_disp, 1),
                                    "tortuosity": round(tort, 2),
                                    "median_step_m": round(med_step, 1),
                                    "ele_min_m": round(float(np.nanmin(hs)), 0),
                                    "ele_max_m": round(float(np.nanmax(hs)), 0),
                                    "near_peak": near_peak,
                                    "touches_test": bool(line.intersects(test_union)),
                                    "geom": line,
                                }
                            )
                            if file_meta is not None:
                                file_meta["offtrail_segments"] += 1
                i = j + 1

    # 1. Personal 24 GPX tracks
    # [RU] 1. Личные 24 GPX-трека
    for p in sorted(RAW_GPX_DIR.glob("*.gpx")):
        stats["personal_files"] += 1
        file_meta = {
            "filename": p.name,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "bytes": p.stat().st_size,
            "raw_points": 0,
            "raw_km": 0.0,
            "pedestrian_km": 0.0,
            "trimmed_vehicle_km": 0.0,
            "date": "",
            "season": "",
            "trk_type": "",
            "offtrail_segments": 0,
        }
        for seg_label, trk_url, trk_type, pts in iter_gpx_trksegs(p):
            evaluate_track("personal", p.name, seg_label, trk_url, trk_type, pts, file_meta=file_meta)
        personal_manifest.append(file_meta)

    # 2. Public OSM GPX: stitch track fragments by trk_url across pages and west/east tiles
    # [RU] 2. Публичные OSM GPX: сшиваем фрагменты одного трека по trk_url через страницы и тайлы west/east
    osm_by_url: dict[str, dict] = {}
    osm_anonymous: list[tuple[str, str, str, list]] = []
    if OSM_GPX_DIR.exists():
        for p in sorted(OSM_GPX_DIR.glob("*.gpx")):
            stats["osm_pages"] += 1
            for seg_label, trk_url, trk_type, pts in iter_gpx_trksegs(p):
                if trk_url:
                    rec = osm_by_url.setdefault(
                        trk_url,
                        {"file": p.name, "label": seg_label.split("#")[0], "type": trk_type, "pts": []},
                    )
                    rec["pts"].extend(pts)
                else:
                    osm_anonymous.append((p.name, seg_label, trk_type, pts))

    stats["stitched_osm_traces"] = len(osm_by_url) + len(osm_anonymous)

    for trk_url, rec in osm_by_url.items():
        pts_timed = [pt for pt in rec["pts"] if pt[3] is not None]
        if len(pts_timed) < 5:
            stats["skipped_no_time"] += 1
            continue
        # Sort by timestamp and drop duplicate points along the tile seam
        # [RU] Сортируем по времени и удаляем дубликаты точек на стыке тайлов
        pts_timed.sort(key=lambda pt: pt[3].timestamp())
        dedup_pts = [pts_timed[0]]
        for pt in pts_timed[1:]:
            if pt[3] != dedup_pts[-1][3] or pt[0] != dedup_pts[-1][0] or pt[1] != dedup_pts[-1][1]:
                dedup_pts.append(pt)
        evaluate_track("osm_public", rec["file"], rec["label"], trk_url, rec["type"], dedup_pts)

    for fname, seg_label, trk_type, pts in osm_anonymous:
        evaluate_track("osm_public", fname, seg_label, "", trk_type, pts)

    # Deduplication: prefer personal > osm_public, then longer/denser tracks
    # [RU] Дедупликация: приоритет personal > osm_public, затем более длинный/плотный трек
    candidates.sort(key=lambda c: (0 if c["source"] == "personal" else 1, -c["length_m"], -c["n_pts"]))
    final_segs = []
    for cand in candidates:
        if any(is_duplicate_segment(cand, kept) for kept in final_segs):
            stats["deduplicated_dropped"] += 1
            continue
        final_segs.append(cand)

    for idx, seg in enumerate(final_segs, 1):
        seg["seg_id"] = f"OT_{idx:03d}"

    stats["final_segments"] = len(final_segs)

    manifest_path = CURATED_DIR / "personal_24_manifest.json"
    manifest_path.write_text(json.dumps(personal_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    gpkg_path = CURATED_DIR / "offtrail_segments_v1.gpkg"
    json_path = CURATED_DIR / "offtrail_segments_v1.json"

    if final_segs:
        gdf = gpd.GeoDataFrame(
            [{k: v for k, v in s.items() if k != "geom"} for s in final_segs],
            geometry=[s["geom"] for s in final_segs],
            crs="EPSG:32635",
        )
        gdf.to_file(gpkg_path, driver="GPKG")

    report = {
        "protocol": {
            "min_year": min_year,
            "trail_buffer_m": TRAIL_BUFFER_M,
            "min_offtrail_seg_m": MIN_OFFTRAIL_SEG_M,
            "subalpine_min_m": SUBALPINE_MIN_M,
            "summer_months": sorted(SUMMER_MONTHS),
            "max_pedestrian_mps": MAX_PEDESTRIAN_MPS,
            "min_net_disp_m": MIN_NET_DISP_M,
            "max_tortuosity": MAX_TORTUOSITY,
        },
        "funnel": stats,
        "segments": [{k: v for k, v in s.items() if k != "geom"} for s in final_segs],
    }
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"=== OFF-TRAIL GPX FILTERING FUNNEL (min_year >= {min_year}, SPEC_v3.md §7.2) ===")
    for k, v in stats.items():
        print(f"  {k:24s}: {v}")

    total_km = sum(s["length_m"] for s in final_segs) / 1000.0
    n_test = sum(1 for s in final_segs if s["touches_test"])
    n_pers = sum(1 for s in final_segs if s["source"] == "personal")
    n_osm = sum(1 for s in final_segs if s["source"] == "osm_public")
    print(f"\n=== FINAL CLEAN SUMMER SUBALPINE OFF-TRAIL SEGMENTS (>= 300 m, >={min_year}): {len(final_segs)} ===")
    print(f"  Total: {total_km:.2f} km | personal={n_pers}, osm_public={n_osm} | intersect test blocks: {n_test}/{len(final_segs)}")
    for s in final_segs:
        print(
            f"  {s['seg_id']} | {s['source']:10s} | {s['date']} | {s['length_m']:6.0f} m (net {s['net_disp_m']:5.0f} m, {s['leg_kind']:9s}) | "
            f"{s['ele_min_m']:.0f}..{s['ele_max_m']:.0f} m | test={str(s['touches_test']):5s} | {s['near_peak']} | {s['trk_label'][:38]}"
        )


if __name__ == "__main__":
    main()
