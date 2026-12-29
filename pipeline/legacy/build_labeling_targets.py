"""Генерация научно чистых целевых ориентиров разметки QGIS (без утечек ML/S2/ESA/test).

Использует ТОЛЬКО:
  - data/qgis/spatial_blocks_2km.gpkg (строго split == 'train')
  - data/qgis/train_polygons_pilot.gpkg
  - data/qgis/landmarks_peaks.gpkg
  - data/processed/chornohora_fabdem_30m.tif
  - data/processed/fabdem_derivatives.npz (slope_deg, aspect_cos)
  - data/raw/gpx/curated/gpx_labeling_coverage.json
  - data/raw/gpx/curated/personal_24_tracks.gpkg (season == 'summer')
  - data/raw/gpx/curated/osm_public_2019plus_tracks.gpkg

НЕ читает и НЕ использует: p_zherep_pilot.tif, unc_ens_pilot.tif, Sentinel-2,
chornohora_esa_frac_30m.tif, test_cells_blind_150.gpkg, test_cells_strata_key.csv.

Выходные файлы:
  - data/qgis/todo_train_blocks_priority.gpkg (24 приоритетных train-блока)
  - data/qgis/todo_labeling_pins.gpkg         (55 пронумерованных точек: 15 HN + 40 ZH)
  - data/qgis/labeling_targets_overview.png   (обзорная карта)
  - копия PNG в директорию артефактов текущего чата
"""

from __future__ import annotations

import json
import os
import shutil
from collections import Counter
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource
from osgeo import gdal, ogr, osr
from scipy.ndimage import uniform_filter
from shapely import wkb
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

gdal.UseExceptions()
ogr.UseExceptions()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
QGIS_DIR = PROJECT_ROOT / "data" / "qgis"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
GPX_DIR = PROJECT_ROOT / "data" / "raw" / "gpx" / "curated"

OUT_BLOCKS_GPKG = QGIS_DIR / "todo_train_blocks_priority.gpkg"
OUT_PINS_GPKG = QGIS_DIR / "todo_labeling_pins.gpkg"
OUT_PNG = QGIS_DIR / "labeling_targets_overview.png"
ARTIFACT_PNG: Path | None = Path(os.environ["ARTIFACT_PNG_OUT"]) if os.environ.get("ARTIFACT_PNG_OUT") else None

TARGET_EPSG = 32635

# Явно разрешённые входы (защита от утечек)
BLOCKS_PATH = QGIS_DIR / "spatial_blocks_2km.gpkg"
POLYS_PATH = QGIS_DIR / "train_polygons_pilot.gpkg"
PEAKS_PATH = QGIS_DIR / "landmarks_peaks.gpkg"
DEM_PATH = PROC_DIR / "chornohora_fabdem_30m.tif"
DERIVS_PATH = PROC_DIR / "fabdem_derivatives.npz"
GPX_COV_PATH = GPX_DIR / "gpx_labeling_coverage.json"
PERS_GPX_PATH = GPX_DIR / "personal_24_tracks.gpkg"
OSM_GPX_PATH = GPX_DIR / "osm_public_2019plus_tracks.gpkg"

KEY_PEAKS = {
    "Говерла",
    "Петрос",
    "Ребра",
    "Шпиці",
    "Гутин Томнатик",
    "Піп Іван Чорногірський",
    "Брескул",
    "Пожижевська",
    "Туркул",
    "Дземброня",
    "Смотрич",
}

# Фиксированные квоты ZH по приоритетным блокам (итого ровно 40)
P1_IDS = [47, 65, 35, 74, 48, 32]
P2_IDS = [19, 31, 94, 22, 29, 10, 27, 85, 64]
P3_IDS = [67, 78, 46, 43]
P4_IDS = [34, 81, 95, 79, 49]

ZH_QUOTAS: dict[int, int] = {
    # P1 (15)
    47: 3, 65: 3, 35: 3, 74: 2, 48: 2, 32: 2,
    # P2 (14)
    19: 2, 31: 2, 94: 2, 22: 2, 29: 2, 10: 1, 27: 1, 85: 1, 64: 1,
    # P3 (6)
    67: 2, 78: 2, 46: 1, 43: 1,
    # P4 (5)
    34: 1, 81: 1, 95: 1, 79: 1, 49: 1,
}


def read_ogr_features(path: Path) -> list[dict]:
    ds = ogr.Open(str(path), 0)
    if ds is None:
        raise RuntimeError(f"Не удалось открыть {path}")
    lyr = ds.GetLayer(0)
    feats = []
    for f in lyr:
        props = {f.GetFieldDefnRef(i).GetName(): f.GetField(i) for i in range(f.GetFieldCount())}
        g = f.GetGeometryRef()
        props["geom"] = wkb.loads(bytes(g.ExportToWkb())) if g is not None else None
        feats.append(props)
    ds = None
    return feats


def rc_to_xy(rows: np.ndarray, cols: np.ndarray, gt: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
    xs = gt[0] + (cols + 0.5) * gt[1]
    ys = gt[3] + (rows + 0.5) * gt[5]
    return xs, ys


def make_srs() -> osr.SpatialReference:
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(TARGET_EPSG)
    return srs


def write_gpkg(path: Path, layer_name: str, geom_type: int, field_defs: list[tuple[str, int, int | None]], rows: list[dict]) -> None:
    if path.exists():
        path.unlink()
    drv = ogr.GetDriverByName("GPKG")
    ds = drv.CreateDataSource(str(path))
    if ds is None:
        raise RuntimeError(f"Не удалось создать {path}")
    srs = make_srs()
    lyr = ds.CreateLayer(layer_name, srs=srs, geom_type=geom_type)
    for fname, ftype, width in field_defs:
        fd = ogr.FieldDefn(fname, ftype)
        if width is not None:
            fd.SetWidth(width)
        lyr.CreateField(fd)
    defn = lyr.GetLayerDefn()
    for row in rows:
        feat = ogr.Feature(defn)
        for fname, _, _ in field_defs:
            val = row[fname]
            if val is not None:
                feat.SetField(fname, val)
        og = ogr.CreateGeometryFromWkb(row["geom"].wkb)
        feat.SetGeometry(og)
        lyr.CreateFeature(feat)
        feat = None
    ds.FlushCache()
    ds = None


def dist_to_union(pt: Point, geom_union) -> float:
    if geom_union is None or geom_union.is_empty:
        return float("inf")
    return float(pt.distance(geom_union))


def collect_block_candidates(
    block: dict,
    dem: np.ndarray,
    slope: np.ndarray,
    asp_cos: np.ndarray,
    cond_mask: np.ndarray,
    gt: tuple[float, ...],
    test_union_buf90,
    existing_union,
    pers_union,
    osm_union,
    other_pins: list[Point],
    min_dist_same: float = 0.0,
    same_group_pts: list[Point] | None = None,
    min_dist_other: float = 0.0,
) -> list[dict]:
    r0, r1, c0, c1 = int(block["r0"]), int(block["r1"]), int(block["c0"]), int(block["c1"])
    r_lo, r_hi = r0 + 3, r1 - 3
    c_lo, c_hi = c0 + 3, c1 - 3
    if r_hi <= r_lo or c_hi <= c_lo:
        return []
    sub_mask = cond_mask[r_lo:r_hi, c_lo:c_hi]
    rr, cc = np.nonzero(sub_mask)
    if len(rr) == 0:
        return []
    rr = rr + r_lo
    cc = cc + c_lo
    xs, ys = rc_to_xy(rr, cc, gt)

    # Ограничиваем число дорогостоящих проверок shapely на очень плотных блоках (равномерный шаг)
    if len(rr) > 400:
        step = max(1, len(rr) // 400)
        rr = rr[::step]
        cc = cc[::step]
        xs = xs[::step]
        ys = ys[::step]

    bg = block["geom"]
    has_pers_union = pers_union is not None and not pers_union.is_empty
    has_osm_union = osm_union is not None and not osm_union.is_empty
    cands = []
    for r, c, x, y in zip(rr, cc, xs, ys):
        pt = Point(float(x), float(y))
        if not pt.within(bg):
            continue
        if test_union_buf90.contains(pt):
            continue
        if existing_union is not None and not existing_union.is_empty:
            if pt.distance(existing_union) < 150.0:
                continue
        if min_dist_other > 0.0 and other_pins:
            if any(pt.distance(op) < min_dist_other for op in other_pins):
                continue
        if min_dist_same > 0.0 and same_group_pts:
            if any(pt.distance(sp) < min_dist_same for sp in same_group_pts):
                continue

        d_pers = float(pt.distance(pers_union)) if has_pers_union else float("inf")
        d_osm = float(pt.distance(osm_union)) if has_osm_union else float("inf")
        d_best = min(d_pers, d_osm)

        if d_pers <= 600.0:
            gpx_near = "personal"
            gpx_pen = abs(d_pers - 250.0)
        elif d_osm <= 600.0:
            gpx_near = "osm"
            gpx_pen = 400.0 + abs(d_osm - 250.0)
        else:
            gpx_near = "none"
            gpx_pen = 1200.0 + (min(d_best, 5000.0) * 0.2 if np.isfinite(d_best) else 1000.0)

        cands.append(
            {
                "r": int(r),
                "c": int(c),
                "x": float(x),
                "y": float(y),
                "pt": pt,
                "elev_m": int(round(float(dem[r, c]))),
                "slope_deg": float(slope[r, c]),
                "aspect_cos": float(asp_cos[r, c]),
                "aspect_ns": "N" if float(asp_cos[r, c]) >= 0.0 else "S",
                "gpx_near": gpx_near,
                "gpx_pen": gpx_pen,
                "d_pers": d_pers,
                "d_osm": d_osm,
            }
        )
    return cands


def build_priority_blocks(
    train_blocks: list[dict],
    polys: list[dict],
    peaks: list[dict],
    dem: np.ndarray,
    pers_ids: set[int],
    osm_ids: set[int],
) -> tuple[list[dict], dict[int, dict]]:
    by_id: dict[int, dict] = {}
    for b in train_blocks:
        bid = int(b["block_id"])
        r0, r1, c0, c1 = int(b["r0"]), int(b["r1"]), int(b["c0"]), int(b["c1"])
        h = dem[r0:r1, c0:c1]
        bg = b["geom"]
        done_pm = 0
        done_neg = 0
        for p in polys:
            if p["geom"].centroid.within(bg):
                if p.get("subtype") == "pinus_mugo":
                    done_pm += 1
                elif p.get("class_id") == 0:
                    done_neg += 1
        c = bg.centroid
        pk = min(peaks, key=lambda item: item["geom"].distance(c))["name"]
        px_1500_1800 = int(((h >= 1500.0) & (h <= 1800.0)).sum())
        has_pers = bid in pers_ids
        has_osm = bid in osm_ids
        if has_pers:
            gpx_tag = "personal"
        elif has_osm:
            gpx_tag = "osm"
        else:
            gpx_tag = "none"

        info = {
            **b,
            "block_id": bid,
            "macroslope": str(b["macroslope"]),
            "near_peak": str(pk),
            "done_pm": done_pm,
            "done_neg": done_neg,
            "px_1500_1800": px_1500_1800,
            "h_min": int(round(float(np.min(h)))),
            "h_max": int(round(float(np.max(h)))),
            "has_pers": has_pers,
            "has_osm": has_osm,
            "gpx_tag": gpx_tag,
        }
        by_id[bid] = info

    priority_rows: list[dict] = []
    # Проверяем точное соответствие ожидаемым группам из плана
    specs = [
        ("P1_personal_gpx", P1_IDS, "Пустой блок + твой летний GPX"),
        ("P2_osm_gpx", P2_IDS, "Пустой блок + открытый OSM GPX (>=2019)"),
        ("P3_empty_subalpine", P3_IDS, "Крупный пустой субальпийский блок"),
        ("P4_low_count", P4_IDS, "Уже есть 1 полигон жерепа — добрать ещё 1"),
    ]
    for prio, ids, base_hint in specs:
        for bid in ids:
            b = by_id[bid]
            assert b["split"] == "train", f"Блок {bid} не в train!"
            if prio == "P1_personal_gpx":
                assert b["done_pm"] == 0 and b["has_pers"] and b["px_1500_1800"] >= 500, (bid, b["done_pm"], b["has_pers"], b["px_1500_1800"])
            elif prio == "P2_osm_gpx":
                assert b["done_pm"] == 0 and b["has_osm"] and b["px_1500_1800"] >= 400, (bid, b["done_pm"], b["has_osm"], b["px_1500_1800"])
            elif prio == "P3_empty_subalpine":
                assert b["done_pm"] == 0 and b["px_1500_1800"] >= 300, (bid, b["done_pm"], b["px_1500_1800"])
            elif prio == "P4_low_count":
                assert b["done_pm"] == 1 and b["px_1500_1800"] >= 1200, (bid, b["done_pm"], b["px_1500_1800"])

            goal = ZH_QUOTAS[bid]
            row = {
                "block_id": bid,
                "priority": prio,
                "macroslope": b["macroslope"],
                "near_peak": b["near_peak"],
                "done_pm": b["done_pm"],
                "done_neg": b["done_neg"],
                "add_pm_goal": goal,
                "px_1500_1800": b["px_1500_1800"],
                "h_min": b["h_min"],
                "h_max": b["h_max"],
                "gpx_tag": b["gpx_tag"],
                "label_text": f"#{bid} {b['near_peak']} (+{goal})",
                "hint": f"{base_hint}; пояс 1500–1800 м: {b['px_1500_1800']} пикс.; добрать +{goal} жереп",
                "geom": b["geom"],
            }
            priority_rows.append(row)

    assert len(priority_rows) == 24, f"Ожидалось 24 приоритетных блока, получено {len(priority_rows)}"
    assert sum(r["add_pm_goal"] for r in priority_rows) == 40, "Сумма квот ZH должна быть ровно 40"
    return priority_rows, by_id


def make_pin_record(
    order_num: int,
    todo_id: str,
    target_group: str,
    target_cls: int,
    target_subtype: str,
    binfo: dict,
    cand: dict,
    label_short: str,
    hint: str,
) -> dict:
    return {
        "order_num": order_num,
        "todo_id": todo_id,
        "target_group": target_group,
        "target_cls": target_cls,
        "target_subtype": target_subtype,
        "block_id": int(binfo["block_id"]),
        "macroslope": binfo["macroslope"],
        "near_peak": binfo["near_peak"],
        "elev_m": int(cand["elev_m"]),
        "slope_deg": round(float(cand["slope_deg"]), 1),
        "aspect_ns": cand["aspect_ns"],
        "gpx_near": cand["gpx_near"],
        "label_short": label_short,
        "hint": hint,
        "geom": cand["pt"],
    }


def render_overview_png(
    dem: np.ndarray,
    gt: tuple[float, ...],
    all_blocks: list[dict],
    priority_rows: list[dict],
    polys: list[dict],
    peaks: list[dict],
    pers_tracks: list[dict],
    pins: list[dict],
) -> None:
    rows_n, cols_n = dem.shape
    extent = [gt[0], gt[0] + cols_n * gt[1], gt[3] + rows_n * gt[5], gt[3]]

    ls = LightSource(azdeg=315, altdeg=42)
    dem_plot = np.where(dem > 0, dem, np.nan)
    dem_fill = np.nan_to_num(dem_plot, nan=float(np.nanmedian(dem_plot)))
    hill = ls.hillshade(dem_fill, vert_exag=1.5, dx=30.0, dy=30.0)

    fig, ax = plt.subplots(figsize=(14, 10), dpi=180)
    fig.patch.set_facecolor("#11161c")
    ax.set_facecolor("#11161c")

    # 1. Чистый рельеф FABDEM: hillshade + мягкая заливка >= 1200 м
    ax.imshow(hill, cmap="gray", extent=extent, origin="upper", alpha=0.82, zorder=1)
    sub_dem = np.ma.masked_where(dem < 1200.0, dem)
    im = ax.imshow(sub_dem, cmap="terrain", vmin=1200.0, vmax=2060.0, extent=extent, origin="upper", alpha=0.35, zorder=2)

    # 2. Все блоки spatial_blocks_2km
    prio_map = {r["block_id"]: r for r in priority_rows}
    prio_colors = {
        "P1_personal_gpx": "#ff00e5",
        "P2_osm_gpx": "#ff9100",
        "P3_empty_subalpine": "#00e5ff",
        "P4_low_count": "#d500f9",
    }
    prio_lw = {
        "P1_personal_gpx": 2.3,
        "P2_osm_gpx": 1.9,
        "P3_empty_subalpine": 1.6,
        "P4_low_count": 1.5,
    }
    prio_ls = {
        "P1_personal_gpx": "-",
        "P2_osm_gpx": "-",
        "P3_empty_subalpine": "-",
        "P4_low_count": "--",
    }

    for b in all_blocks:
        g = b["geom"]
        x, y = g.exterior.xy
        if b["split"] == "test":
            ax.fill(x, y, facecolor="#ff1744", alpha=0.14, edgecolor="#ff1744", linewidth=0.9, hatch="///", zorder=3)
        else:
            ax.plot(x, y, color="#00e676", linewidth=0.45, alpha=0.38, zorder=3)

    # 3. Приоритетные train-блоки
    for r in priority_rows:
        g = r["geom"]
        x, y = g.exterior.xy
        p = r["priority"]
        ax.plot(x, y, color=prio_colors[p], linewidth=prio_lw[p], linestyle=prio_ls[p], alpha=0.95, zorder=4)
        minx, miny, maxx, maxy = g.bounds
        ax.text(
            minx + 110,
            maxy - 130,
            f"#{r['block_id']}",
            color=prio_colors[p],
            fontsize=6.5,
            fontweight="bold",
            ha="left",
            va="top",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="#000000", alpha=0.62, edgecolor="none"),
            zorder=5,
        )

    # 4. Личные летние GPX-треки
    for tr in pers_tracks:
        if tr.get("season") != "summer" or tr["geom"] is None:
            continue
        geom = tr["geom"]
        lines = [geom] if geom.geom_type == "LineString" else list(geom.geoms)
        for ln in lines:
            lx, ly = ln.xy
            ax.plot(lx, ly, color="#ff4081", linewidth=0.85, alpha=0.72, zorder=5)

    # 5. Существующие полигоны разметки (маленькие точки)
    pm_xy = []
    neg_xy = []
    for p in polys:
        c = p["geom"].centroid
        if p.get("subtype") == "pinus_mugo":
            pm_xy.append((c.x, c.y))
        else:
            neg_xy.append((c.x, c.y))
    if pm_xy:
        px, py = zip(*pm_xy)
        ax.scatter(px, py, s=16, c="#ff5722", edgecolors="#ffffff", linewidths=0.35, alpha=0.8, zorder=6)
    if neg_xy:
        nx, ny = zip(*neg_xy)
        ax.scatter(nx, ny, s=16, c="#29b6f6", edgecolors="#ffffff", linewidths=0.35, alpha=0.8, zorder=6)

    # 6. Главные вершины
    for pk in peaks:
        if pk["name"] not in KEY_PEAKS:
            continue
        pt = pk["geom"]
        ax.scatter([pt.x], [pt.y], marker="^", s=40, c="#ffffff", edgecolors="#000000", linewidths=0.6, zorder=8)
        ax.text(
            pt.x,
            pt.y + 190,
            pk["name"],
            color="#ffffff",
            fontsize=6.8,
            fontweight="bold",
            ha="center",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="#000000", alpha=0.55, edgecolor="none"),
            zorder=8,
        )

    # 7. 55 целевых точек
    style_map = {
        "HN_meadow": ("D", "#00e5ff", 58),
        "HN_spruce": ("s", "#76ff03", 56),
        "HN_scree": ("^", "#ffd600", 66),
        "ZHEREP": ("o", "#ff00e5", 50),
    }
    for pin in pins:
        pt = pin["geom"]
        mk, col, sz = style_map[pin["target_group"]]
        ax.scatter([pt.x], [pt.y], marker=mk, s=sz, facecolors="none", edgecolors=col, linewidths=1.9, zorder=9)
        ax.scatter([pt.x], [pt.y], marker=".", s=6, c=col, zorder=9)
        txt = pin["todo_id"] if pin["target_group"].startswith("HN") else pin["todo_id"].replace("ZH-", "Z")
        ax.text(
            pt.x + 120,
            pt.y - 40,
            txt,
            color=col,
            fontsize=5.8,
            fontweight="bold",
            ha="left",
            va="center",
            bbox=dict(boxstyle="round,pad=0.08", facecolor="#000000", alpha=0.72, edgecolor="none"),
            zorder=10,
        )

    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.tick_params(colors="#cbd5e1", labelsize=8)
    ax.set_xlabel("UTM 35N Easting (м)", color="#cbd5e1", fontsize=9)
    ax.set_ylabel("UTM 35N Northing (м)", color="#cbd5e1", fontsize=9)
    ax.set_title(
        "Целевые ориентиры доразметки QGIS (Черногора): 24 приоритетных train-блока и 55 точек (15 HN + 40 ZH)\n"
        "Только рельеф FABDEM и GPX-треки — БЕЗ ML/Sentinel-2/ESA/test (нулевая утечка)",
        color="#f8fafc",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )

    cbar = fig.colorbar(im, ax=ax, shrink=0.58, pad=0.015)
    cbar.set_label("Высота FABDEM (м, пояс >= 1200 м)", color="#cbd5e1", fontsize=8.5)
    cbar.ax.tick_params(colors="#cbd5e1", labelsize=7.5)

    handles = [
        mlines.Line2D([], [], color="#00e5ff", marker="D", linestyle="None", markersize=7, markerfacecolor="none", markeredgewidth=1.8, label="HN-01..05: Полонина / черничник (1580–1850 м)"),
        mlines.Line2D([], [], color="#76ff03", marker="s", linestyle="None", markersize=7, markerfacecolor="none", markeredgewidth=1.8, label="HN-06..10: Верхний ельник (1490–1565 м)"),
        mlines.Line2D([], [], color="#ffd600", marker="^", linestyle="None", markersize=7.5, markerfacecolor="none", markeredgewidth=1.8, label="HN-11..15: Осыпи (>=1680 м)"),
        mlines.Line2D([], [], color="#ff00e5", marker="o", linestyle="None", markersize=7, markerfacecolor="none", markeredgewidth=1.8, label="ZH-01..40: Жереп (1540–1760 м, метки Z01..Z40)"),
        mpatches.Patch(facecolor="none", edgecolor="#ff00e5", linewidth=2.0, label="P1: Пустой блок + твой GPX (6 блоков)"),
        mpatches.Patch(facecolor="none", edgecolor="#ff9100", linewidth=1.8, label="P2: Пустой блок + OSM GPX >=2019 (9 блоков)"),
        mpatches.Patch(facecolor="none", edgecolor="#00e5ff", linewidth=1.6, label="P3: Крупный пустой субальп. блок (4 блока)"),
        mpatches.Patch(facecolor="none", edgecolor="#d500f9", linewidth=1.5, linestyle="--", label="P4: 1 полигон жерепа — добрать +1 (5 блоков)"),
        mpatches.Patch(facecolor="#ff1744", alpha=0.22, edgecolor="#ff1744", hatch="///", label="TEST-блоки (НЕ РАЗМЕЧАТЬ полигоны!)"),
        mlines.Line2D([], [], color="#ff4081", linewidth=1.4, label="Личные летние GPX-треки (22)"),
        mlines.Line2D([], [], color="#ff5722", marker="o", linestyle="None", markersize=5, markeredgecolor="#fff", label="Уже размечено: жереп (24)"),
        mlines.Line2D([], [], color="#29b6f6", marker="o", linestyle="None", markersize=5, markeredgecolor="#fff", label="Уже размечено: фон (16)"),
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        fontsize=7.3,
        facecolor="#0f172a",
        edgecolor="#475569",
        labelcolor="#f1f5f9",
        framealpha=0.92,
        ncol=2,
    )

    plt.tight_layout()
    fig.savefig(str(OUT_PNG), dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)

    print(f"[OK] Обзорная карта PNG: {OUT_PNG}")
    if ARTIFACT_PNG is not None:
        ARTIFACT_PNG.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(OUT_PNG, ARTIFACT_PNG)
        print(f"[OK] Копия для показа:   {ARTIFACT_PNG}")


def main() -> None:
    ds_dem = gdal.Open(str(DEM_PATH), gdal.GA_ReadOnly)
    dem = ds_dem.GetRasterBand(1).ReadAsArray().astype(np.float32)
    gt = ds_dem.GetGeoTransform()
    ds_dem = None

    derivs = np.load(DERIVS_PATH)
    slope = derivs["slope_deg"].astype(np.float32)
    asp_cos = derivs["aspect_cos"].astype(np.float32)

    gpx_cov = json.loads(GPX_COV_PATH.read_text(encoding="utf-8"))
    pers_ids = set(int(x) for x in gpx_cov["train_blocks_personal_summer"])
    osm_ids = set(int(x) for x in gpx_cov["train_blocks_osm_2019plus"])

    all_blocks = read_ogr_features(BLOCKS_PATH)
    train_blocks = [b for b in all_blocks if b["split"] == "train"]
    test_blocks = [b for b in all_blocks if b["split"] == "test"]
    polys = read_ogr_features(POLYS_PATH)
    peaks = read_ogr_features(PEAKS_PATH)
    pers_tracks = read_ogr_features(PERS_GPX_PATH)
    osm_tracks = read_ogr_features(OSM_GPX_PATH)

    test_union = unary_union([b["geom"] for b in test_blocks])
    test_union_buf90 = test_union.buffer(90.0)
    train_union = unary_union([b["geom"] for b in train_blocks])
    existing_union = unary_union([p["geom"] for p in polys]) if polys else None
    pers_summer_geoms = [t["geom"] for t in pers_tracks if t.get("season") == "summer" and t["geom"] is not None]
    pers_union = unary_union(pers_summer_geoms) if pers_summer_geoms else None
    osm_geoms = [t["geom"] for t in osm_tracks if t["geom"] is not None]
    osm_union = unary_union(osm_geoms) if osm_geoms else None

    # 1. Приоритетные 24 train-блока
    priority_rows, blocks_by_id = build_priority_blocks(train_blocks, polys, peaks, dem, pers_ids, osm_ids)

    # 2. Вспомогательные окна 3x3 на FABDEM (чистая топография)
    valid_dem = (dem > 0).astype(np.float32)
    flat_h_mask = ((dem >= 1580.0) & (dem <= 1850.0) & (slope <= 18.0)).astype(np.float32)
    flat_h_frac = uniform_filter(flat_h_mask, size=3, mode="nearest")

    spruce_h_ok = ((dem >= 1460.0) & (dem <= 1590.0)).astype(np.float32)
    spruce_win_frac = uniform_filter(spruce_h_ok, size=3, mode="nearest")

    slope_mean3 = uniform_filter(np.where(valid_dem > 0, slope, 0.0), size=3, mode="nearest")

    zh_h_ok = ((dem >= 1500.0) & (dem <= 1800.0)).astype(np.float32)
    zh_win_frac = uniform_filter(zh_h_ok, size=3, mode="nearest")

    pins: list[dict] = []
    used_hn_pts: list[Point] = []
    order_num = 1

    # --- 2A. HN-01..05: Высокогорные полонины / черничник (4 северные + 1 южная экспозиция) ---
    meadow_pref_blocks = [35, 48, 58, 59, 65, 47, 67, 74, 96, 87]
    # Дополним остальными train-блоками на случай нехватки
    meadow_order = meadow_pref_blocks + [
        b["block_id"] for b in sorted(blocks_by_id.values(), key=lambda x: -x["px_1500_1800"])
        if b["block_id"] not in meadow_pref_blocks
    ]
    cond_meadow_n = (dem >= 1580.0) & (dem <= 1850.0) & (slope <= 18.0) & (flat_h_frac >= 0.75) & (asp_cos >= 0.35)
    cond_meadow_s = (dem >= 1580.0) & (dem <= 1850.0) & (slope <= 18.0) & (flat_h_frac >= 0.75) & (asp_cos <= -0.35)

    meadow_used_blocks: set[int] = set()
    for target_idx, (need_aspect, cond) in enumerate(
        [("N", cond_meadow_n), ("N", cond_meadow_n), ("N", cond_meadow_n), ("N", cond_meadow_n), ("S", cond_meadow_s)],
        start=1,
    ):
        chosen = None
        for bid in meadow_order:
            if bid in meadow_used_blocks:
                continue
            binfo = blocks_by_id[bid]
            cands = collect_block_candidates(
                binfo, dem, slope, asp_cos, cond, gt, test_union_buf90, existing_union, pers_union, osm_union,
                other_pins=used_hn_pts, min_dist_other=250.0,
            )
            if not cands:
                continue
            # Предпочитаем умеренную высоту ~1690 м, пологий рельеф и близость к GPX
            cands.sort(key=lambda c: c["gpx_pen"] + c["slope_deg"] * 18.0 + abs(c["elev_m"] - 1690.0) * 1.5)
            chosen = (binfo, cands[0])
            break
        if chosen is None:
            raise RuntimeError(f"Не найден кандидат для HN_meadow #{target_idx} ({need_aspect})")
        binfo, cand = chosen
        meadow_used_blocks.add(binfo["block_id"])
        used_hn_pts.append(cand["pt"])
        tid = f"HN-{order_num:02d}"
        pins.append(
            make_pin_record(
                order_num, tid, "HN_meadow", 0, "meadow/blueberry", binfo, cand,
                f"{tid} meadow {cand['elev_m']}м {cand['aspect_ns']}",
                f"Высокогорная полонина/черничник (0, {cand['aspect_ns']}-склон, уклон {cand['slope_deg']:.0f}°); рисуй >=3x3 клеток если чисто",
            )
        )
        order_num += 1

    # --- 2B. HN-06..10: Верхняя граница ельника (1490–1565 м, 5 разных блоков, баланс N/S) ---
    cond_spruce = (dem >= 1490.0) & (dem <= 1565.0) & (slope <= 24.0) & (spruce_win_frac >= 0.99)
    spruce_candidates_blocks = sorted(
        [b for b in blocks_by_id.values() if b["px_1500_1800"] >= 150],
        key=lambda b: (
            0 if b["block_id"] in P1_IDS else (1 if b["block_id"] in P2_IDS else 2),
            b["done_neg"] > 0,
            -b["px_1500_1800"],
        ),
    )
    spruce_used_blocks: set[int] = set()
    # Баланс макросклонов: 3 north / 2 south
    for target_macro in ("north", "south", "north", "south", "north"):
        chosen = None
        for binfo in spruce_candidates_blocks:
            bid = binfo["block_id"]
            if bid in spruce_used_blocks or binfo["macroslope"] != target_macro:
                continue
            cands = collect_block_candidates(
                binfo, dem, slope, asp_cos, cond_spruce, gt, test_union_buf90, existing_union, pers_union, osm_union,
                other_pins=used_hn_pts, min_dist_other=250.0,
            )
            if not cands:
                continue
            cands.sort(key=lambda c: c["gpx_pen"] + abs(c["elev_m"] - 1525.0) * 4.0 + c["slope_deg"] * 10.0)
            chosen = (binfo, cands[0])
            break
        if chosen is None:
            raise RuntimeError(f"Не найден кандидат для HN_spruce ({target_macro})")
        binfo, cand = chosen
        spruce_used_blocks.add(binfo["block_id"])
        used_hn_pts.append(cand["pt"])
        tid = f"HN-{order_num:02d}"
        pins.append(
            make_pin_record(
                order_num, tid, "HN_spruce", 0, "spruce", binfo, cand,
                f"{tid} spruce {cand['elev_m']}м",
                f"Верхняя граница ельника (0, {cand['elev_m']} м, {binfo['macroslope']}); отличи смереку от жерепа на Google/Esri",
            )
        )
        order_num += 1

    # --- 2C. HN-11..15: Высокие осыпи / камни (>=1680 м, крутые склоны >=28°) ---
    cond_scree = (dem >= 1680.0) & (slope >= 28.0) & (slope_mean3 >= 24.0)
    scree_pref_blocks = [66, 59, 35, 65, 58, 72, 79, 47, 67, 81, 95]
    scree_order = scree_pref_blocks + [
        b["block_id"] for b in sorted(blocks_by_id.values(), key=lambda x: -x["h_max"])
        if b["block_id"] not in scree_pref_blocks
    ]
    scree_used_blocks: set[int] = set()
    for _ in range(5):
        chosen = None
        for bid in scree_order:
            if bid in scree_used_blocks:
                continue
            binfo = blocks_by_id[bid]
            cands = collect_block_candidates(
                binfo, dem, slope, asp_cos, cond_scree, gt, test_union_buf90, existing_union, pers_union, osm_union,
                other_pins=used_hn_pts, min_dist_other=250.0,
            )
            if not cands:
                continue
            cands.sort(key=lambda c: c["gpx_pen"] - c["slope_deg"] * 18.0 - max(0, c["elev_m"] - 1680) * 0.6)
            chosen = (binfo, cands[0])
            break
        if chosen is None:
            raise RuntimeError("Не найден кандидат для HN_scree")
        binfo, cand = chosen
        scree_used_blocks.add(binfo["block_id"])
        used_hn_pts.append(cand["pt"])
        tid = f"HN-{order_num:02d}"
        pins.append(
            make_pin_record(
                order_num, tid, "HN_scree", 0, "scree", binfo, cand,
                f"{tid} scree {cand['elev_m']}м",
                f"Осыпи / камни (0, {cand['elev_m']} м, уклон {cand['slope_deg']:.0f}°); обведи чистый камень без травы и жерепа",
            )
        )
        order_num += 1

    # --- 2D. ZH-01..40: Целевые зоны поиска жерепа в 24 приоритетных блоках ---
    cond_zh = (dem >= 1540.0) & (dem <= 1760.0) & (slope >= 6.0) & (slope <= 30.0) & (zh_win_frac >= 0.99)
    zh_pts: list[Point] = []
    zh_idx = 1

    for prow in priority_rows:
        bid = prow["block_id"]
        binfo = blocks_by_id[bid]
        quota = int(prow["add_pm_goal"])
        local_aspects: list[str] = []

        for slot in range(quota):
            chosen_cand = None
            for d_same, d_other in ((450.0, 250.0), (300.0, 200.0), (180.0, 150.0)):
                cands = collect_block_candidates(
                    binfo, dem, slope, asp_cos, cond_zh, gt, test_union_buf90, existing_union, pers_union, osm_union,
                    other_pins=used_hn_pts, min_dist_other=d_other,
                    same_group_pts=zh_pts, min_dist_same=d_same,
                )
                if not cands:
                    continue
                # Если в блоке уже есть пин — поощряем противоположную экспозицию
                want_opp = None
                if local_aspects:
                    want_opp = "S" if local_aspects[-1] == "N" else "N"

                def score_zh(c: dict) -> float:
                    opp_bonus = 0.0 if (want_opp is None or c["aspect_ns"] == want_opp) else 350.0
                    # Лёгкое предпочтение средних высот ~1645 м и уклона ~17°
                    return c["gpx_pen"] + opp_bonus + abs(c["elev_m"] - 1645.0) * 1.2 + abs(c["slope_deg"] - 17.0) * 10.0

                cands.sort(key=score_zh)
                chosen_cand = cands[0]
                break

            if chosen_cand is None:
                # Аварийный мягкий fallback по высоте (на случай узких блоков вроде #43)
                cond_zh_soft = (dem >= 1500.0) & (dem <= 1800.0) & (slope >= 4.0) & (slope <= 34.0)
                cands = collect_block_candidates(
                    binfo, dem, slope, asp_cos, cond_zh_soft, gt, test_union_buf90, existing_union, pers_union, osm_union,
                    other_pins=used_hn_pts, min_dist_other=150.0,
                    same_group_pts=zh_pts, min_dist_same=200.0,
                )
                if not cands:
                    raise RuntimeError(f"Не найден кандидат для ZH в блоке {bid} (slot {slot+1}/{quota})")
                cands.sort(key=lambda c: c["gpx_pen"] + abs(c["elev_m"] - 1645.0) * 1.5)
                chosen_cand = cands[0]

            zh_pts.append(chosen_cand["pt"])
            local_aspects.append(chosen_cand["aspect_ns"])
            tid = f"ZH-{zh_idx:02d}"
            pins.append(
                make_pin_record(
                    order_num, tid, "ZHEREP", 1, "pinus_mugo", binfo, chosen_cand,
                    f"{tid} жереп {chosen_cand['elev_m']}м",
                    f"Найди плотный ковёр жерепа (1, блок #{bid} {binfo['near_peak']}, {chosen_cand['aspect_ns']}-склон); если рядом пусто — сдвинься в пределах блока",
                )
            )
            order_num += 1
            zh_idx += 1

    # 3. Жёсткие assert-проверки безопасности и нулевой утечки
    assert len(pins) == 55, f"Ожидалось 55 пинов, получено {len(pins)}"
    hn_pins = [p for p in pins if p["target_group"].startswith("HN")]
    zh_only = [p for p in pins if p["target_group"] == "ZHEREP"]
    assert len(hn_pins) == 15 and len(zh_only) == 40

    for pr in priority_rows:
        assert pr["geom"].centroid.within(train_union), f"Приоритетный блок {pr['block_id']} вне train!"
        assert not pr["geom"].buffer(-1.0).intersects(test_union), f"Приоритетный блок {pr['block_id']} пересекает test!"

    min_d_test = float("inf")
    min_d_exist = float("inf")
    min_d_pair = float("inf")
    for i, pin in enumerate(pins):
        pt = pin["geom"]
        assert train_union.contains(pt), f"{pin['todo_id']} вне train!"
        dt = float(pt.distance(test_union))
        assert dt >= 90.0, f"{pin['todo_id']} слишком близко к test: {dt:.1f} м"
        min_d_test = min(min_d_test, dt)
        if existing_union is not None:
            assert not existing_union.contains(pt), f"{pin['todo_id']} внутри существующего полигона!"
            min_d_exist = min(min_d_exist, float(pt.distance(existing_union)))
        for j in range(i + 1, len(pins)):
            min_d_pair = min(min_d_pair, float(pt.distance(pins[j]["geom"])))

    # 4. Запись GeoPackage
    block_fields = [
        ("block_id", ogr.OFTInteger, None),
        ("priority", ogr.OFTString, 24),
        ("macroslope", ogr.OFTString, 12),
        ("near_peak", ogr.OFTString, 64),
        ("done_pm", ogr.OFTInteger, None),
        ("done_neg", ogr.OFTInteger, None),
        ("add_pm_goal", ogr.OFTInteger, None),
        ("px_1500_1800", ogr.OFTInteger, None),
        ("h_min", ogr.OFTInteger, None),
        ("h_max", ogr.OFTInteger, None),
        ("gpx_tag", ogr.OFTString, 16),
        ("label_text", ogr.OFTString, 80),
        ("hint", ogr.OFTString, 180),
    ]
    write_gpkg(OUT_BLOCKS_GPKG, "todo_train_blocks_priority", ogr.wkbPolygon, block_fields, priority_rows)

    pin_fields = [
        ("order_num", ogr.OFTInteger, None),
        ("todo_id", ogr.OFTString, 12),
        ("target_group", ogr.OFTString, 16),
        ("target_cls", ogr.OFTInteger, None),
        ("target_subtype", ogr.OFTString, 24),
        ("block_id", ogr.OFTInteger, None),
        ("macroslope", ogr.OFTString, 12),
        ("near_peak", ogr.OFTString, 64),
        ("elev_m", ogr.OFTInteger, None),
        ("slope_deg", ogr.OFTReal, None),
        ("aspect_ns", ogr.OFTString, 4),
        ("gpx_near", ogr.OFTString, 16),
        ("label_short", ogr.OFTString, 64),
        ("hint", ogr.OFTString, 200),
    ]
    write_gpkg(OUT_PINS_GPKG, "todo_labeling_pins", ogr.wkbPoint, pin_fields, pins)
    print(f"[OK] Записан слой блоков: {OUT_BLOCKS_GPKG} ({len(priority_rows)} блоков)")
    print(f"[OK] Записан слой точек:  {OUT_PINS_GPKG} ({len(pins)} точек)")

    # 5. Статическая обзорная карта
    render_overview_png(dem, gt, all_blocks, priority_rows, polys, peaks, pers_tracks, pins)

    # 6. Сводка проверок и распределений
    print("\n=== ПРОВЕРКА БЕЗОПАСНОСТИ (0 УТЕЧЕК) ===")
    print(f"  Всего приоритетных блоков: {len(priority_rows)} (0 вне train, 0 пересечений с test)")
    print(f"  Всего пинов:               {len(pins)} (15 HN + 40 ZH)")
    print(f"  Мин. дистанция до TEST:    {min_d_test:.1f} м (порог >= 90 м)")
    print(f"  Мин. дистанция до полиг.:  {min_d_exist:.1f} м (порог >= 150 м)")
    print(f"  Мин. дистанция пин–пин:    {min_d_pair:.1f} м")

    print("\n=== РАСПРЕДЕЛЕНИЕ ПО ПРИОРИТЕТАМ БЛОКОВ ===")
    for prio in ("P1_personal_gpx", "P2_osm_gpx", "P3_empty_subalpine", "P4_low_count"):
        sub = [r for r in priority_rows if r["priority"] == prio]
        bids = [r["block_id"] for r in sub]
        goal = sum(r["add_pm_goal"] for r in sub)
        ms = Counter(r["macroslope"] for r in sub)
        print(f"  {prio:<20s}: {len(sub):2d} блоков | +{goal:2d} ZH | N/S={ms['north']}/{ms['south']} | ids={bids}")

    print("\n=== РАСПРЕДЕЛЕНИЕ 55 ТОЧЕК ===")
    for grp in ("HN_meadow", "HN_spruce", "HN_scree", "ZHEREP"):
        sub = [p for p in pins if p["target_group"] == grp]
        elevs = [p["elev_m"] for p in sub]
        ms = Counter(p["macroslope"] for p in sub)
        asp = Counter(p["aspect_ns"] for p in sub)
        gpxc = Counter(p["gpx_near"] for p in sub)
        print(
            f"  {grp:<12s}: n={len(sub):2d} | блоками={len(set(p['block_id'] for p in sub)):2d} | "
            f"h={min(elevs)}..{max(elevs)} м | macro N/S={ms['north']}/{ms['south']} | "
            f"asp N/S={asp['N']}/{asp['S']} | gpx={dict(gpxc)}"
        )

    print("\n=== ПЕРВЫЕ 15 ТОЧЕК (HARD NEGATIVES) ===")
    for p in hn_pins:
        print(
            f"  {p['todo_id']} | {p['target_group']:<10s} | блок #{p['block_id']:3d} ({p['macroslope']:5s}) | "
            f"{p['elev_m']} м | укл={p['slope_deg']:4.1f}° | {p['aspect_ns']} | gpx={p['gpx_near']:8s} | {p['near_peak']}"
        )


if __name__ == "__main__":
    main()
