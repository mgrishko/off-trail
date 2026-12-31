"""Generate revision-aligned, leak-free QGIS labeling targets (Wave 1 critical + Wave 2 expansion).

Strictly uses ONLY non-spectral, non-ML, train-only inputs:
  - data/qgis/spatial_blocks_2km.gpkg (split == 'train' only)
  - data/qgis/train_polygons_pilot.gpkg (avoid placing pins on existing polygons)
  - data/qgis/landmarks_peaks.gpkg
  - data/processed/chornohora_fabdem_30m.tif
  - data/processed/fabdem_derivatives.npz (slope_deg, aspect_cos, cos_i)
  - data/processed/osm_masks.npz (water mask for moist alnus gullies)
  - data/raw/gpx/curated/gpx_labeling_coverage.json
  - data/raw/gpx/curated/personal_24_tracks.gpkg (summer tracks)
  - data/raw/gpx/curated/osm_public_2019plus_tracks.gpkg

NEVER reads ML outputs, Sentinel-2 rasters, ESA WorldCover, test_cells_blind_150.gpkg,
or test_cells_strata_key.csv.

Outputs:
  - data/qgis/todo_labeling_pins_v2.gpkg      (76 pins: 32 Wave 1 + 44 Wave 2)
  - data/qgis/todo_wave1_critical_32.gpkg     (32 Wave 1 critical gap-closing pins only)
  - data/qgis/labeling_targets_v2_overview.png (+ copy to conversation artifact dir)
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
from scipy.ndimage import binary_dilation, uniform_filter
from shapely import wkb
from shapely.geometry import Point
from shapely.ops import unary_union

gdal.UseExceptions()
ogr.UseExceptions()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
QGIS_DIR = PROJECT_ROOT / "data" / "qgis"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
GPX_DIR = PROJECT_ROOT / "data" / "raw" / "gpx" / "curated"

BLOCKS_PATH = QGIS_DIR / "spatial_blocks_2km.gpkg"
POLYS_PATH = QGIS_DIR / "train_polygons_pilot.gpkg"
PEAKS_PATH = QGIS_DIR / "landmarks_peaks.gpkg"
DEM_PATH = PROC_DIR / "chornohora_fabdem_30m.tif"
DERIVS_PATH = PROC_DIR / "fabdem_derivatives.npz"
OSM_MASKS_PATH = PROC_DIR / "osm_masks.npz"
GPX_COV_PATH = GPX_DIR / "gpx_labeling_coverage.json"
PERS_GPX_PATH = GPX_DIR / "personal_24_tracks.gpkg"
OSM_GPX_PATH = GPX_DIR / "osm_public_2019plus_tracks.gpkg"

OUT_ALL_PINS_GPKG = QGIS_DIR / "todo_labeling_pins_v2.gpkg"
OUT_WAVE1_GPKG = QGIS_DIR / "todo_wave1_critical_32.gpkg"
OUT_PNG = QGIS_DIR / "labeling_targets_v2_overview.png"
_artifact_copy_env = os.environ.get("LABELING_OVERVIEW_COPY")
ARTIFACT_PNG: Path | None = Path(_artifact_copy_env) if _artifact_copy_env else None

TARGET_EPSG = 32635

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

# Exact Wave 2 ZHEREP quotas across the 24 priority train blocks (sum == 40)
P1_IDS = [47, 65, 35, 74, 48, 32]
P2_IDS = [19, 31, 94, 22, 29, 10, 27, 85, 64]
P3_IDS = [67, 78, 46, 43]
P4_IDS = [34, 81, 95, 79, 49]

ZH_QUOTAS: dict[int, int] = {
    47: 3, 65: 3, 35: 3, 74: 2, 48: 2, 32: 2,
    19: 2, 31: 2, 94: 2, 22: 2, 29: 2, 10: 1, 27: 1, 85: 1, 64: 1,
    67: 2, 78: 2, 46: 1, 43: 1,
    34: 1, 81: 1, 95: 1, 79: 1, 49: 1,
}

PIN_FIELDS: list[tuple[str, int, int | None]] = [
    ("order_num", ogr.OFTInteger, None),
    ("wave", ogr.OFTString, 16),
    ("todo_id", ogr.OFTString, 12),
    ("target_group", ogr.OFTString, 20),
    ("target_cls", ogr.OFTInteger, None),
    ("target_subtype", ogr.OFTString, 24),
    ("block_id", ogr.OFTInteger, None),
    ("macroslope", ogr.OFTString, 12),
    ("near_peak", ogr.OFTString, 64),
    ("elev_m", ogr.OFTInteger, None),
    ("slope_deg", ogr.OFTReal, None),
    ("cos_i", ogr.OFTReal, None),
    ("aspect_ns", ogr.OFTString, 4),
    ("gpx_near", ogr.OFTString, 16),
    ("label_short", ogr.OFTString, 72),
    ("hint", ogr.OFTString, 240),
]


def read_ogr_features(path: Path) -> list[dict]:
    ds = ogr.Open(str(path), 0)
    if ds is None:
        raise RuntimeError(f"Failed to open {path}")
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


def write_gpkg(path: Path, layer_name: str, rows: list[dict]) -> None:
    if path.exists():
        path.unlink()
    drv = ogr.GetDriverByName("GPKG")
    ds = drv.CreateDataSource(str(path))
    if ds is None:
        raise RuntimeError(f"Failed to create {path}")
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(TARGET_EPSG)
    lyr = ds.CreateLayer(layer_name, srs=srs, geom_type=ogr.wkbPoint)
    for fname, ftype, width in PIN_FIELDS:
        fd = ogr.FieldDefn(fname, ftype)
        if width is not None:
            fd.SetWidth(width)
        lyr.CreateField(fd)
    defn = lyr.GetLayerDefn()
    for row in rows:
        feat = ogr.Feature(defn)
        for fname, _, _ in PIN_FIELDS:
            val = row[fname]
            if val is not None:
                feat.SetField(fname, val)
        feat.SetGeometry(ogr.CreateGeometryFromWkb(row["geom"].wkb))
        lyr.CreateFeature(feat)
        feat = None
    ds.FlushCache()
    ds = None


def collect_candidates(
    binfo: dict,
    dem: np.ndarray,
    slope: np.ndarray,
    asp_cos: np.ndarray,
    cos_i: np.ndarray,
    cond_mask: np.ndarray,
    gt: tuple[float, ...],
    test_union_buf90,
    existing_union,
    pers_union,
    osm_union,
    all_placed_pts: list[Point],
    same_group_pts: list[Point],
    *,
    min_dist_all: float = 200.0,
    min_dist_same: float = 400.0,
) -> list[dict]:
    r0, r1, c0, c1 = int(binfo["r0"]), int(binfo["r1"]), int(binfo["c0"]), int(binfo["c1"])
    r_lo, r_hi = r0 + 3, r1 - 3
    c_lo, c_hi = c0 + 3, c1 - 3
    if r_hi <= r_lo or c_hi <= c_lo:
        return []
    rr, cc = np.nonzero(cond_mask[r_lo:r_hi, c_lo:c_hi])
    if len(rr) == 0:
        return []
    rr = rr + r_lo
    cc = cc + c_lo
    if len(rr) > 450:
        step = max(1, len(rr) // 450)
        rr = rr[::step]
        cc = cc[::step]
    xs, ys = rc_to_xy(rr, cc, gt)

    bg = binfo["geom"]
    has_pers = pers_union is not None and not pers_union.is_empty
    has_osm = osm_union is not None and not osm_union.is_empty
    cands = []
    for r, c, x, y in zip(rr, cc, xs, ys):
        pt = Point(float(x), float(y))
        if not pt.within(bg):
            continue
        if test_union_buf90.contains(pt):
            continue
        if existing_union is not None and not existing_union.is_empty and pt.distance(existing_union) < 150.0:
            continue
        if min_dist_all > 0.0 and all_placed_pts and any(pt.distance(op) < min_dist_all for op in all_placed_pts):
            continue
        if min_dist_same > 0.0 and same_group_pts and any(pt.distance(sp) < min_dist_same for sp in same_group_pts):
            continue

        d_pers = float(pt.distance(pers_union)) if has_pers else float("inf")
        d_osm = float(pt.distance(osm_union)) if has_osm else float("inf")
        d_best = min(d_pers, d_osm)
        if d_pers <= 600.0:
            gpx_near = "personal"
            gpx_pen = abs(d_pers - 220.0)
        elif d_osm <= 600.0:
            gpx_near = "osm"
            gpx_pen = 380.0 + abs(d_osm - 220.0)
        else:
            gpx_near = "none"
            gpx_pen = 1100.0 + (min(d_best, 5000.0) * 0.2 if np.isfinite(d_best) else 1000.0)

        cands.append(
            {
                "r": int(r),
                "c": int(c),
                "pt": pt,
                "elev_m": int(round(float(dem[r, c]))),
                "slope_deg": float(slope[r, c]),
                "cos_i": float(cos_i[r, c]),
                "aspect_cos": float(asp_cos[r, c]),
                "aspect_ns": "N" if float(asp_cos[r, c]) >= 0.0 else "S",
                "gpx_near": gpx_near,
                "gpx_pen": gpx_pen,
            }
        )
    return cands


def make_pin(
    order_num: int,
    wave: str,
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
        "wave": wave,
        "todo_id": todo_id,
        "target_group": target_group,
        "target_cls": target_cls,
        "target_subtype": target_subtype,
        "block_id": int(binfo["block_id"]),
        "macroslope": binfo["macroslope"],
        "near_peak": binfo["near_peak"],
        "elev_m": int(cand["elev_m"]),
        "slope_deg": round(float(cand["slope_deg"]), 1),
        "cos_i": round(float(cand["cos_i"]), 3),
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

    fig, ax = plt.subplots(figsize=(15, 10.5), dpi=180)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    ax.imshow(hill, cmap="gray", extent=extent, origin="upper", alpha=0.82, zorder=1)
    sub_dem = np.ma.masked_where(dem < 1200.0, dem)
    im = ax.imshow(sub_dem, cmap="terrain", vmin=1200.0, vmax=2060.0, extent=extent, origin="upper", alpha=0.33, zorder=2)

    for b in all_blocks:
        x, y = b["geom"].exterior.xy
        if b["split"] == "test":
            ax.fill(x, y, facecolor="#ff1744", alpha=0.15, edgecolor="#ff1744", linewidth=0.9, hatch="///", zorder=3)
        else:
            ax.plot(x, y, color="#00e676", linewidth=0.45, alpha=0.4, zorder=3)

    for tr in pers_tracks:
        if tr.get("season") != "summer" or tr["geom"] is None:
            continue
        geom = tr["geom"]
        lines = [geom] if geom.geom_type == "LineString" else list(geom.geoms)
        for ln in lines:
            lx, ly = ln.xy
            ax.plot(lx, ly, color="#ff4081", linewidth=0.7, alpha=0.55, zorder=4)

    pm_xy = [(p["geom"].centroid.x, p["geom"].centroid.y) for p in polys if p.get("subtype") == "pinus_mugo"]
    neg_xy = [(p["geom"].centroid.x, p["geom"].centroid.y) for p in polys if p.get("subtype") != "pinus_mugo"]
    if pm_xy:
        px, py = zip(*pm_xy)
        ax.scatter(px, py, s=14, c="#ff5722", edgecolors="#ffffff", linewidths=0.3, alpha=0.7, zorder=5)
    if neg_xy:
        nx, ny = zip(*neg_xy)
        ax.scatter(nx, ny, s=14, c="#38bdf8", edgecolors="#ffffff", linewidths=0.3, alpha=0.7, zorder=5)

    for pk in peaks:
        if pk["name"] not in KEY_PEAKS:
            continue
        pt = pk["geom"]
        ax.scatter([pt.x], [pt.y], marker="^", s=38, c="#ffffff", edgecolors="#000000", linewidths=0.6, zorder=7)
        ax.text(
            pt.x, pt.y + 190, pk["name"], color="#ffffff", fontsize=6.6, fontweight="bold",
            ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="#000000", alpha=0.55, edgecolor="none"),
            zorder=7,
        )

    style_map = {
        "HN_spruce_low": ("s", "#22c55e", 72, 2.0, True),
        "HN_spruce_upper": ("s", "#a3e635", 66, 1.9, True),
        "HN_meadow_high": ("D", "#00e5ff", 68, 2.0, True),
        "HN_scree_high": ("^", "#ffd600", 74, 2.0, True),
        "HN_shadow_high": ("v", "#c084fc", 74, 2.0, True),
        "ZH_low_couloir": ("P", "#fb7185", 76, 1.9, True),
        "ALNUS_check": ("*", "#2dd4bf", 82, 1.6, True),
        "ZHEREP_main": ("o", "#ff00e5", 34, 1.3, False),
    }

    for pin in pins:
        pt = pin["geom"]
        mk, col, sz, lw, show_lbl = style_map[pin["target_group"]]
        ax.scatter([pt.x], [pt.y], marker=mk, s=sz, facecolors="none", edgecolors=col, linewidths=lw, zorder=9 if show_lbl else 8)
        ax.scatter([pt.x], [pt.y], marker=".", s=5, c=col, zorder=9 if show_lbl else 8)
        if show_lbl:
            ax.text(
                pt.x + 120, pt.y - 35, pin["todo_id"], color=col, fontsize=5.9, fontweight="bold",
                ha="left", va="center",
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
        "Доразметка по итогам ревизии (v2): Волна 1 — 32 критических ориентира + Волна 2 — 44 расширения\n"
        "Только FABDEM + OSM water + GPX внутри train-блоков — БЕЗ ML/S2/ESA/test (нулевая утечка)",
        color="#f8fafc", fontsize=11.8, fontweight="bold", pad=12,
    )

    cbar = fig.colorbar(im, ax=ax, shrink=0.58, pad=0.015)
    cbar.set_label("Высота FABDEM (м, пояс >= 1200 м)", color="#cbd5e1", fontsize=8.5)
    cbar.ax.tick_params(colors="#cbd5e1", labelsize=7.5)

    handles = [
        mlines.Line2D([], [], color="#22c55e", marker="s", linestyle="None", markersize=7, markerfacecolor="none", markeredgewidth=2.0, label="W1 SP-01..08: Смерека 1220–1475 м (в т.ч. тени N)"),
        mlines.Line2D([], [], color="#a3e635", marker="s", linestyle="None", markersize=7, markerfacecolor="none", markeredgewidth=2.0, label="W1 SP-09..12: Верхний ельник 1495–1595 м"),
        mlines.Line2D([], [], color="#00e5ff", marker="D", linestyle="None", markersize=7, markerfacecolor="none", markeredgewidth=2.0, label="W1 MD-01..06: Полонины / черничник 1520–1880 м (N/S)"),
        mlines.Line2D([], [], color="#ffd600", marker="^", linestyle="None", markersize=7.5, markerfacecolor="none", markeredgewidth=2.0, label="W1 SC-01..05: Осыпи / камни 1600–1940 м (N/S)"),
        mlines.Line2D([], [], color="#c084fc", marker="v", linestyle="None", markersize=7.5, markerfacecolor="none", markeredgewidth=2.0, label="W1 SH-01..04: Тени 1520–1900 м (проверять на Esri!)"),
        mlines.Line2D([], [], color="#fb7185", marker="P", linestyle="None", markersize=7.5, markerfacecolor="none", markeredgewidth=2.0, label="W1 ZL-01..05: Холодные кулуары <1500 м (жереп/лес)"),
        mlines.Line2D([], [], color="#2dd4bf", marker="*", linestyle="None", markersize=8.5, markerfacecolor="none", markeredgewidth=1.8, label="W2 AL-01..04: Проверка зелёной ольхи у ручьёв"),
        mlines.Line2D([], [], color="#ff00e5", marker="o", linestyle="None", markersize=6.5, markerfacecolor="none", markeredgewidth=1.6, label="W2 ZH-01..40: Жереп 1520–1780 м (до 60–80 полигонов)"),
        mpatches.Patch(facecolor="#ff1744", alpha=0.22, edgecolor="#ff1744", hatch="///", label="TEST-блоки (НЕ РАЗМЕЧАТЬ полигоны!)"),
        mlines.Line2D([], [], color="#ff4081", linewidth=1.2, label="Личные летние GPX (22) + текущие 40 полигонов"),
    ]
    ax.legend(
        handles=handles, loc="lower left", fontsize=7.2,
        facecolor="#0f172a", edgecolor="#475569", labelcolor="#f1f5f9", framealpha=0.93, ncol=2,
    )

    plt.tight_layout()
    fig.savefig(str(OUT_PNG), dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[OK] Overview PNG saved: {OUT_PNG}")
    if ARTIFACT_PNG is not None:
        ARTIFACT_PNG.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(OUT_PNG, ARTIFACT_PNG)
        print(f"[OK] Artifact copy:      {ARTIFACT_PNG}")


def main() -> None:
    ds_dem = gdal.Open(str(DEM_PATH), gdal.GA_ReadOnly)
    dem = ds_dem.GetRasterBand(1).ReadAsArray().astype(np.float32)
    gt = ds_dem.GetGeoTransform()
    ds_dem = None

    derivs = np.load(DERIVS_PATH)
    slope = derivs["slope_deg"].astype(np.float32)
    asp_cos = derivs["aspect_cos"].astype(np.float32)
    cos_i = derivs["cos_i"].astype(np.float32)
    water = np.load(OSM_MASKS_PATH)["water"].astype(bool)
    water_near = binary_dilation(water, iterations=3)  # within ~90 m of stream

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
    pers_union = unary_union([t["geom"] for t in pers_tracks if t.get("season") == "summer" and t["geom"] is not None])
    osm_union = unary_union([t["geom"] for t in osm_tracks if t["geom"] is not None])

    blocks_by_id: dict[int, dict] = {}
    for b in train_blocks:
        bid = int(b["block_id"])
        r0, r1, c0, c1 = int(b["r0"]), int(b["r1"]), int(b["c0"]), int(b["c1"])
        h = dem[r0:r1, c0:c1]
        bg = b["geom"]
        c = bg.centroid
        pk = min(peaks, key=lambda item: item["geom"].distance(c))["name"]
        done_pm = sum(1 for p in polys if p["geom"].centroid.within(bg) and p.get("subtype") == "pinus_mugo")
        done_neg = sum(1 for p in polys if p["geom"].centroid.within(bg) and p.get("class_id") == 0)
        blocks_by_id[bid] = {
            **b,
            "block_id": bid,
            "macroslope": str(b["macroslope"]),
            "near_peak": str(pk),
            "done_pm": done_pm,
            "done_neg": done_neg,
            "px_1200_1480": int(((h >= 1200.0) & (h <= 1480.0)).sum()),
            "px_1500_1800": int(((h >= 1500.0) & (h <= 1800.0)).sum()),
            "h_max": int(round(float(np.max(h)))),
            "has_pers": bid in pers_ids,
            "has_osm": bid in osm_ids,
        }

    # Local 3x3 topographic homogeneity masks (pure FABDEM)
    sp_low_win = uniform_filter(((dem >= 1200.0) & (dem <= 1485.0)).astype(np.float32), size=3, mode="nearest")
    sp_up_win = uniform_filter(((dem >= 1475.0) & (dem <= 1615.0)).astype(np.float32), size=3, mode="nearest")
    mead_win = uniform_filter(((dem >= 1510.0) & (dem <= 1890.0) & (slope <= 19.0)).astype(np.float32), size=3, mode="nearest")
    slope_mean3 = uniform_filter(np.where(dem > 0, slope, 0.0), size=3, mode="nearest")
    zh_win = uniform_filter(((dem >= 1500.0) & (dem <= 1800.0)).astype(np.float32), size=3, mode="nearest")

    pins: list[dict] = []
    all_pts: list[Point] = []
    order_num = 1

    def rank_blocks(prefer_high: bool = True, prefer_low: bool = False) -> list[dict]:
        return sorted(
            blocks_by_id.values(),
            key=lambda b: (
                0 if b["has_pers"] else (1 if b["has_osm"] else 2),
                b["done_neg"] > 0,
                -(b["px_1200_1480"] if prefer_low else b["px_1500_1800"] if prefer_high else b["h_max"]),
            ),
        )

    # =========================================================================
    # WAVE 1 (1_CRITICAL): 32 pins closing every Part A revision gap
    # =========================================================================

    # 1. HN_spruce_low (SP-01..SP-08): 8 pins in 1220-1475m (5 shaded N + 3 S, 4 north / 4 south macroslope)
    cond_sp_low_n = (dem >= 1220.0) & (dem <= 1475.0) & (slope <= 25.0) & (asp_cos >= 0.35) & (sp_low_win >= 0.99)
    cond_sp_low_s = (dem >= 1220.0) & (dem <= 1475.0) & (slope <= 25.0) & (asp_cos <= -0.35) & (sp_low_win >= 0.99)
    sp_low_plan = [
        ("north", "N", cond_sp_low_n, 1320.0),
        ("south", "N", cond_sp_low_n, 1360.0),
        ("north", "N", cond_sp_low_n, 1410.0),
        ("south", "N", cond_sp_low_n, 1280.0),
        ("north", "N", cond_sp_low_n, 1450.0),
        ("south", "S", cond_sp_low_s, 1350.0),
        ("north", "S", cond_sp_low_s, 1300.0),
        ("south", "S", cond_sp_low_s, 1430.0),
    ]
    used_sp_low: set[int] = set()
    sp_low_pts: list[Point] = []
    sp_idx = 1
    for macro, asp_lbl, cond, target_h in sp_low_plan:
        chosen = None
        for binfo in rank_blocks(prefer_high=False, prefer_low=True):
            bid = binfo["block_id"]
            if bid in used_sp_low or binfo["macroslope"] != macro:
                continue
            cands = collect_candidates(
                binfo, dem, slope, asp_cos, cos_i, cond, gt, test_union_buf90, existing_union,
                pers_union, osm_union, all_pts, sp_low_pts, min_dist_all=250.0, min_dist_same=500.0,
            )
            if not cands:
                continue
            # For N slopes, prefer lower cos_i (more shaded forest)
            cands.sort(
                key=lambda c: c["gpx_pen"] + abs(c["elev_m"] - target_h) * 3.0 + (c["cos_i"] * 600.0 if asp_lbl == "N" else 0.0)
            )
            chosen = (binfo, cands[0])
            break
        assert chosen is not None, f"No candidate for SP-{sp_idx:02d}"
        binfo, cand = chosen
        used_sp_low.add(binfo["block_id"])
        all_pts.append(cand["pt"])
        sp_low_pts.append(cand["pt"])
        tid = f"SP-{sp_idx:02d}"
        shade_note = "затенённый N-склон" if asp_lbl == "N" else "S-склон"
        pins.append(
            make_pin(
                order_num, "1_CRITICAL", tid, "HN_spruce_low", 0, "spruce", binfo, cand,
                f"{order_num:02d} {tid} смерека {cand['elev_m']}м {cand['aspect_ns']}",
                f"Нижний ельник (0/spruce, {cand['elev_m']} м, {shade_note}) — убирает 21.6% ложного жерепа в 1200–1400 м; обведи >=3x3 клеток чистого леса",
            )
        )
        order_num += 1
        sp_idx += 1

    # 2. HN_spruce_upper (SP-09..SP-12): 4 pins in 1495-1595m (2 north / 2 south macroslope, 2 N / 2 S aspect)
    cond_sp_up_n = (dem >= 1495.0) & (dem <= 1595.0) & (slope <= 24.0) & (asp_cos >= 0.20) & (sp_up_win >= 0.99)
    cond_sp_up_s = (dem >= 1495.0) & (dem <= 1595.0) & (slope <= 24.0) & (asp_cos <= -0.20) & (sp_up_win >= 0.99)
    used_sp_up: set[int] = set()
    sp_up_pts: list[Point] = []
    for macro, cond in (("north", cond_sp_up_n), ("south", cond_sp_up_s), ("north", cond_sp_up_s), ("south", cond_sp_up_n)):
        chosen = None
        for binfo in rank_blocks(prefer_high=True):
            bid = binfo["block_id"]
            if bid in used_sp_up or binfo["macroslope"] != macro:
                continue
            cands = collect_candidates(
                binfo, dem, slope, asp_cos, cos_i, cond, gt, test_union_buf90, existing_union,
                pers_union, osm_union, all_pts, sp_up_pts, min_dist_all=250.0, min_dist_same=500.0,
            )
            if not cands:
                continue
            cands.sort(key=lambda c: c["gpx_pen"] + abs(c["elev_m"] - 1540.0) * 4.0 + c["slope_deg"] * 8.0)
            chosen = (binfo, cands[0])
            break
        assert chosen is not None, f"No candidate for SP-{sp_idx:02d}"
        binfo, cand = chosen
        used_sp_up.add(binfo["block_id"])
        all_pts.append(cand["pt"])
        sp_up_pts.append(cand["pt"])
        tid = f"SP-{sp_idx:02d}"
        pins.append(
            make_pin(
                order_num, "1_CRITICAL", tid, "HN_spruce_upper", 0, "spruce", binfo, cand,
                f"{order_num:02d} {tid} верх.ельник {cand['elev_m']}м {cand['aspect_ns']}",
                f"Верхняя граница ельника (0/spruce, {cand['elev_m']} м, {cand['aspect_ns']}-склон) — проверь Google+Esri и отдели высокие смереки от жерепа",
            )
        )
        order_num += 1
        sp_idx += 1

    # 3. HN_meadow_high (MD-01..MD-06): 6 pins in 1520-1880m (3 N / 3 S local aspect, 3 north / 3 south macroslope)
    cond_md_n = (dem >= 1520.0) & (dem <= 1880.0) & (slope <= 18.0) & (asp_cos >= 0.35) & (mead_win >= 0.75)
    cond_md_s = (dem >= 1520.0) & (dem <= 1880.0) & (slope <= 18.0) & (asp_cos <= -0.35) & (mead_win >= 0.75)
    md_plan = [
        ("north", cond_md_n, 1640.0),
        ("south", cond_md_s, 1660.0),
        ("north", cond_md_n, 1770.0),
        ("south", cond_md_s, 1780.0),
        ("north", cond_md_s, 1690.0),
        ("south", cond_md_n, 1630.0),
    ]
    used_md: set[int] = set()
    md_pts: list[Point] = []
    for idx, (macro, cond, target_h) in enumerate(md_plan, start=1):
        chosen = None
        for binfo in rank_blocks(prefer_high=True):
            bid = binfo["block_id"]
            if bid in used_md or binfo["macroslope"] != macro:
                continue
            cands = collect_candidates(
                binfo, dem, slope, asp_cos, cos_i, cond, gt, test_union_buf90, existing_union,
                pers_union, osm_union, all_pts, md_pts, min_dist_all=250.0, min_dist_same=500.0,
            )
            if not cands:
                continue
            cands.sort(key=lambda c: c["gpx_pen"] + abs(c["elev_m"] - target_h) * 2.0 + c["slope_deg"] * 15.0)
            chosen = (binfo, cands[0])
            break
        assert chosen is not None, f"No candidate for MD-{idx:02d}"
        binfo, cand = chosen
        used_md.add(binfo["block_id"])
        all_pts.append(cand["pt"])
        md_pts.append(cand["pt"])
        tid = f"MD-{idx:02d}"
        pins.append(
            make_pin(
                order_num, "1_CRITICAL", tid, "HN_meadow_high", 0, "meadow/blueberry", binfo, cand,
                f"{order_num:02d} {tid} полонина {cand['elev_m']}м {cand['aspect_ns']}",
                f"Высокогорная полонина / черничник (0, {cand['elev_m']} м, {cand['aspect_ns']}-склон); если виден тёмный ковёр черничника — ставь subtype=blueberry",
            )
        )
        order_num += 1

    # 4. HN_scree_high (SC-01..SC-05): 5 pins in 1580-1950m, steep >=28° (3 north / 2 south macroslope)
    cond_scree = (dem >= 1580.0) & (dem <= 1960.0) & (slope >= 28.0) & (slope_mean3 >= 24.0)
    used_sc: set[int] = set()
    sc_pts: list[Point] = []
    sc_pref = [66, 72, 59, 79, 35, 65, 58, 95, 47, 34, 67, 19, 31]
    sc_ordered = [blocks_by_id[b] for b in sc_pref if b in blocks_by_id] + [
        b for b in rank_blocks(prefer_high=True) if b["block_id"] not in sc_pref
    ]
    for idx, macro in enumerate(("north", "south", "north", "south", "north"), start=1):
        chosen = None
        for binfo in sc_ordered:
            bid = binfo["block_id"]
            if bid in used_sc or binfo["macroslope"] != macro:
                continue
            cands = collect_candidates(
                binfo, dem, slope, asp_cos, cos_i, cond_scree, gt, test_union_buf90, existing_union,
                pers_union, osm_union, all_pts, sc_pts, min_dist_all=250.0, min_dist_same=500.0,
            )
            if not cands:
                continue
            cands.sort(key=lambda c: c["gpx_pen"] - c["slope_deg"] * 18.0 - max(0, c["elev_m"] - 1650) * 0.8)
            chosen = (binfo, cands[0])
            break
        assert chosen is not None, f"No candidate for SC-{idx:02d}"
        binfo, cand = chosen
        used_sc.add(binfo["block_id"])
        all_pts.append(cand["pt"])
        sc_pts.append(cand["pt"])
        tid = f"SC-{idx:02d}"
        pins.append(
            make_pin(
                order_num, "1_CRITICAL", tid, "HN_scree_high", 0, "scree", binfo, cand,
                f"{order_num:02d} {tid} осыпь {cand['elev_m']}м {cand['aspect_ns']}",
                f"Высокогорная осыпь / камни (0/scree, {cand['elev_m']} м, укл {cand['slope_deg']:.0f}°); обведи чистый камень >=2x2 клеток",
            )
        )
        order_num += 1

    # 5. HN_shadow_high (SH-01..SH-04): 4 pins in 1500-1900m, low cos_i <= 0.58 on steep N cirques
    cond_shadow = (dem >= 1500.0) & (dem <= 1900.0) & (asp_cos >= 0.45) & (slope >= 22.0) & (cos_i <= 0.58)
    used_sh: set[int] = set()
    sh_pts: list[Point] = []
    for idx in range(1, 5):
        chosen = None
        for binfo in rank_blocks(prefer_high=True):
            bid = binfo["block_id"]
            if bid in used_sh:
                continue
            cands = collect_candidates(
                binfo, dem, slope, asp_cos, cos_i, cond_shadow, gt, test_union_buf90, existing_union,
                pers_union, osm_union, all_pts, sh_pts, min_dist_all=250.0, min_dist_same=500.0,
            )
            if not cands:
                continue
            # Strongly favor deepest topographic shade (lowest cos_i) near GPX
            cands.sort(key=lambda c: c["cos_i"] * 3000.0 + c["gpx_pen"] * 0.4)
            chosen = (binfo, cands[0])
            break
        assert chosen is not None, f"No candidate for SH-{idx:02d}"
        binfo, cand = chosen
        used_sh.add(binfo["block_id"])
        all_pts.append(cand["pt"])
        sh_pts.append(cand["pt"])
        tid = f"SH-{idx:02d}"
        pins.append(
            make_pin(
                order_num, "1_CRITICAL", tid, "HN_shadow_high", 0, "shadow", binfo, cand,
                f"{order_num:02d} {tid} тень {cand['elev_m']}м (Esri!)",
                f"Тень северного кара (0/shadow, cos_i={cand['cos_i']:.2f}): сними галочку Google -> проверь на Esri! Обведи ТОЛЬКО если на Esri НЕ жереп (луг/камни/смерека)",
            )
        )
        order_num += 1

    # 6. ZH_low_couloir (ZL-01..ZL-05): 5 pins in cold couloirs 1360-1495m near high zherep ridges
    cond_couloir = (dem >= 1360.0) & (dem <= 1495.0) & (asp_cos >= 0.35) & (slope >= 10.0) & (slope <= 28.0)
    used_zl: set[int] = set()
    zl_pts: list[Point] = []
    zl_pref = [47, 35, 48, 59, 65, 81, 66, 79, 58, 96, 74, 19]
    zl_ordered = [blocks_by_id[b] for b in zl_pref if b in blocks_by_id] + [
        b for b in rank_blocks(prefer_high=True) if b["block_id"] not in zl_pref
    ]
    for idx in range(1, 6):
        chosen = None
        for binfo in zl_ordered:
            bid = binfo["block_id"]
            if bid in used_zl:
                continue
            cands = collect_candidates(
                binfo, dem, slope, asp_cos, cos_i, cond_couloir, gt, test_union_buf90, existing_union,
                pers_union, osm_union, all_pts, zl_pts, min_dist_all=250.0, min_dist_same=500.0,
            )
            if not cands:
                continue
            cands.sort(key=lambda c: c["gpx_pen"] + abs(c["elev_m"] - 1445.0) * 3.0 + c["cos_i"] * 400.0)
            chosen = (binfo, cands[0])
            break
        assert chosen is not None, f"No candidate for ZL-{idx:02d}"
        binfo, cand = chosen
        used_zl.add(binfo["block_id"])
        all_pts.append(cand["pt"])
        zl_pts.append(cand["pt"])
        tid = f"ZL-{idx:02d}"
        pins.append(
            make_pin(
                order_num, "1_CRITICAL", tid, "ZH_low_couloir", 1, "pinus_mugo", binfo, cand,
                f"{order_num:02d} {tid} кулуар {cand['elev_m']}м N",
                f"Холодный кулуар <1500 м ({cand['elev_m']} м, N-склон): если есть жереп — обведи 1/pinus_mugo; если чистый лес — обведи 0/spruce (оба полезны!)",
            )
        )
        order_num += 1

    wave1_pins = list(pins)
    assert len(wave1_pins) == 32, f"Expected 32 Wave 1 pins, got {len(wave1_pins)}"

    # =========================================================================
    # WAVE 2 (2_EXPAND): 44 pins (4 alnus checks + 40 main zherep expansion)
    # =========================================================================

    # 7. ALNUS_check (AL-01..AL-04): 4 moist stream-gully pins in 1320-1620m (2 north / 2 south)
    cond_alnus = (dem >= 1320.0) & (dem <= 1620.0) & water_near & (slope >= 8.0) & (slope <= 30.0)
    used_al: set[int] = set()
    al_pts: list[Point] = []
    for idx, macro in enumerate(("north", "south", "north", "south"), start=1):
        chosen = None
        for binfo in rank_blocks(prefer_high=True):
            bid = binfo["block_id"]
            if bid in used_al or binfo["macroslope"] != macro:
                continue
            cands = collect_candidates(
                binfo, dem, slope, asp_cos, cos_i, cond_alnus, gt, test_union_buf90, existing_union,
                pers_union, osm_union, all_pts, al_pts, min_dist_all=200.0, min_dist_same=500.0,
            )
            if not cands:
                continue
            cands.sort(key=lambda c: c["gpx_pen"] + abs(c["elev_m"] - 1470.0) * 2.5)
            chosen = (binfo, cands[0])
            break
        assert chosen is not None, f"No candidate for AL-{idx:02d}"
        binfo, cand = chosen
        used_al.add(binfo["block_id"])
        all_pts.append(cand["pt"])
        al_pts.append(cand["pt"])
        tid = f"AL-{idx:02d}"
        pins.append(
            make_pin(
                order_num, "2_EXPAND", tid, "ALNUS_check", 2, "alnus", binfo, cand,
                f"{order_num:02d} {tid} ольха? {cand['elev_m']}м",
                f"Сырой ручей/кулуар ({cand['elev_m']} м): если уверенно видна зелёная ольха (2/alnus) — обведи; если нет — пропусти (зафиксируем решение по alnus)",
            )
        )
        order_num += 1

    # 8. ZHEREP_main (ZH-01..ZH-40): 40 pins across the 24 priority train blocks
    cond_zh = (dem >= 1520.0) & (dem <= 1780.0) & (slope >= 6.0) & (slope <= 30.0) & (zh_win >= 0.99)
    zh_pts: list[Point] = []
    zh_idx = 1
    priority_ids = P1_IDS + P2_IDS + P3_IDS + P4_IDS
    for bid in priority_ids:
        binfo = blocks_by_id[bid]
        quota = ZH_QUOTAS[bid]
        local_aspects: list[str] = []
        for slot in range(quota):
            chosen_cand = None
            for d_same, d_all in ((450.0, 220.0), (300.0, 180.0), (180.0, 140.0)):
                cands = collect_candidates(
                    binfo, dem, slope, asp_cos, cos_i, cond_zh, gt, test_union_buf90, existing_union,
                    pers_union, osm_union, all_pts, zh_pts, min_dist_all=d_all, min_dist_same=d_same,
                )
                if not cands:
                    continue
                want_opp = ("S" if local_aspects[-1] == "N" else "N") if local_aspects else None
                cands.sort(
                    key=lambda c: c["gpx_pen"]
                    + (0.0 if (want_opp is None or c["aspect_ns"] == want_opp) else 350.0)
                    + abs(c["elev_m"] - 1645.0) * 1.2
                    + abs(c["slope_deg"] - 17.0) * 10.0
                )
                chosen_cand = cands[0]
                break
            if chosen_cand is None:
                cond_zh_soft = (dem >= 1500.0) & (dem <= 1800.0) & (slope >= 4.0) & (slope <= 34.0)
                cands = collect_candidates(
                    binfo, dem, slope, asp_cos, cos_i, cond_zh_soft, gt, test_union_buf90, existing_union,
                    pers_union, osm_union, all_pts, zh_pts, min_dist_all=120.0, min_dist_same=180.0,
                )
                assert cands, f"No ZH candidate in block {bid} slot {slot + 1}"
                cands.sort(key=lambda c: c["gpx_pen"] + abs(c["elev_m"] - 1645.0) * 1.5)
                chosen_cand = cands[0]

            all_pts.append(chosen_cand["pt"])
            zh_pts.append(chosen_cand["pt"])
            local_aspects.append(chosen_cand["aspect_ns"])
            tid = f"ZH-{zh_idx:02d}"
            pins.append(
                make_pin(
                    order_num, "2_EXPAND", tid, "ZHEREP_main", 1, "pinus_mugo", binfo, chosen_cand,
                    f"{order_num:02d} {tid} жереп {chosen_cand['elev_m']}м {chosen_cand['aspect_ns']}",
                    f"Жереп (1/pinus_mugo, блок #{bid} {binfo['near_peak']}, {chosen_cand['aspect_ns']}-склон); обведи чистый массив >=3x3 клеток рядом с точкой",
                )
            )
            order_num += 1
            zh_idx += 1

    # Strict safety & zero-leakage assertions
    assert len(pins) == 76, f"Expected 76 total pins, got {len(pins)}"
    assert len(wave1_pins) == 32
    assert sum(1 for p in pins if p["wave"] == "2_EXPAND") == 44

    min_d_test = float("inf")
    min_d_exist = float("inf")
    min_d_pair = float("inf")
    for i, pin in enumerate(pins):
        pt = pin["geom"]
        assert train_union.contains(pt), f"{pin['todo_id']} outside train!"
        dt = float(pt.distance(test_union))
        assert dt >= 90.0, f"{pin['todo_id']} too close to test ({dt:.1f} m)"
        min_d_test = min(min_d_test, dt)
        if existing_union is not None:
            assert not existing_union.contains(pt), f"{pin['todo_id']} inside existing polygon!"
            min_d_exist = min(min_d_exist, float(pt.distance(existing_union)))
        for j in range(i + 1, len(pins)):
            min_d_pair = min(min_d_pair, float(pt.distance(pins[j]["geom"])))

    write_gpkg(OUT_ALL_PINS_GPKG, "todo_labeling_pins_v2", pins)
    write_gpkg(OUT_WAVE1_GPKG, "todo_wave1_critical_32", wave1_pins)
    print(f"[OK] Saved all v2 pins: {OUT_ALL_PINS_GPKG} ({len(pins)} pins)")
    print(f"[OK] Saved Wave 1 pins: {OUT_WAVE1_GPKG} ({len(wave1_pins)} pins)")

    render_overview_png(dem, gt, all_blocks, polys, peaks, pers_tracks, pins)

    print("\n=== SAFETY & LEAKAGE CHECK (0 LEAKS) ===")
    print(f"  Total pins: {len(pins)} (Wave 1 critical: 32 | Wave 2 expand: 44)")
    print(f"  Min dist to TEST blocks:      {min_d_test:.1f} m (threshold >= 90 m)")
    print(f"  Min dist to existing polys:   {min_d_exist:.1f} m (threshold >= 150 m)")
    print(f"  Min pin-to-pin spacing:       {min_d_pair:.1f} m")

    print("\n=== BREAKDOWN BY TARGET GROUP ===")
    for grp in (
        "HN_spruce_low", "HN_spruce_upper", "HN_meadow_high",
        "HN_scree_high", "HN_shadow_high", "ZH_low_couloir",
        "ALNUS_check", "ZHEREP_main",
    ):
        sub = [p for p in pins if p["target_group"] == grp]
        elevs = [p["elev_m"] for p in sub]
        ms = Counter(p["macroslope"] for p in sub)
        asp = Counter(p["aspect_ns"] for p in sub)
        gpxc = Counter(p["gpx_near"] for p in sub)
        print(
            f"  {grp:<16s} [{sub[0]['wave']:<10s}]: n={len(sub):2d} | blocks={len(set(p['block_id'] for p in sub)):2d} | "
            f"h={min(elevs)}..{max(elevs)} m | macro N/S={ms['north']}/{ms['south']} | "
            f"asp N/S={asp['N']}/{asp['S']} | gpx={dict(gpxc)}"
        )

    print("\n=== WAVE 1 CRITICAL 32 PINS ===")
    for p in wave1_pins:
        print(
            f"  {p['order_num']:02d} | {p['todo_id']:<5s} | {p['target_group']:<15s} | blk #{p['block_id']:3d} ({p['macroslope']:5s}) | "
            f"{p['elev_m']} m | slp={p['slope_deg']:4.1f}° | cos_i={p['cos_i']:.2f} | {p['aspect_ns']} | {p['near_peak']}"
        )


if __name__ == "__main__":
    main()
