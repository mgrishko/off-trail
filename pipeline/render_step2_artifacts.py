"""Pre-render EPSG:3857 PNG overlays (via gdalwarp) and 4 Step 2 scientific figures.

Runs INSIDE the sandbox under PyQGIS Python:
  PROJ_DATA=/Applications/QGIS-final-4_4_0.app/Contents/Resources/qgis/proj
  GDAL_DATA=/Applications/QGIS-final-4_4_0.app/Contents/Resources/qgis/gdal
  QT_QPA_PLATFORM=offscreen MPLCONFIGDIR=/tmp/mpl_cache
  /Applications/QGIS-final-4_4_0.app/Contents/MacOS/python pipeline/render_step2_artifacts.py

WARNING: p_zherep_v0_6_3857.png and unc_ens_v0_6_3857.png are intended for Leaflet (Step 5);
do NOT open them before blind labeling of the test set is complete!

[RU]
Предрендер PNG-оверлеев EPSG:3857 (через gdalwarp) и 4 научных графиков Шага 2.

Запускается ВНУТРИ sandbox под PyQGIS Python:
  PROJ_DATA=/Applications/QGIS-final-4_4_0.app/Contents/Resources/qgis/proj
  GDAL_DATA=/Applications/QGIS-final-4_4_0.app/Contents/Resources/qgis/gdal
  QT_QPA_PLATFORM=offscreen MPLCONFIGDIR=/tmp/mpl_cache
  /Applications/QGIS-final-4_4_0.app/Contents/MacOS/python pipeline/render_step2_artifacts.py

ВНИМАНИЕ: p_zherep_v0_6_3857.png и unc_ens_v0_6_3857.png предназначены для Leaflet (Шаг 5);
НЕ открывать их до завершения слепой разметки теста!
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from osgeo import gdal, osr

gdal.UseExceptions()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREVIEW_DIR = PROJECT_ROOT / "experiments" / "step2_preview"
ART_DIR = PROJECT_ROOT / "data" / "artifacts"

REPORT_JSON = PREVIEW_DIR / "step2_preview_report.json"
PROB_TIF = PREVIEW_DIR / "p_zherep_v0_6.tif"
UNC_TIF = PREVIEW_DIR / "unc_ens_v0_6.tif"

OUT_PROB_PNG = ART_DIR / "p_zherep_v0_6_3857.png"
OUT_UNC_PNG = ART_DIR / "unc_ens_v0_6_3857.png"
OUT_BOUNDS_JSON = ART_DIR / "overlays_v0_6_bounds.json"

GDALWARP = "/Applications/QGIS-final-4_4_0.app/Contents/MacOS/gdalwarp"


def array_to_rgba_geotiff(src_tif: Path, dst_tif: Path, cmap_name: str, vmin: float, vmax: float, alpha_thr: float) -> None:
    ds = gdal.Open(str(src_tif), gdal.GA_ReadOnly)
    arr = ds.GetRasterBand(1).ReadAsArray().astype(np.float32)
    gt = ds.GetGeoTransform()
    proj = ds.GetProjection()
    h, w = arr.shape
    ds = None

    norm = np.clip((arr - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    cmap = plt.get_cmap(cmap_name)
    rgba = (cmap(norm) * 255.0).astype(np.uint8)
    # Transparency: fully transparent background below threshold, smooth visibility ramp above it
    # [RU] Прозрачность: полностью прозрачный фон ниже порога, плавная видимость выше
    alpha = np.where(arr >= alpha_thr, np.clip(90.0 + norm * 145.0, 0.0, 235.0), 0.0).astype(np.uint8)
    rgba[..., 3] = alpha

    drv = gdal.GetDriverByName("GTiff")
    out = drv.Create(str(dst_tif), w, h, 4, gdal.GDT_Byte, options=["COMPRESS=DEFLATE"])
    out.SetGeoTransform(gt)
    out.SetProjection(proj)
    for b in range(4):
        band = out.GetRasterBand(b + 1)
        band.WriteArray(rgba[..., b])
        band.SetColorInterpretation(
            [gdal.GCI_RedBand, gdal.GCI_GreenBand, gdal.GCI_BlueBand, gdal.GCI_AlphaBand][b]
        )
    out.FlushCache()
    out = None


def warp_to_3857_png(src_rgba_tif: Path, dst_png: Path) -> dict:
    with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as tmp_f:
        tmp_3857 = Path(tmp_f.name)
    try:
        cmd_tif = [
            GDALWARP, "-overwrite",
            "-t_srs", "EPSG:3857",
            "-r", "bilinear",
            str(src_rgba_tif), str(tmp_3857),
        ]
        subprocess.run(cmd_tif, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        # Extract exact EPSG:3857 -> EPSG:4326 bounds for Leaflet L.imageOverlay
        # [RU] Получаем точные границы EPSG:3857 -> EPSG:4326 для Leaflet L.imageOverlay
        ds = gdal.Open(str(tmp_3857), gdal.GA_ReadOnly)
        gt = ds.GetGeoTransform()
        w, h = ds.RasterXSize, ds.RasterYSize
        ds = None

        minx, maxy = gt[0], gt[3]
        maxx = minx + w * gt[1]
        miny = maxy + h * gt[5]

        src_srs = osr.SpatialReference()
        src_srs.ImportFromEPSG(3857)
        dst_srs = osr.SpatialReference()
        dst_srs.ImportFromEPSG(4326)
        dst_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        ct = osr.CoordinateTransformation(src_srs, dst_srs)
        west, south, _ = ct.TransformPoint(minx, miny)
        east, north, _ = ct.TransformPoint(maxx, maxy)

        # Export to PNG via CreateCopy (gdal_translate equivalent)
        # [RU] Перевод в PNG (без лишнего aux.xml? gdal_translate через CreateCopy)
        src_ds = gdal.Open(str(tmp_3857), gdal.GA_ReadOnly)
        png_drv = gdal.GetDriverByName("PNG")
        out_png = png_drv.CreateCopy(str(dst_png), src_ds, strict=0)
        out_png = None
        src_ds = None
        # Remove sidecar .aux.xml file if created next to the PNG
        # [RU] Удаляем побочный .aux.xml, если создался рядом с PNG
        aux = dst_png.with_suffix(".png.aux.xml")
        if aux.exists():
            aux.unlink()

        return {
            "file": dst_png.name,
            "width_px": w,
            "height_px": h,
            "size_kb": round(dst_png.stat().st_size / 1024.0, 1),
            "crs": "EPSG:3857",
            "leaflet_bounds_4326": [[round(south, 6), round(west, 6)], [round(north, 6), round(east, 6)]],
            "bounds_3857": [round(minx, 2), round(miny, 2), round(maxx, 2), round(maxy, 2)],
        }
    finally:
        if tmp_3857.exists():
            tmp_3857.unlink()


def render_overlays() -> dict:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        p_rgba = td_p / "p_rgba.tif"
        u_rgba = td_p / "u_rgba.tif"
        array_to_rgba_geotiff(PROB_TIF, p_rgba, cmap_name="YlOrRd", vmin=0.05, vmax=0.95, alpha_thr=0.05)
        array_to_rgba_geotiff(UNC_TIF, u_rgba, cmap_name="viridis", vmin=0.03, vmax=0.25, alpha_thr=0.03)
        b_p = warp_to_3857_png(p_rgba, OUT_PROB_PNG)
        b_u = warp_to_3857_png(u_rgba, OUT_UNC_PNG)

    bounds = {
        "version": "v0.6-s2only-preview",
        "p_zherep": b_p,
        "unc_ens": b_u,
    }
    OUT_BOUNDS_JSON.write_text(json.dumps(bounds, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] PNG EPSG:3857: {OUT_PROB_PNG.name} ({b_p['size_kb']} KB), {OUT_UNC_PNG.name} ({b_u['size_kb']} KB)")
    print(f"[OK] Bounds JSON:   {OUT_BOUNDS_JSON}")
    return bounds


def render_figures(report: dict) -> None:
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#f8fafc",
        "axes.edgecolor": "#94a3b8",
        "axes.grid": True,
        "grid.color": "#cbd5e1",
        "grid.alpha": 0.6,
        "font.size": 9.5,
    })

    # Fig 1: Random vs Spatial CV (PR-AUC and F2)
    # [RU] Fig 1: Random vs Spatial CV (PR-AUC и F2)
    models = report["models_cv"]
    names = ["Rule-based", "LogReg (L2)", "RandomForest", "CatBoost"]
    full_names = [
        "Rule-based Baseline",
        "LogReg (L2)",
        "RandomForest",
        next(r["model"] for r in models if r["model"].startswith("CatBoost")),
    ]
    def get_metric(mname: str, cv: str, key: str) -> float:
        for r in models:
            if r["model"] == mname and r["cv"] == cv:
                val = r.get(key)
                return float(val) if val is not None else np.nan
        return np.nan

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=160)
    x = np.arange(len(names))
    w = 0.34
    for ax, key, title in zip(axes, ("pr_auc", "f2"), ("PR-AUC (Spatial vs Random CV)", "F2-score (Spatial vs Random CV)")):
        sp = [get_metric(fn, "Spatial", key) for fn in full_names]
        rn = [get_metric(fn, "Random", key) for fn in full_names]
        b1 = ax.bar(x - w / 2, sp, width=w, color="#0284c7", label="Spatial GroupKFold")
        b2 = ax.bar(x + w / 2, rn, width=w, color="#f59e0b", alpha=0.88, label="Random StratifiedKFold")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                if np.isfinite(h):
                    ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=12)
        ax.set_ylim(0.5, 1.09)
        ax.set_title(title, fontweight="bold")
        if key == "pr_auc":
            base_r = report["data_summary"]["base_rate"]
            ax.axhline(base_r, color="#ef4444", linestyle="--", linewidth=1.0, label=f"Base rate ({base_r:.2f})")
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle(
        f"Step 2 (preview, S2-only, n={report['data_summary']['n_polygons_used']} polygons): Random CV vs Spatial CV",
        fontweight="bold", fontsize=11.5,
    )
    plt.tight_layout()
    fig.savefig(str(PREVIEW_DIR / "fig1_random_vs_spatial_cv.png"), dpi=160)
    plt.close(fig)

    # Fig 2: 6-step Ablation Study (PR-AUC and Log-Loss)
    # [RU] Fig 2: 6-step Ablation Study (PR-AUC и Log-Loss)
    abl = report["ablation_spatial"]
    labels = [r["step"] for r in abl]
    prs = [r["pr_auc"] for r in abl]
    lls = [r["log_loss"] for r in abl]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=160)
    ya = np.arange(len(labels))[::-1]
    colors = ["#94a3b8", "#0ea5e9", "#f97316", "#f59e0b", "#64748b", "#10b981"]

    axes[0].barh(ya, prs, color=colors, height=0.62)
    for y_i, v in zip(ya, prs):
        axes[0].text(v + 0.008, y_i, f"{v:.4f}", va="center", fontsize=8.2, fontweight="bold")
    axes[0].set_yticks(ya)
    axes[0].set_yticklabels(labels)
    axes[0].set_xlim(0.7, 1.055)
    axes[0].set_title("Spatial PR-AUC (higher is better)", fontweight="bold")

    axes[1].barh(ya, lls, color=colors, height=0.62)
    for y_i, v in zip(ya, lls):
        axes[1].text(v + 0.008, y_i, f"{v:.4f}", va="center", fontsize=8.2, fontweight="bold")
    axes[1].set_yticks(ya)
    axes[1].set_yticklabels([""] * len(labels))
    axes[1].set_xlim(0.0, max(lls) * 1.25)
    axes[1].set_title("Spatial OOF Log-Loss before Platt (lower is better)", fontweight="bold")

    fig.suptitle(
        "Feature Ablation (CatBoost, Spatial GroupKFold): FABDEM Confounding and S2-only Advantage",
        fontweight="bold", fontsize=11.5,
    )
    plt.tight_layout()
    fig.savefig(str(PREVIEW_DIR / "fig2_ablation_study.png"), dpi=160)
    plt.close(fig)

    # Fig 3: Learning Curve (25/50/75/100%)
    lc = report["learning_curve_spatial"]
    fracs = [int(r["frac"].replace("%", "")) for r in lc]
    pr_m = [r["pr_auc_mean"] for r in lc]
    pr_s = [r["pr_auc_std"] or 0.0 for r in lc]
    f2_m = [r["f2_mean"] for r in lc]

    fig, ax = plt.subplots(figsize=(7.4, 4.4), dpi=160)
    ax.errorbar(fracs, pr_m, yerr=pr_s, marker="o", linewidth=2.0, capsize=5, color="#0284c7", label="Spatial PR-AUC (±std)")
    ax.plot(fracs, f2_m, marker="s", linewidth=1.8, linestyle="--", color="#10b981", label="Spatial F2-score")
    for fx, pm, npoly in zip(fracs, pr_m, [r["mean_polys"] for r in lc]):
        ax.text(fx, pm + 0.025, f"{pm:.3f}\n(~{npoly:.0f} polys)", ha="center", fontsize=7.6)
    ax.set_xticks(fracs)
    ax.set_xticklabels([f"{f}%" for f in fracs])
    ax.set_ylim(0.35, 1.08)
    ax.set_xlabel("Fraction of training polygons")
    ax.set_ylabel("Spatial CV metric")
    ax.set_title("CatBoost Learning Curve (S2-only, Spatial GroupKFold)", fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(str(PREVIEW_DIR / "fig3_learning_curve.png"), dpi=160)
    plt.close(fig)

    # Fig 4: 5-bin Reliability Diagram (Raw vs OOF Platt, no ECE)
    # [RU] Fig 4: 5-bin Reliability Diagram (Raw vs OOF Platt, без ECE)
    cal = report["calibration"]
    rb = cal["reliability_5bin_before"]
    ra = cal["reliability_5bin_after"]

    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=160)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#475569", linewidth=1.2, label="Perfect calibration")
    bx_b = [r["mean_pred"] for r in rb if r["n"] > 0]
    by_b = [r["emp_rate"] for r in rb if r["n"] > 0]
    bx_a = [r["mean_pred"] for r in ra if r["n"] > 0]
    by_a = [r["emp_rate"] for r in ra if r["n"] > 0]
    ax.plot(bx_b, by_b, marker="o", linewidth=1.8, color="#f97316",
            label=f"Raw OOF (LL={cal['before']['log_loss']:.4f}, Brier={cal['before']['brier']:.4f})")
    ax.plot(bx_a, by_a, marker="s", linewidth=2.0, color="#0284c7",
            label=f"Platt OOF (LL={cal['after']['log_loss']:.4f}, Brier={cal['after']['brier']:.4f})")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed class-1 fraction")
    ax.set_title("CatBoost S2-only Calibration (5 bins, no ECE)", fontweight="bold")
    ax.legend(fontsize=8.3, loc="upper left")
    plt.tight_layout()
    fig.savefig(str(PREVIEW_DIR / "fig4_calibration_reliability.png"), dpi=160)
    plt.close(fig)

    print("[OK] Generated 4 figures: fig1..fig4 in", PREVIEW_DIR)


def main() -> None:
    report = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    render_overlays()
    render_figures(report)


if __name__ == "__main__":
    main()
