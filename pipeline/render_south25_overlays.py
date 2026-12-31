"""Pre-render EPSG:3857 PNG overlays (via gdalwarp) for Chornohora+ south25 (1666x1133).

Runs INSIDE the sandbox under PyQGIS Python:
  PROJ_DATA=/Applications/QGIS-final-4_4_0.app/Contents/Resources/qgis/proj \
  GDAL_DATA=/Applications/QGIS-final-4_4_0.app/Contents/Resources/qgis/gdal \
  QT_QPA_PLATFORM=offscreen MPLCONFIGDIR=/tmp/mpl_cache \
  /Applications/QGIS-final-4_4_0.app/Contents/MacOS/python pipeline/render_south25_overlays.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parent.parent)
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from pipeline.render_step2_artifacts import array_to_rgba_geotiff, warp_to_3857_png

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREVIEW_DIR = PROJECT_ROOT / "experiments" / "south25_step2_preview"
ART_DIR = PROJECT_ROOT / "data" / "artifacts" / "south25"

PROB_TIF = PREVIEW_DIR / "p_zherep_v0_6.tif"
UNC_TIF = PREVIEW_DIR / "unc_ens_v0_6.tif"

OUT_PROB_PNG = ART_DIR / "p_zherep_v0_6_3857.png"
OUT_UNC_PNG = ART_DIR / "unc_ens_v0_6_3857.png"
OUT_BOUNDS_JSON = ART_DIR / "overlays_v0_6_bounds.json"


def main() -> None:
    ART_DIR.mkdir(parents=True, exist_ok=True)
    for src in (PROB_TIF, UNC_TIF):
        if not src.exists():
            raise FileNotFoundError(f"Missing GeoTIFF: {src}. Run pipeline/build_south25_ml.py first.")

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        p_rgba = td_p / "p_rgba.tif"
        u_rgba = td_p / "u_rgba.tif"
        array_to_rgba_geotiff(PROB_TIF, p_rgba, cmap_name="YlOrRd", vmin=0.05, vmax=0.95, alpha_thr=0.05)
        array_to_rgba_geotiff(UNC_TIF, u_rgba, cmap_name="viridis", vmin=0.03, vmax=0.25, alpha_thr=0.03)
        b_p = warp_to_3857_png(p_rgba, OUT_PROB_PNG)
        b_u = warp_to_3857_png(u_rgba, OUT_UNC_PNG)

    bounds = {
        "version": "south25-v0.6-s2only-zeroshot-preview",
        "p_zherep": b_p,
        "unc_ens": b_u,
    }
    OUT_BOUNDS_JSON.write_text(json.dumps(bounds, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] PNG EPSG:3857: {OUT_PROB_PNG.name} ({b_p['size_kb']} KB), {OUT_UNC_PNG.name} ({b_u['size_kb']} KB)")
    print(f"[OK] Bounds JSON:   {OUT_BOUNDS_JSON}")


if __name__ == "__main__":
    main()
