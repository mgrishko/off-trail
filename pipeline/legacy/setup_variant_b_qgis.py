"""Add the leakage-free Variant B layer (9 HN pins) directly to the working chornohora_labeling.qgz.

Does NOT modify or create polygons in train_polygons_pilot.gpkg or test_cells_blind_150.gpkg!
Creates a backup at data/qgis/chornohora_labeling_v3_backup.qgz before overwriting (if absent).
Does NOT read test_cells_strata_key.csv, p_zherep_pilot.tif, unc_ens_pilot.tif, or ML/S2/ESA rasters.

[RU]
Добавление чистого слоя Варианта B (9 точек HN) прямо в рабочий chornohora_labeling.qgz.

Не изменяет и не создаёт полигоны в train_polygons_pilot.gpkg или test_cells_blind_150.gpkg!
Перед перезаписью делает резервную копию data/qgis/chornohora_labeling_v3_backup.qgz (если её нет).
Не читает test_cells_strata_key.csv, p_zherep_pilot.tif, unc_ens_pilot.tif и растры ML/S2/ESA.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from osgeo import ogr, osr
from qgis.PyQt.QtGui import QColor
from qgis.core import (
    Qgis,
    QgsApplication,
    QgsCategorizedSymbolRenderer,
    QgsCoordinateReferenceSystem,
    QgsProject,
    QgsRasterLayer,
    QgsRectangle,
    QgsReferencedRectangle,
    QgsRendererCategory,
    QgsVectorLayer,
)

import setup_qgis_project_v4 as v4

ogr.UseExceptions()

PROJECT_ROOT = SCRIPT_DIR.parent.parent
QGIS_DIR = PROJECT_ROOT / "data" / "qgis"
BACKUP_QGZ = QGIS_DIR / "chornohora_labeling_v3_backup.qgz"
TARGET_QGZ = QGIS_DIR / "chornohora_labeling.qgz"
SRC_PINS_GPKG = QGIS_DIR / "todo_labeling_pins.gpkg"
OUT_VARIANT_B_GPKG = QGIS_DIR / "todo_variant_b_9.gpkg"

VARIANT_B_IDS = [
    "HN-01",
    "HN-02",
    "HN-03",
    "HN-06",
    "HN-07",
    "HN-08",
    "HN-11",
    "HN-12",
    "HN-13",
]

SHORT_RU = {
    "HN_meadow": "meadow",
    "HN_spruce": "spruce",
    "HN_scree": "scree",
}


def build_variant_b_gpkg() -> int:
    src_ds = ogr.Open(str(SRC_PINS_GPKG), 0)
    if src_ds is None:
        raise RuntimeError(f"Failed to open {SRC_PINS_GPKG}")
    src_lyr = src_ds.GetLayer(0)

    by_id = {}
    for feat in src_lyr:
        tid = feat.GetField("todo_id")
        if tid in VARIANT_B_IDS:
            geom = feat.GetGeometryRef()
            by_id[tid] = {
                "todo_id": str(tid),
                "target_group": str(feat.GetField("target_group")),
                "target_cls": int(feat.GetField("target_cls")),
                "target_subtype": str(feat.GetField("target_subtype")),
                "block_id": int(feat.GetField("block_id")),
                "near_peak": str(feat.GetField("near_peak")),
                "elev_m": int(feat.GetField("elev_m")),
                "aspect_ns": str(feat.GetField("aspect_ns")),
                "hint": str(feat.GetField("hint")),
                "geom_wkb": bytes(geom.ExportToWkb()),
            }
    src_ds = None

    missing = [tid for tid in VARIANT_B_IDS if tid not in by_id]
    if missing:
        raise RuntimeError(f"IDs not found in {SRC_PINS_GPKG}: {missing}")

    if OUT_VARIANT_B_GPKG.exists():
        OUT_VARIANT_B_GPKG.unlink()

    drv = ogr.GetDriverByName("GPKG")
    out_ds = drv.CreateDataSource(str(OUT_VARIANT_B_GPKG))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32635)
    out_lyr = out_ds.CreateLayer("todo_variant_b_9", srs=srs, geom_type=ogr.wkbPoint)

    fields = [
        ("step", ogr.OFTInteger, None),
        ("todo_id", ogr.OFTString, 12),
        ("target_group", ogr.OFTString, 16),
        ("target_cls", ogr.OFTInteger, None),
        ("target_subtype", ogr.OFTString, 24),
        ("block_id", ogr.OFTInteger, None),
        ("near_peak", ogr.OFTString, 64),
        ("elev_m", ogr.OFTInteger, None),
        ("aspect_ns", ogr.OFTString, 4),
        ("label_b", ogr.OFTString, 64),
        ("hint", ogr.OFTString, 200),
    ]
    for fname, ftype, width in fields:
        fd = ogr.FieldDefn(fname, ftype)
        if width is not None:
            fd.SetWidth(width)
        out_lyr.CreateField(fd)

    defn = out_lyr.GetLayerDefn()
    for step, tid in enumerate(VARIANT_B_IDS, start=1):
        rec = by_id[tid]
        ru = SHORT_RU[rec["target_group"]]
        if rec["target_group"] == "HN_meadow":
            label_b = f"{step}/9 {tid} {ru} {rec['elev_m']}m {rec['aspect_ns']}"
        else:
            label_b = f"{step}/9 {tid} {ru} {rec['elev_m']}m"

        assert rec["target_cls"] == 0, f"{tid}: expected target_cls=0"

        f = ogr.Feature(defn)
        f.SetField("step", step)
        f.SetField("todo_id", rec["todo_id"])
        f.SetField("target_group", rec["target_group"])
        f.SetField("target_cls", rec["target_cls"])
        f.SetField("target_subtype", rec["target_subtype"])
        f.SetField("block_id", rec["block_id"])
        f.SetField("near_peak", rec["near_peak"])
        f.SetField("elev_m", rec["elev_m"])
        f.SetField("aspect_ns", rec["aspect_ns"])
        f.SetField("label_b", label_b)
        f.SetField("hint", rec["hint"])
        f.SetGeometry(ogr.CreateGeometryFromWkb(rec["geom_wkb"]))
        out_lyr.CreateFeature(f)
        print(f"[PIN {step}/9] {label_b:<32s} | block #{rec['block_id']:2d} | {rec['near_peak']}")
        f = None

    count = out_lyr.GetFeatureCount()
    out_ds.FlushCache()
    out_ds = None
    assert count == 9, f"Expected 9 pins, wrote {count}"
    print(f"[OK] Created Variant B layer: {OUT_VARIANT_B_GPKG} ({count} pins)")
    return count


def style_variant_b(layer: QgsVectorLayer) -> None:
    categories = [
        QgsRendererCategory(
            "HN_meadow",
            v4._hollow_marker("diamond", "#00e5ff", size_mm=6.0, width_mm=1.0),
            "1–3: Meadow/bilberry (meadow/blueberry)",
        ),
        QgsRendererCategory(
            "HN_spruce",
            v4._hollow_marker("square", "#76ff03", size_mm=6.0, width_mm=1.0),
            "4–6: Upper spruce (spruce)",
        ),
        QgsRendererCategory(
            "HN_scree",
            v4._hollow_marker("triangle", "#ffd600", size_mm=6.0, width_mm=1.0),
            "7–9: Scree/talus (scree)",
        ),
    ]
    layer.setRenderer(QgsCategorizedSymbolRenderer("target_group", categories))
    v4._apply_simple_labels(
        layer,
        "label_b",
        color="#ffffff",
        size_pt=9.5,
        bold=True,
        buffer_color="#000000",
        buffer_mm=1.0,
        y_offset_mm=4.6,
    )


def rebuild_recent_qgz() -> None:
    if TARGET_QGZ.exists() and not BACKUP_QGZ.exists():
        shutil.copy2(TARGET_QGZ, BACKUP_QGZ)
        print(f"[BACKUP] Saved v3 backup: {BACKUP_QGZ}")
    elif BACKUP_QGZ.exists():
        print(f"[BACKUP] Backup already exists: {BACKUP_QGZ}")

    crs = QgsCoordinateReferenceSystem(v4.TARGET_CRS)
    if not crs.isValid():
        raise RuntimeError(f"Failed to initialize CRS {v4.TARGET_CRS}")

    project = QgsProject.instance()
    project.clear()
    project.setCrs(crs)
    if hasattr(Qgis, "FilePathType") and hasattr(project, "setFilePathStorage"):
        project.setFilePathStorage(Qgis.FilePathType.Relative)

    project.setSelectionColor(QColor(0, 255, 255, 20))

    extent_rect = QgsReferencedRectangle(QgsRectangle(*v4.CHORNOHORA_EXTENT), crs)
    view_settings = project.viewSettings()
    view_settings.setDefaultViewExtent(extent_rect)
    view_settings.setPresetFullExtent(extent_rect)
    view_settings.setRestoreProjectExtentOnProjectLoad(True)

    layer_specs = [
        ("train_polygons_pilot", str(v4.PILOT_GPKG), "ogr", True, v4.style_train_pilot),
        ("todo_variant_b_9", str(OUT_VARIANT_B_GPKG), "ogr", True, style_variant_b),
        ("landmarks_peaks", str(QGIS_DIR / "landmarks_peaks.gpkg"), "ogr", True, v4.style_landmarks_peaks),
        ("landmarks_lakes", str(QGIS_DIR / "landmarks_lakes.gpkg"), "ogr", True, v4.style_landmarks_lakes),
        ("spatial_blocks_2km", str(QGIS_DIR / "spatial_blocks_2km.gpkg"), "ogr", True, v4.style_spatial_blocks),
        ("elevation_contours_100m", str(QGIS_DIR / "elevation_contours_100m.gpkg"), "ogr", True, v4.style_elevation_contours),
    ]

    personal_gpx_path = v4.GPX_CURATED_DIR / "personal_24_tracks.gpkg"
    if personal_gpx_path.exists():
        layer_specs.append(("my_gpx_tracks_24", str(personal_gpx_path), "ogr", True, v4.style_personal_gpx))

    layer_specs.extend([
        ("todo_labeling_pins", str(QGIS_DIR / "todo_labeling_pins.gpkg"), "ogr", False, v4.style_todo_pins),
        ("todo_train_blocks_priority", str(QGIS_DIR / "todo_train_blocks_priority.gpkg"), "ogr", False, v4.style_todo_blocks),
        ("test_subgrid_3x3", str(QGIS_DIR / "test_subgrid_3x3.gpkg"), "ogr", False, v4.style_test_subgrid),
        ("test_cells_blind_150", str(QGIS_DIR / "test_cells_blind_150.gpkg"), "ogr", False, v4.style_test_cells),
        ("grid_30m_train", str(QGIS_DIR / "grid_30m_train.gpkg"), "ogr", False, v4.style_grid_30m),
        ("osm_trails", str(v4.OSM_DIR / "trails.gpkg"), "ogr", False, v4.style_osm_trails),
    ])

    offtrail_gpx_path = v4.GPX_CURATED_DIR / "offtrail_segments_v1.gpkg"
    if offtrail_gpx_path.exists():
        layer_specs.append(("offtrail_gpx_v1", str(offtrail_gpx_path), "ogr", False, v4.style_offtrail_gpx))
    osm_gpx_path = v4.GPX_CURATED_DIR / "osm_public_2019plus_tracks.gpkg"
    if osm_gpx_path.exists():
        layer_specs.append(("osm_gpx_2019plus", str(osm_gpx_path), "ogr", False, v4.style_osm_public_gpx))

    layer_specs.extend([
        ("elevation_dem", str(v4.PROC_DIR / "chornohora_fabdem_30m.tif"), "gdal", False, v4.style_elevation_dem),
        ("Google Satellite", v4.GOOGLE_XYZ_URI, "wms", True, None),
        ("Esri World Imagery", v4.ESRI_XYZ_URI, "wms", True, None),
    ])

    root = project.layerTreeRoot()
    for name, uri, provider, checked, styler in layer_specs:
        if provider == "ogr":
            layer = QgsVectorLayer(uri, name, "ogr")
        else:
            layer = QgsRasterLayer(uri, name, provider)

        if not layer.isValid():
            err = layer.error().message() if hasattr(layer, "error") else "unknown error"
            raise RuntimeError(f"Layer '{name}' is invalid ({provider}): {err}")

        if styler is not None:
            styler(layer)

        if provider == "ogr":
            layer.setReadOnly(name not in v4.EDITABLE_LAYERS)

        project.addMapLayer(layer, False)
        node = root.addLayer(layer)
        node.setItemVisibilityChecked(checked)
        ro_flag = layer.readOnly() if provider == "ogr" else True
        print(f"[LAYER] {name:<27s} | checked={str(checked):<5s} | ro={str(ro_flag):<5s} | crs={layer.crs().authid()}")

    if not project.write(str(TARGET_QGZ)):
        raise RuntimeError(f"Failed to save QGIS project to {TARGET_QGZ}: {project.error()}")
    print(f"[OK] Updated {TARGET_QGZ} | layers={len(layer_specs)} | selectionColor alpha={project.selectionColor().alpha()}")


def main() -> None:
    build_variant_b_gpkg()
    QgsApplication.setPrefixPath("/Applications/QGIS-final-4_4_0.app", True)
    qgs = QgsApplication([], False)
    qgs.initQgis()
    try:
        rebuild_recent_qgz()
    finally:
        qgs.exitQgis()


if __name__ == "__main__":
    main()
