"""Build QGIS v5 labeling project (revision-aligned Wave 1 + Wave 2 targets).

Creates data/qgis/chornohora_labeling_v5.qgz AND updates data/qgis/chornohora_labeling.qgz
(the active file in QGIS Recent Projects) while preserving chornohora_labeling_v3_backup.qgz
and chornohora_labeling_v4.qgz untouched.

NEVER edits train_polygons_pilot.gpkg or test_cells_blind_150.gpkg, and NEVER reads ML/S2/ESA/test keys.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtGui import QColor, QFont
from qgis.core import (
    Qgis,
    QgsApplication,
    QgsCategorizedSymbolRenderer,
    QgsColorRampShader,
    QgsCoordinateReferenceSystem,
    QgsDataSourceUri,
    QgsDefaultValue,
    QgsEditorWidgetSetup,
    QgsFillSymbol,
    QgsLineSymbol,
    QgsMarkerSymbol,
    QgsPalLayerSettings,
    QgsProject,
    QgsRasterLayer,
    QgsRasterShader,
    QgsRectangle,
    QgsReferencedRectangle,
    QgsRendererCategory,
    QgsRuleBasedRenderer,
    QgsSimpleLineSymbolLayer,
    QgsSingleBandPseudoColorRenderer,
    QgsTextBufferSettings,
    QgsTextFormat,
    QgsUnitTypes,
    QgsVectorLayer,
    QgsVectorLayerSimpleLabeling,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
QGIS_DIR = PROJECT_ROOT / "data" / "qgis"
OSM_DIR = PROJECT_ROOT / "data" / "raw" / "osm"
GPX_CURATED_DIR = PROJECT_ROOT / "data" / "raw" / "gpx" / "curated"
PROC_DIR = PROJECT_ROOT / "data" / "processed"

TARGET_CRS = "EPSG:32635"
PILOT_GPKG = QGIS_DIR / "train_polygons_pilot.gpkg"
V5_QGZ = QGIS_DIR / "chornohora_labeling_v5.qgz"
RECENT_QGZ = QGIS_DIR / "chornohora_labeling.qgz"
BACKUP_V3_QGZ = QGIS_DIR / "chornohora_labeling_v3_backup.qgz"

CHORNOHORA_EXTENT = (300000.0, 5321010.0, 333990.0, 5346000.0)
EDITABLE_LAYERS = {"train_polygons_pilot", "test_cells_blind_150"}


def _xyz_uri(url: str, zmax: int, zmin: int = 0) -> str:
    uri = QgsDataSourceUri()
    uri.setParam("type", "xyz")
    uri.setParam("url", url)
    uri.setParam("zmin", str(zmin))
    uri.setParam("zmax", str(zmax))
    return uri.encodedUri().data().decode("utf-8")


GOOGLE_XYZ_URI = _xyz_uri("https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}", zmax=20)
ESRI_XYZ_URI = _xyz_uri(
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    zmax=19,
)


def _hide_field(layer: QgsVectorLayer, field_name: str) -> None:
    idx = layer.fields().indexOf(field_name)
    if idx >= 0:
        layer.setEditorWidgetSetup(idx, QgsEditorWidgetSetup("Hidden", {}))


def _set_value_map(layer: QgsVectorLayer, field_name: str, items: list[tuple[str, object]]) -> None:
    idx = layer.fields().indexOf(field_name)
    if idx < 0:
        return
    cfg = {"map": [{label: value} for label, value in items]}
    layer.setEditorWidgetSetup(idx, QgsEditorWidgetSetup("ValueMap", cfg))


def _set_range_spinbox(layer: QgsVectorLayer, field_name: str, minimum: int, maximum: int, step: int = 1) -> None:
    idx = layer.fields().indexOf(field_name)
    if idx < 0:
        return
    cfg = {"Min": minimum, "Max": maximum, "Step": step, "Precision": 0, "Style": "SpinBox", "AllowNull": False}
    layer.setEditorWidgetSetup(idx, QgsEditorWidgetSetup("Range", cfg))


def _apply_simple_labels(
    layer: QgsVectorLayer,
    field_name: str,
    *,
    color: str,
    size_pt: float = 9.0,
    bold: bool = False,
    italic: bool = False,
    buffer_color: str = "#000000",
    buffer_mm: float = 0.85,
    y_offset_mm: float = 0.0,
    is_expression: bool = False,
    placement: Qgis.LabelPlacement | None = None,
) -> None:
    pal = QgsPalLayerSettings()
    pal.fieldName = field_name
    pal.isExpression = is_expression
    pal.enabled = True
    if placement is not None:
        pal.placement = placement
    if y_offset_mm != 0.0:
        pal.yOffset = y_offset_mm

    fmt = QgsTextFormat()
    font = QFont("Helvetica")
    font.setPointSizeF(size_pt)
    font.setBold(bold)
    font.setItalic(italic)
    fmt.setFont(font)
    fmt.setSize(size_pt)
    fmt.setColor(QColor(color))

    buf = QgsTextBufferSettings()
    buf.setEnabled(True)
    buf.setSize(buffer_mm)
    buf.setColor(QColor(buffer_color))
    fmt.setBuffer(buf)
    pal.setFormat(fmt)

    layer.setLabeling(QgsVectorLayerSimpleLabeling(pal))
    layer.setLabelsEnabled(True)


def _outline_only(color_hex: str, width_mm: float, dashed: bool = False) -> QgsFillSymbol:
    sym = QgsFillSymbol()
    line_layer = QgsSimpleLineSymbolLayer(QColor(color_hex), width_mm)
    line_layer.setWidthUnit(QgsUnitTypes.RenderUnit.RenderMillimeters)
    if dashed:
        line_layer.setPenStyle(Qt.PenStyle.DashLine)
    sym.changeSymbolLayer(0, line_layer)
    return sym


def _hollow_marker(shape_name: str, color_hex: str, size_mm: float = 5.6, width_mm: float = 0.95) -> QgsMarkerSymbol:
    return QgsMarkerSymbol.createSimple(
        {
            "name": shape_name,
            "color": "0,0,0,0",
            "outline_color": color_hex,
            "outline_width": str(width_mm),
            "outline_width_unit": "MM",
            "size": str(size_mm),
            "size_unit": "MM",
        }
    )


def style_v2_pins(layer: QgsVectorLayer, *, big: bool = False) -> None:
    sz = 5.8 if big else 5.2
    w = 1.0 if big else 0.85
    categories = [
        QgsRendererCategory("HN_spruce_low", _hollow_marker("square", "#22c55e", sz, w), "1. Смерека 1220–1475 м (SP-01..08)"),
        QgsRendererCategory("HN_spruce_upper", _hollow_marker("square", "#a3e635", sz, w), "2. Верх. ельник 1495–1595 м (SP-09..12)"),
        QgsRendererCategory("HN_meadow_high", _hollow_marker("diamond", "#00e5ff", sz + 0.2, w), "3. Полонины / черничник 1520–1880 м (MD-01..06)"),
        QgsRendererCategory("HN_scree_high", _hollow_marker("triangle", "#ffd600", sz + 0.4, w), "4. Осыпи / камни 1600–1940 м (SC-01..05)"),
        QgsRendererCategory("HN_shadow_high", _hollow_marker("equilateral_triangle", "#c084fc", sz + 0.4, w), "5. Тени север. каров — проверять на Esri! (SH-01..04)"),
        QgsRendererCategory("ZH_low_couloir", _hollow_marker("cross_fill", "#fb7185", sz + 0.2, w), "6. Холодные кулуары <1500 м (ZL-01..05)"),
        QgsRendererCategory("ALNUS_check", _hollow_marker("star", "#2dd4bf", sz + 0.6, w), "7. Проверка ольхи у ручьёв (AL-01..04)"),
        QgsRendererCategory("ZHEREP_main", _hollow_marker("circle", "#ff00e5", sz, w), "8. Жереп 1520–1780 м (ZH-01..40)"),
    ]
    layer.setRenderer(QgsCategorizedSymbolRenderer("target_group", categories))
    _apply_simple_labels(
        layer, "label_short", color="#ffffff", size_pt=9.0 if big else 8.5,
        bold=True, buffer_mm=0.95, y_offset_mm=4.4,
    )


def style_todo_blocks(layer: QgsVectorLayer) -> None:
    categories = [
        QgsRendererCategory("P1_personal_gpx", _outline_only("#ff00e5", 1.1), "P1: Пустой блок + твой GPX"),
        QgsRendererCategory("P2_osm_gpx", _outline_only("#ff9100", 0.9), "P2: Пустой блок + OSM GPX"),
        QgsRendererCategory("P3_empty_subalpine", _outline_only("#00e5ff", 0.8), "P3: Крупный пустой субальп. блок"),
        QgsRendererCategory("P4_low_count", _outline_only("#d500f9", 0.7, dashed=True), "P4: Мало жерепа (1 полигон)"),
    ]
    layer.setRenderer(QgsCategorizedSymbolRenderer("priority", categories))
    _apply_simple_labels(layer, "label_text", color="#ffea00", size_pt=9.0, bold=True, buffer_mm=0.95)


def style_train_pilot(layer: QgsVectorLayer) -> None:
    categories = [
        QgsRendererCategory(1, QgsFillSymbol.createSimple({"color": "255,87,34,90", "outline_color": "#ff5722", "outline_width": "0.6", "outline_width_unit": "MM"}), "1 — Жереп (Pinus mugo)"),
        QgsRendererCategory(2, QgsFillSymbol.createSimple({"color": "171,71,188,90", "outline_color": "#ab47bc", "outline_width": "0.6", "outline_width_unit": "MM"}), "2 — Зелёная ольха (Alnus)"),
        QgsRendererCategory(0, QgsFillSymbol.createSimple({"color": "41,182,246,90", "outline_color": "#29b6f6", "outline_width": "0.6", "outline_width_unit": "MM"}), "0 — Фон / hard negative"),
        QgsRendererCategory("", QgsFillSymbol.createSimple({"color": "180,180,180,70", "outline_color": "#cccccc", "outline_width": "0.5", "outline_width_unit": "MM"}), "Не задано"),
    ]
    layer.setRenderer(QgsCategorizedSymbolRenderer("class_id", categories))
    _hide_field(layer, "fid")
    _set_value_map(layer, "class_id", [("1 — Жереп (Pinus mugo)", 1), ("2 — Зелёная ольха (Alnus)", 2), ("0 — Фон / hard negative", 0)])
    _set_value_map(layer, "subtype", [(s, s) for s in ("pinus_mugo", "alnus", "spruce", "meadow", "blueberry", "juniper", "scree", "shadow", "other")])
    _set_value_map(layer, "imagery_source", [("Google", "Google"), ("Esri", "Esri"), ("Google+Esri", "Google+Esri")])
    img_idx = layer.fields().indexOf("imagery_source")
    if img_idx >= 0:
        layer.setDefaultValueDefinition(img_idx, QgsDefaultValue("'Google'"))


def style_test_subgrid(layer: QgsVectorLayer) -> None:
    sym = QgsMarkerSymbol.createSimple({"color": "#00e5ff", "outline_color": "#000000", "outline_width": "0.25", "size": "1.9", "size_unit": "MM"})
    layer.renderer().setSymbol(sym)


def style_test_cells(layer: QgsVectorLayer) -> None:
    root_rule = QgsRuleBasedRenderer.Rule(None)
    for label, expr, color_hex, width_mm in [
        ("Не размечено (-1)", '"zherep_hits_0_to_9" < 0', "#ffea00", 0.9),
        ("Жереп (>= 5/9)", '"zherep_hits_0_to_9" >= 5', "#ff5722", 0.8),
        ("Фон / не жереп (0..4/9)", '"zherep_hits_0_to_9" >= 0 AND "zherep_hits_0_to_9" < 5', "#29b6f6", 0.8),
    ]:
        root_rule.appendChild(QgsRuleBasedRenderer.Rule(_outline_only(color_hex, width_mm), 0, 0, expr, label))
    layer.setRenderer(QgsRuleBasedRenderer(root_rule))
    _apply_simple_labels(
        layer,
        "if(\"zherep_hits_0_to_9\" >= 0, to_string(\"pt_id\") || ' [' || to_string(\"zherep_hits_0_to_9\") || '/9]', '#' || to_string(\"pt_id\"))",
        color="#ffea00", size_pt=9.0, bold=True, buffer_mm=0.9, y_offset_mm=4.5, is_expression=True,
    )
    _hide_field(layer, "fid")
    _set_range_spinbox(layer, "zherep_hits_0_to_9", -1, 9, step=1)
    _set_value_map(layer, "subtype_note", [("", "")] + [(s, s) for s in ("pinus_mugo", "alnus", "spruce", "meadow", "blueberry", "juniper", "scree", "shadow", "mixed", "other")])
    _set_value_map(layer, "imagery_source", [("", ""), ("Google", "Google"), ("Esri", "Esri"), ("Google+Esri", "Google+Esri")])


def style_spatial_blocks(layer: QgsVectorLayer) -> None:
    layer.setRenderer(QgsCategorizedSymbolRenderer("split", [
        QgsRendererCategory("train", _outline_only("#00e676", 0.55), "Train — полигоны здесь"),
        QgsRendererCategory("test", _outline_only("#ff1744", 0.85), "Test — слепые ячейки здесь (НЕ полигоны!)"),
    ]))


def style_grid_30m(layer: QgsVectorLayer) -> None:
    layer.renderer().setSymbol(_outline_only("#ffffff", 0.15))
    layer.setOpacity(0.45)


def style_osm_trails(layer: QgsVectorLayer) -> None:
    layer.renderer().setSymbol(QgsLineSymbol.createSimple({"color": "#ffca28", "line_style": "dash", "line_width": "0.4", "line_width_unit": "MM"}))


def style_personal_gpx(layer: QgsVectorLayer) -> None:
    layer.setRenderer(QgsCategorizedSymbolRenderer("season", [
        QgsRendererCategory("summer", QgsLineSymbol.createSimple({"color": "#ff4081", "line_width": "0.75", "line_width_unit": "MM"}), "Летние походы (22)"),
        QgsRendererCategory("winter", QgsLineSymbol.createSimple({"color": "#40c4ff", "line_style": "dash", "line_width": "0.55", "line_width_unit": "MM"}), "Зимние походы (2)"),
    ]))
    layer.setOpacity(0.85)


def style_offtrail_gpx(layer: QgsVectorLayer) -> None:
    layer.setRenderer(QgsCategorizedSymbolRenderer("source", [
        QgsRendererCategory("personal", QgsLineSymbol.createSimple({"color": "#76ff03", "line_width": "1.1", "line_width_unit": "MM"}), "Личные off-trail"),
        QgsRendererCategory("osm_public", QgsLineSymbol.createSimple({"color": "#18ffff", "line_width": "1.0", "line_width_unit": "MM"}), "OSM public off-trail"),
    ]))


def style_osm_public_gpx(layer: QgsVectorLayer) -> None:
    layer.renderer().setSymbol(QgsLineSymbol.createSimple({"color": "#ff9100", "line_width": "0.45", "line_width_unit": "MM"}))
    layer.setOpacity(0.65)


def style_landmarks_peaks(layer: QgsVectorLayer) -> None:
    layer.renderer().setSymbol(QgsMarkerSymbol.createSimple({"name": "triangle", "color": "#ffffff", "outline_color": "#000000", "outline_width": "0.35", "size": "2.6", "size_unit": "MM"}))
    _apply_simple_labels(layer, "label", color="#ffffff", size_pt=9.0, bold=True, buffer_mm=0.9, y_offset_mm=2.2)


def style_landmarks_lakes(layer: QgsVectorLayer) -> None:
    layer.renderer().setSymbol(QgsFillSymbol.createSimple({"color": "64,196,255,70", "outline_color": "#40c4ff", "outline_width": "0.6", "outline_width_unit": "MM"}))
    _apply_simple_labels(layer, "name", color="#80d8ff", size_pt=8.5, italic=True, buffer_mm=0.8)


def style_elevation_contours(layer: QgsVectorLayer) -> None:
    emphasis = {1500, 1700, 2000}
    cats = [
        QgsRendererCategory(
            float(elev),
            QgsLineSymbol.createSimple({"color": "#ffab40" if elev in emphasis else "#ffe0b2", "line_width": "0.55" if elev in emphasis else "0.28", "line_width_unit": "MM"}),
            f"{elev} м",
        )
        for elev in range(1200, 2100, 100)
    ]
    layer.setRenderer(QgsCategorizedSymbolRenderer("elev_m", cats))
    layer.setOpacity(0.85)
    _apply_simple_labels(layer, "to_int(\"elev_m\") || ' м'", color="#ffe082", size_pt=8.0, buffer_mm=0.7, is_expression=True, placement=Qgis.LabelPlacement.Curved)


def style_elevation_dem(layer: QgsRasterLayer) -> None:
    ramp = QgsColorRampShader()
    ramp.setColorRampType(QgsColorRampShader.Type.Linear)
    ramp.setColorRampItemList([
        QgsColorRampShader.ColorRampItem(1200.0, QColor(27, 94, 32, 0), "1200 м"),
        QgsColorRampShader.ColorRampItem(1450.0, QColor("#66bb6a"), "1450 м"),
        QgsColorRampShader.ColorRampItem(1650.0, QColor("#ffee58"), "1650 м"),
        QgsColorRampShader.ColorRampItem(1850.0, QColor("#ff7043"), "1850 м"),
        QgsColorRampShader.ColorRampItem(2050.0, QColor("#ffffff"), "2050 м"),
    ])
    shader = QgsRasterShader()
    shader.setRasterShaderFunction(ramp)
    layer.setRenderer(QgsSingleBandPseudoColorRenderer(layer.dataProvider(), 1, shader))
    layer.setOpacity(0.45)


def build_project() -> None:
    if RECENT_QGZ.exists() and not BACKUP_V3_QGZ.exists():
        shutil.copy2(RECENT_QGZ, BACKUP_V3_QGZ)

    crs = QgsCoordinateReferenceSystem(TARGET_CRS)
    if not crs.isValid():
        raise RuntimeError(f"Invalid CRS {TARGET_CRS}")

    project = QgsProject.instance()
    project.clear()
    project.setCrs(crs)
    if hasattr(Qgis, "FilePathType") and hasattr(project, "setFilePathStorage"):
        project.setFilePathStorage(Qgis.FilePathType.Relative)
    project.setSelectionColor(QColor(0, 255, 255, 20))

    extent_rect = QgsReferencedRectangle(QgsRectangle(*CHORNOHORA_EXTENT), crs)
    vs = project.viewSettings()
    vs.setDefaultViewExtent(extent_rect)
    vs.setPresetFullExtent(extent_rect)
    vs.setRestoreProjectExtentOnProjectLoad(True)

    layer_specs = [
        ("train_polygons_pilot", str(PILOT_GPKG), "ogr", True, style_train_pilot),
        ("todo_wave1_critical_32", str(QGIS_DIR / "todo_wave1_critical_32.gpkg"), "ogr", True, lambda l: style_v2_pins(l, big=True)),
        ("todo_labeling_pins_v2", str(QGIS_DIR / "todo_labeling_pins_v2.gpkg"), "ogr", False, lambda l: style_v2_pins(l, big=False)),
        ("todo_train_blocks_priority", str(QGIS_DIR / "todo_train_blocks_priority.gpkg"), "ogr", False, style_todo_blocks),
        ("landmarks_peaks", str(QGIS_DIR / "landmarks_peaks.gpkg"), "ogr", True, style_landmarks_peaks),
        ("landmarks_lakes", str(QGIS_DIR / "landmarks_lakes.gpkg"), "ogr", True, style_landmarks_lakes),
        ("spatial_blocks_2km", str(QGIS_DIR / "spatial_blocks_2km.gpkg"), "ogr", True, style_spatial_blocks),
        ("elevation_contours_100m", str(QGIS_DIR / "elevation_contours_100m.gpkg"), "ogr", True, style_elevation_contours),
    ]

    pers_gpx = GPX_CURATED_DIR / "personal_24_tracks.gpkg"
    if pers_gpx.exists():
        layer_specs.append(("my_gpx_tracks_24", str(pers_gpx), "ogr", True, style_personal_gpx))

    layer_specs.extend([
        ("test_subgrid_3x3", str(QGIS_DIR / "test_subgrid_3x3.gpkg"), "ogr", False, style_test_subgrid),
        ("test_cells_blind_150", str(QGIS_DIR / "test_cells_blind_150.gpkg"), "ogr", False, style_test_cells),
        ("grid_30m_train", str(QGIS_DIR / "grid_30m_train.gpkg"), "ogr", False, style_grid_30m),
        ("osm_trails", str(OSM_DIR / "trails.gpkg"), "ogr", False, style_osm_trails),
    ])

    offtrail_gpx = GPX_CURATED_DIR / "offtrail_segments_v1.gpkg"
    if offtrail_gpx.exists():
        layer_specs.append(("offtrail_gpx_v1", str(offtrail_gpx), "ogr", False, style_offtrail_gpx))
    osm_gpx = GPX_CURATED_DIR / "osm_public_2019plus_tracks.gpkg"
    if osm_gpx.exists():
        layer_specs.append(("osm_gpx_2019plus", str(osm_gpx), "ogr", False, style_osm_public_gpx))

    # Google immediately above Esri: unchecking 1 box flips to shadow-free Esri!
    layer_specs.extend([
        ("elevation_dem", str(PROC_DIR / "chornohora_fabdem_30m.tif"), "gdal", False, style_elevation_dem),
        ("Google Satellite", GOOGLE_XYZ_URI, "wms", True, None),
        ("Esri World Imagery", ESRI_XYZ_URI, "wms", True, None),
    ])

    root = project.layerTreeRoot()
    for name, uri, provider, checked, styler in layer_specs:
        layer = QgsVectorLayer(uri, name, "ogr") if provider == "ogr" else QgsRasterLayer(uri, name, provider)
        if not layer.isValid():
            err = layer.error().message() if hasattr(layer, "error") else "unknown"
            raise RuntimeError(f"Invalid layer '{name}': {err}")
        if styler is not None:
            styler(layer)
        if provider == "ogr":
            layer.setReadOnly(name not in EDITABLE_LAYERS)
        project.addMapLayer(layer, False)
        node = root.addLayer(layer)
        node.setItemVisibilityChecked(checked)
        ro_flag = layer.readOnly() if provider == "ogr" else True
        print(f"[LAYER] {name:<27s} | checked={str(checked):<5s} | ro={str(ro_flag):<5s} | crs={layer.crs().authid()}")

    if not project.write(str(V5_QGZ)):
        raise RuntimeError(f"Failed to write {V5_QGZ}: {project.error()}")
    shutil.copy2(V5_QGZ, RECENT_QGZ)
    print(f"[OK] Saved QGIS v5: {V5_QGZ} and synced Recent project: {RECENT_QGZ} ({len(layer_specs)} layers)")


def main() -> None:
    QgsApplication.setPrefixPath("/Applications/QGIS-final-4_4_0.app", True)
    qgs = QgsApplication([], False)
    qgs.initQgis()
    try:
        build_project()
    finally:
        qgs.exitQgis()


if __name__ == "__main__":
    main()
