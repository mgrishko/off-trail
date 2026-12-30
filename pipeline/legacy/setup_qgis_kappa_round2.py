"""Build a standalone fully blind QGIS project for round-2 relabeling (30 cells, Cohen's kappa).

Strict blindness guarantees:
- Does NOT include test_cells_blind_150, test_subgrid_3x3, train_polygons_pilot,
  kappa30_blind_key.csv, test_cells_strata_key.csv, Sentinel-2, or ESA WorldCover.
- Includes only test_cells_kappa30_round2 (relabel_id 0..29), test_subgrid_kappa30_round2,
  landmarks, and basemaps.
- Transparent Selection Color (alpha=20) and outline-only SimpleLine styling with no fill.

[RU]
Создание отдельного полностью слепого проекта QGIS для переразметки round2 (30 ячеек, kappa).

Гарантия полной слепоты:
- В проект НЕ добавляются test_cells_blind_150, test_subgrid_3x3, train_polygons_pilot,
  kappa30_blind_key.csv, test_cells_strata_key.csv, S2 и ESA.
- Только test_cells_kappa30_round2 (relabel_id 0..29) + test_subgrid_kappa30_round2 + ориентиры + подложки.
- Прозрачный Selection Color (alpha=20) и контурный стиль SimpleLine без заливки.
"""

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qgis.PyQt.QtGui import QColor, QFont
from qgis.core import (
    Qgis,
    QgsApplication,
    QgsCategorizedSymbolRenderer,
    QgsColorRampShader,
    QgsCoordinateReferenceSystem,
    QgsDataSourceUri,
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
QGIS_DIR = PROJECT_ROOT / "data" / "qgis"
PROC_DIR = PROJECT_ROOT / "data" / "processed"

TARGET_CRS = "EPSG:32635"
PROJECT_QGZ = QGIS_DIR / "chornohora_kappa30_round2.qgz"
CHORNOHORA_EXTENT = (300000.0, 5321010.0, 333990.0, 5346000.0)
EDITABLE_LAYERS = {"test_cells_kappa30_round2"}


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
    cfg = {
        "Min": minimum,
        "Max": maximum,
        "Step": step,
        "Precision": 0,
        "Style": "SpinBox",
        "AllowNull": False,
    }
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
    buffer_mm: float = 0.8,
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


def _outline_only_fill_symbol(color_hex: str, width_mm: float) -> QgsFillSymbol:
    sym = QgsFillSymbol()
    line_layer = QgsSimpleLineSymbolLayer(QColor(color_hex), width_mm)
    line_layer.setWidthUnit(QgsUnitTypes.RenderUnit.RenderMillimeters)
    sym.changeSymbolLayer(0, line_layer)
    return sym


def style_subgrid(layer: QgsVectorLayer) -> None:
    sym = QgsMarkerSymbol.createSimple(
        {
            "color": "#00e5ff",
            "outline_color": "#000000",
            "outline_width": "0.25",
            "size": "1.9",
            "size_unit": "MM",
        }
    )
    layer.renderer().setSymbol(sym)


def style_kappa_cells(layer: QgsVectorLayer) -> None:
    root_rule = QgsRuleBasedRenderer.Rule(None)
    rules = [
        ("Unlabeled (-1)", '"zherep_hits_0_to_9" < 0', "#ffea00", 0.9),
        ("Dwarf pine / zherep (>= 5/9)", '"zherep_hits_0_to_9" >= 5', "#ff5722", 0.8),
        ("Background / non-zherep (0..4/9)", '"zherep_hits_0_to_9" >= 0 AND "zherep_hits_0_to_9" < 5', "#29b6f6", 0.8),
    ]
    for label, expr, color_hex, width_mm in rules:
        sym = _outline_only_fill_symbol(color_hex, width_mm)
        root_rule.appendChild(QgsRuleBasedRenderer.Rule(sym, 0, 0, expr, label))

    layer.setRenderer(QgsRuleBasedRenderer(root_rule))

    label_expr = (
        "if(\"zherep_hits_0_to_9\" >= 0, "
        "'R2 #' || to_string(\"relabel_id\") || ' [' || to_string(\"zherep_hits_0_to_9\") || '/9]', "
        "'R2 #' || to_string(\"relabel_id\"))"
    )
    _apply_simple_labels(
        layer,
        label_expr,
        color="#ffea00",
        size_pt=9.0,
        bold=True,
        buffer_mm=0.9,
        y_offset_mm=4.5,
        is_expression=True,
    )

    _hide_field(layer, "fid")
    _set_range_spinbox(layer, "zherep_hits_0_to_9", -1, 9, step=1)
    _set_value_map(
        layer,
        "subtype_note",
        [
            ("", ""),
            ("pinus_mugo", "pinus_mugo"),
            ("alnus", "alnus"),
            ("spruce", "spruce"),
            ("meadow", "meadow"),
            ("blueberry", "blueberry"),
            ("juniper", "juniper"),
            ("scree", "scree"),
            ("shadow", "shadow"),
            ("mixed", "mixed"),
            ("other", "other"),
        ],
    )
    _set_value_map(
        layer,
        "imagery_source",
        [("", ""), ("Google", "Google"), ("Esri", "Esri"), ("Google+Esri", "Google+Esri")],
    )


def style_peaks(layer: QgsVectorLayer) -> None:
    sym = QgsMarkerSymbol.createSimple(
        {
            "name": "triangle",
            "color": "#ffffff",
            "outline_color": "#000000",
            "outline_width": "0.35",
            "size": "2.6",
            "size_unit": "MM",
        }
    )
    layer.renderer().setSymbol(sym)
    _apply_simple_labels(layer, "label", color="#ffffff", size_pt=9.0, bold=True, buffer_mm=0.9, y_offset_mm=2.2)


def style_lakes(layer: QgsVectorLayer) -> None:
    sym = QgsFillSymbol.createSimple(
        {
            "color": "64,196,255,70",
            "outline_color": "#40c4ff",
            "outline_width": "0.6",
            "outline_width_unit": "MM",
        }
    )
    layer.renderer().setSymbol(sym)
    _apply_simple_labels(layer, "name", color="#80d8ff", size_pt=8.5, italic=True, buffer_mm=0.8)


def style_contours(layer: QgsVectorLayer) -> None:
    emphasis = {1500, 1700, 2000}
    categories = []
    for elev in range(1200, 2100, 100):
        is_key = elev in emphasis
        sym = QgsLineSymbol.createSimple(
            {
                "color": "#ffab40" if is_key else "#ffe0b2",
                "line_width": "0.55" if is_key else "0.28",
                "line_width_unit": "MM",
            }
        )
        categories.append(QgsRendererCategory(float(elev), sym, f"{elev} m"))
    layer.setRenderer(QgsCategorizedSymbolRenderer("elev_m", categories))
    layer.setOpacity(0.85)
    _apply_simple_labels(
        layer,
        "to_int(\"elev_m\") || ' m'",
        color="#ffe082",
        size_pt=8.0,
        buffer_mm=0.7,
        is_expression=True,
        placement=Qgis.LabelPlacement.Curved,
    )


def style_dem(layer: QgsRasterLayer) -> None:
    ramp = QgsColorRampShader()
    ramp.setColorRampType(QgsColorRampShader.Type.Linear)
    ramp.setColorRampItemList(
        [
            QgsColorRampShader.ColorRampItem(1200.0, QColor(27, 94, 32, 0), "1200 m"),
            QgsColorRampShader.ColorRampItem(1450.0, QColor("#66bb6a"), "1450 m"),
            QgsColorRampShader.ColorRampItem(1650.0, QColor("#ffee58"), "1650 m"),
            QgsColorRampShader.ColorRampItem(1850.0, QColor("#ff7043"), "1850 m"),
            QgsColorRampShader.ColorRampItem(2050.0, QColor("#ffffff"), "2050 m"),
        ]
    )
    shader = QgsRasterShader()
    shader.setRasterShaderFunction(ramp)
    renderer = QgsSingleBandPseudoColorRenderer(layer.dataProvider(), 1, shader)
    layer.setRenderer(renderer)
    layer.setOpacity(0.45)


def build_kappa_project() -> None:
    crs = QgsCoordinateReferenceSystem(TARGET_CRS)
    assert crs.isValid()

    project = QgsProject.instance()
    project.clear()
    project.setCrs(crs)
    if hasattr(Qgis, "FilePathType") and hasattr(project, "setFilePathStorage"):
        project.setFilePathStorage(Qgis.FilePathType.Relative)

    # Transparent selection color so satellite imagery remains unobstructed under selected cells.
    # [RU] Прозрачный цвет выделения: при выборе строки спутник под точками чистый
    project.setSelectionColor(QColor(0, 255, 255, 20))

    extent_rect = QgsReferencedRectangle(QgsRectangle(*CHORNOHORA_EXTENT), crs)
    vs = project.viewSettings()
    vs.setDefaultViewExtent(extent_rect)
    vs.setPresetFullExtent(extent_rect)
    vs.setRestoreProjectExtentOnProjectLoad(True)

    layer_specs = [
        ("test_subgrid_kappa30_round2", str(QGIS_DIR / "test_subgrid_kappa30_round2.gpkg"), "ogr", True, style_subgrid),
        ("test_cells_kappa30_round2", str(QGIS_DIR / "test_cells_kappa30_round2.gpkg"), "ogr", True, style_kappa_cells),
        ("landmarks_peaks", str(QGIS_DIR / "landmarks_peaks.gpkg"), "ogr", True, style_peaks),
        ("landmarks_lakes", str(QGIS_DIR / "landmarks_lakes.gpkg"), "ogr", True, style_lakes),
        ("elevation_contours_100m", str(QGIS_DIR / "elevation_contours_100m.gpkg"), "ogr", True, style_contours),
        ("elevation_dem", str(PROC_DIR / "chornohora_fabdem_30m.tif"), "gdal", False, style_dem),
        ("Google Satellite", GOOGLE_XYZ_URI, "wms", True, None),
        ("Esri World Imagery", ESRI_XYZ_URI, "wms", True, None),
    ]

    root = project.layerTreeRoot()
    for name, uri, provider, checked, styler in layer_specs:
        layer = QgsVectorLayer(uri, name, "ogr") if provider == "ogr" else QgsRasterLayer(uri, name, provider)
        if not layer.isValid():
            raise RuntimeError(f"Layer '{name}' is invalid ({provider})")
        if styler is not None:
            styler(layer)
        if provider == "ogr":
            layer.setReadOnly(name not in EDITABLE_LAYERS)
        project.addMapLayer(layer, False)
        node = root.addLayer(layer)
        node.setItemVisibilityChecked(checked)
        ro_flag = layer.readOnly() if provider == "ogr" else True
        print(f"[LAYER] {name:<28s} | checked={str(checked):<5s} | ro={str(ro_flag):<5s} | crs={layer.crs().authid()}")

    if not project.write(str(PROJECT_QGZ)):
        raise RuntimeError(f"Failed to save {PROJECT_QGZ}: {project.error()}")
    print(f"[OK] Blind round-2 project saved: {PROJECT_QGZ} | selectionColor alpha={project.selectionColor().alpha()}")


def main() -> None:
    QgsApplication.setPrefixPath("/Applications/QGIS-final-4_4_0.app", True)
    qgs = QgsApplication([], False)
    qgs.initQgis()
    try:
        build_kappa_project()
    finally:
        qgs.exitQgis()


if __name__ == "__main__":
    main()
