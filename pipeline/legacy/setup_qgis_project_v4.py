"""Build QGIS project v4 (chornohora_labeling_v4.qgz) without overwriting v1/v2/v3.

Differences from chornohora_labeling.qgz:
- Adds two read-only guidance layers at the top (strictly without ML/S2/ESA/test leakage):
    * todo_labeling_pins         — 55 numbered hollow markers (15 HN + 40 ZH);
    * todo_train_blocks_priority — 24 priority train blocks P1..P4 (outline only).
- Promotes train_polygons_pilot to the top layer (editable) and hides test layers by default
  (to focus on additional polygon labeling; easily re-enabled via checkbox).
- Uses a nearly transparent Selection Color (alpha=20 of 255).

[RU]
Создание проекта QGIS v4 (chornohora_labeling_v4.qgz) без перезаписи v1/v2/v3.

Отличия v4 от chornohora_labeling.qgz:
- Сверху добавлены два Read-Only слоя ориентиров (строго без утечек ML/S2/ESA/test):
    * todo_labeling_pins         — 55 пронумерованных полых маркеров (15 HN + 40 ZH);
    * todo_train_blocks_priority — 24 приоритетных train-блока P1..P4 (только контур).
- Слой train_polygons_pilot поднят самым первым (редактируемый), test-слои скрыты по умолчанию
  (чтобы сфокусироваться на доразметке полигонов; легко включаются галочкой).
- Selection Color почти полностью прозрачный (alpha=20 из 255).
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
QGIS_DIR = PROJECT_ROOT / "data" / "qgis"
OSM_DIR = PROJECT_ROOT / "data" / "raw" / "osm"
GPX_CURATED_DIR = PROJECT_ROOT / "data" / "raw" / "gpx" / "curated"
PROC_DIR = PROJECT_ROOT / "data" / "processed"

TARGET_CRS = "EPSG:32635"
PILOT_GPKG = QGIS_DIR / "train_polygons_pilot.gpkg"
PROJECT_QGZ = QGIS_DIR / "chornohora_labeling_v4.qgz"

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


def _outline_only_fill_symbol(color_hex: str, width_mm: float, line_style: str = "solid") -> QgsFillSymbol:
    """Return an outline-only polygon symbol (Simple Line) with no interior fill.

    [RU] Полигональный символ строго из контура (Outline: Simple Line) без заливки внутри.
    """
    sym = QgsFillSymbol()
    line_layer = QgsSimpleLineSymbolLayer(QColor(color_hex), width_mm)
    line_layer.setWidthUnit(QgsUnitTypes.RenderUnit.RenderMillimeters)
    if line_style == "dash":
        from qgis.PyQt.QtCore import Qt
        line_layer.setPenStyle(Qt.PenStyle.DashLine)
    sym.changeSymbolLayer(0, line_layer)
    return sym


def _hollow_marker(shape_name: str, color_hex: str, size_mm: float = 5.2, width_mm: float = 0.85) -> QgsMarkerSymbol:
    """Return a hollow marker without fill so satellite imagery stays unobstructed at the center.

    [RU] Полый маркер без заливки — спутниковый снимок в центре точки остаётся полностью открыт.
    """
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


def style_todo_pins(layer: QgsVectorLayer) -> None:
    categories = [
        QgsRendererCategory(
            "HN_meadow",
            _hollow_marker("diamond", "#00e5ff", size_mm=5.4, width_mm=0.9),
            "1. Meadow/bilberry 1580–1850 m (HN-01..05)",
        ),
        QgsRendererCategory(
            "HN_spruce",
            _hollow_marker("square", "#76ff03", size_mm=5.2, width_mm=0.9),
            "2. Upper spruce 1490–1565 m (HN-06..10)",
        ),
        QgsRendererCategory(
            "HN_scree",
            _hollow_marker("triangle", "#ffd600", size_mm=5.8, width_mm=0.9),
            "3. Scree >=1680 m (HN-11..15)",
        ),
        QgsRendererCategory(
            "ZHEREP",
            _hollow_marker("circle", "#ff00e5", size_mm=5.2, width_mm=0.85),
            "4. Dwarf pine / zherep 1540–1760 m (ZH-01..40)",
        ),
    ]
    layer.setRenderer(QgsCategorizedSymbolRenderer("target_group", categories))
    _apply_simple_labels(
        layer,
        "label_short",
        color="#ffffff",
        size_pt=8.5,
        bold=True,
        buffer_color="#000000",
        buffer_mm=0.95,
        y_offset_mm=4.2,
    )


def style_todo_blocks(layer: QgsVectorLayer) -> None:
    categories = [
        QgsRendererCategory(
            "P1_personal_gpx",
            _outline_only_fill_symbol("#ff00e5", 1.1),
            "P1: Empty block + personal GPX",
        ),
        QgsRendererCategory(
            "P2_osm_gpx",
            _outline_only_fill_symbol("#ff9100", 0.9),
            "P2: Empty block + OSM GPX",
        ),
        QgsRendererCategory(
            "P3_empty_subalpine",
            _outline_only_fill_symbol("#00e5ff", 0.8),
            "P3: Large empty subalpine block",
        ),
        QgsRendererCategory(
            "P4_low_count",
            _outline_only_fill_symbol("#d500f9", 0.7, line_style="dash"),
            "P4: Low zherep count (1 polygon)",
        ),
    ]
    layer.setRenderer(QgsCategorizedSymbolRenderer("priority", categories))
    _apply_simple_labels(
        layer,
        "label_text",
        color="#ffea00",
        size_pt=9.5,
        bold=True,
        buffer_color="#000000",
        buffer_mm=1.0,
    )


def style_test_subgrid(layer: QgsVectorLayer) -> None:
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


def style_test_cells(layer: QgsVectorLayer) -> None:
    """Apply outline-only transparent frames and dynamic labels offset from cell centers.

    [RU] Чистые прозрачные рамки без заливки + динамические подписи снаружи центра.
    """
    root_rule = QgsRuleBasedRenderer.Rule(None)
    rules = [
        ("Unlabeled (-1)", '"zherep_hits_0_to_9" < 0', "#ffea00", 0.9),
        ("Dwarf pine / zherep (>= 5/9)", '"zherep_hits_0_to_9" >= 5', "#ff5722", 0.8),
        ("Background / non-zherep (0..4/9)", '"zherep_hits_0_to_9" >= 0 AND "zherep_hits_0_to_9" < 5', "#29b6f6", 0.8),
    ]
    for label, expr, color_hex, width_mm in rules:
        sym = _outline_only_fill_symbol(color_hex, width_mm)
        rule = QgsRuleBasedRenderer.Rule(sym, 0, 0, expr, label)
        root_rule.appendChild(rule)

    layer.setRenderer(QgsRuleBasedRenderer(root_rule))
    label_expr = (
        "if(\"zherep_hits_0_to_9\" >= 0, "
        "to_string(\"pt_id\") || ' [' || to_string(\"zherep_hits_0_to_9\") || '/9]', "
        "'#' || to_string(\"pt_id\"))"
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


def style_train_pilot(layer: QgsVectorLayer) -> None:
    categories = [
        QgsRendererCategory(
            1,
            QgsFillSymbol.createSimple(
                {
                    "color": "255,87,34,90",
                    "outline_color": "#ff5722",
                    "outline_width": "0.6",
                    "outline_width_unit": "MM",
                }
            ),
            "1 — Dwarf pine / zherep (Pinus mugo)",
        ),
        QgsRendererCategory(
            2,
            QgsFillSymbol.createSimple(
                {
                    "color": "171,71,188,90",
                    "outline_color": "#ab47bc",
                    "outline_width": "0.6",
                    "outline_width_unit": "MM",
                }
            ),
            "2 — Green alder (Alnus)",
        ),
        QgsRendererCategory(
            0,
            QgsFillSymbol.createSimple(
                {
                    "color": "41,182,246,90",
                    "outline_color": "#29b6f6",
                    "outline_width": "0.6",
                    "outline_width_unit": "MM",
                }
            ),
            "0 — Background / hard negative",
        ),
        QgsRendererCategory(
            "",
            QgsFillSymbol.createSimple(
                {
                    "color": "180,180,180,70",
                    "outline_color": "#cccccc",
                    "outline_width": "0.5",
                    "outline_width_unit": "MM",
                }
            ),
            "Unassigned",
        ),
    ]
    layer.setRenderer(QgsCategorizedSymbolRenderer("class_id", categories))

    _hide_field(layer, "fid")
    _set_value_map(
        layer,
        "class_id",
        [
            ("1 — Dwarf pine / zherep (Pinus mugo)", 1),
            ("2 — Green alder (Alnus)", 2),
            ("0 — Background / hard negative", 0),
        ],
    )
    _set_value_map(
        layer,
        "subtype",
        [
            ("pinus_mugo", "pinus_mugo"),
            ("alnus", "alnus"),
            ("spruce", "spruce"),
            ("meadow", "meadow"),
            ("blueberry", "blueberry"),
            ("juniper", "juniper"),
            ("scree", "scree"),
            ("shadow", "shadow"),
            ("other", "other"),
        ],
    )
    _set_value_map(
        layer,
        "imagery_source",
        [("Google", "Google"), ("Esri", "Esri"), ("Google+Esri", "Google+Esri")],
    )
    img_idx = layer.fields().indexOf("imagery_source")
    if img_idx >= 0:
        layer.setDefaultValueDefinition(img_idx, QgsDefaultValue("'Google'"))


def style_spatial_blocks(layer: QgsVectorLayer) -> None:
    categories = [
        QgsRendererCategory("train", _outline_only_fill_symbol("#00e676", 0.55), "Train — draw polygons here"),
        QgsRendererCategory("test", _outline_only_fill_symbol("#ff1744", 0.85), "Test — blind test cells here (NO polygons!)"),
    ]
    layer.setRenderer(QgsCategorizedSymbolRenderer("split", categories))


def style_grid_30m(layer: QgsVectorLayer) -> None:
    layer.renderer().setSymbol(_outline_only_fill_symbol("#ffffff", 0.15))
    layer.setOpacity(0.45)


def style_osm_trails(layer: QgsVectorLayer) -> None:
    sym = QgsLineSymbol.createSimple(
        {
            "color": "#ffca28",
            "line_style": "dash",
            "line_width": "0.4",
            "line_width_unit": "MM",
        }
    )
    layer.renderer().setSymbol(sym)


def style_personal_gpx(layer: QgsVectorLayer) -> None:
    categories = [
        QgsRendererCategory(
            "summer",
            QgsLineSymbol.createSimple(
                {
                    "color": "#ff4081",
                    "line_width": "0.75",
                    "line_width_unit": "MM",
                }
            ),
            "Summer hikes (22 tracks)",
        ),
        QgsRendererCategory(
            "winter",
            QgsLineSymbol.createSimple(
                {
                    "color": "#40c4ff",
                    "line_style": "dash",
                    "line_width": "0.55",
                    "line_width_unit": "MM",
                }
            ),
            "Winter hikes (2 tracks, outside summer domain)",
        ),
    ]
    layer.setRenderer(QgsCategorizedSymbolRenderer("season", categories))
    layer.setOpacity(0.9)


def style_offtrail_gpx(layer: QgsVectorLayer) -> None:
    categories = [
        QgsRendererCategory(
            "personal",
            QgsLineSymbol.createSimple(
                {
                    "color": "#76ff03",
                    "line_width": "1.1",
                    "line_width_unit": "MM",
                }
            ),
            "Personal off-trail (>=300 m)",
        ),
        QgsRendererCategory(
            "osm_public",
            QgsLineSymbol.createSimple(
                {
                    "color": "#18ffff",
                    "line_width": "1.0",
                    "line_width_unit": "MM",
                }
            ),
            "OSM public off-trail (>=2019, >=300 m)",
        ),
    ]
    layer.setRenderer(QgsCategorizedSymbolRenderer("source", categories))
    _apply_simple_labels(
        layer,
        "\"seg_id\" || ' (' || to_int(\"length_m\") || ' m)'",
        color="#76ff03",
        size_pt=8.5,
        bold=True,
        buffer_mm=0.8,
        is_expression=True,
        placement=Qgis.LabelPlacement.Curved,
    )


def style_osm_public_gpx(layer: QgsVectorLayer) -> None:
    sym = QgsLineSymbol.createSimple(
        {
            "color": "#ff9100",
            "line_width": "0.45",
            "line_width_unit": "MM",
        }
    )
    layer.renderer().setSymbol(sym)
    layer.setOpacity(0.65)


def style_landmarks_peaks(layer: QgsVectorLayer) -> None:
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
    _apply_simple_labels(
        layer,
        "label",
        color="#ffffff",
        size_pt=9.0,
        bold=True,
        buffer_mm=0.9,
        y_offset_mm=2.2,
    )


def style_landmarks_lakes(layer: QgsVectorLayer) -> None:
    sym = QgsFillSymbol.createSimple(
        {
            "color": "64,196,255,70",
            "outline_color": "#40c4ff",
            "outline_width": "0.6",
            "outline_width_unit": "MM",
        }
    )
    layer.renderer().setSymbol(sym)
    _apply_simple_labels(
        layer,
        "name",
        color="#80d8ff",
        size_pt=8.5,
        italic=True,
        buffer_mm=0.8,
    )


def style_elevation_contours(layer: QgsVectorLayer) -> None:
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


def style_elevation_dem(layer: QgsRasterLayer) -> None:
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


def build_project() -> None:
    crs = QgsCoordinateReferenceSystem(TARGET_CRS)
    if not crs.isValid():
        raise RuntimeError(f"Failed to initialize CRS {TARGET_CRS}")

    project = QgsProject.instance()
    project.clear()
    project.setCrs(crs)
    if hasattr(Qgis, "FilePathType") and hasattr(project, "setFilePathStorage"):
        project.setFilePathStorage(Qgis.FilePathType.Relative)

    # Nearly transparent selection color so satellite imagery remains 100% visible on row select.
    # [RU] Почти полностью прозрачный цвет выделения: при выборе строки в таблице спутник виден на 100%!
    project.setSelectionColor(QColor(0, 255, 255, 20))

    extent_rect = QgsReferencedRectangle(QgsRectangle(*CHORNOHORA_EXTENT), crs)
    view_settings = project.viewSettings()
    view_settings.setDefaultViewExtent(extent_rect)
    view_settings.setPresetFullExtent(extent_rect)
    view_settings.setRestoreProjectExtentOnProjectLoad(True)

    layer_specs = [
        ("train_polygons_pilot", str(PILOT_GPKG), "ogr", True, style_train_pilot),
        ("todo_labeling_pins", str(QGIS_DIR / "todo_labeling_pins.gpkg"), "ogr", True, style_todo_pins),
        ("todo_train_blocks_priority", str(QGIS_DIR / "todo_train_blocks_priority.gpkg"), "ogr", True, style_todo_blocks),
        ("landmarks_peaks", str(QGIS_DIR / "landmarks_peaks.gpkg"), "ogr", True, style_landmarks_peaks),
        ("landmarks_lakes", str(QGIS_DIR / "landmarks_lakes.gpkg"), "ogr", True, style_landmarks_lakes),
        ("spatial_blocks_2km", str(QGIS_DIR / "spatial_blocks_2km.gpkg"), "ogr", True, style_spatial_blocks),
        ("elevation_contours_100m", str(QGIS_DIR / "elevation_contours_100m.gpkg"), "ogr", True, style_elevation_contours),
    ]

    personal_gpx_path = GPX_CURATED_DIR / "personal_24_tracks.gpkg"
    if personal_gpx_path.exists():
        layer_specs.append(("my_gpx_tracks_24", str(personal_gpx_path), "ogr", True, style_personal_gpx))

    layer_specs.extend([
        ("test_subgrid_3x3", str(QGIS_DIR / "test_subgrid_3x3.gpkg"), "ogr", False, style_test_subgrid),
        ("test_cells_blind_150", str(QGIS_DIR / "test_cells_blind_150.gpkg"), "ogr", False, style_test_cells),
        ("grid_30m_train", str(QGIS_DIR / "grid_30m_train.gpkg"), "ogr", False, style_grid_30m),
        ("osm_trails", str(OSM_DIR / "trails.gpkg"), "ogr", False, style_osm_trails),
    ])

    offtrail_gpx_path = GPX_CURATED_DIR / "offtrail_segments_v1.gpkg"
    if offtrail_gpx_path.exists():
        layer_specs.append(("offtrail_gpx_v1", str(offtrail_gpx_path), "ogr", False, style_offtrail_gpx))
    osm_gpx_path = GPX_CURATED_DIR / "osm_public_2019plus_tracks.gpkg"
    if osm_gpx_path.exists():
        layer_specs.append(("osm_gpx_2019plus", str(osm_gpx_path), "ogr", False, style_osm_public_gpx))

    layer_specs.extend([
        ("elevation_dem", str(PROC_DIR / "chornohora_fabdem_30m.tif"), "gdal", False, style_elevation_dem),
        ("Google Satellite", GOOGLE_XYZ_URI, "wms", True, None),
        ("Esri World Imagery", ESRI_XYZ_URI, "wms", True, None),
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
            layer.setReadOnly(name not in EDITABLE_LAYERS)

        project.addMapLayer(layer, False)
        node = root.addLayer(layer)
        node.setItemVisibilityChecked(checked)
        ro_flag = layer.readOnly() if provider == "ogr" else True
        print(f"[LAYER] {name:<27s} | checked={str(checked):<5s} | ro={str(ro_flag):<5s} | crs={layer.crs().authid()}")

    if not project.write(str(PROJECT_QGZ)):
        raise RuntimeError(f"Failed to save QGIS project to {PROJECT_QGZ}: {project.error()}")
    print(f"[OK] QGIS project v4 saved: {PROJECT_QGZ} | layers={len(layer_specs)} | selectionColor alpha={project.selectionColor().alpha()}")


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
