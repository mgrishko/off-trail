import ee

# Insert your Google Cloud / GEE project ID
# [RU] Вставь ID своего проекта в Google Cloud / GEE
ee.Initialize(project="prime-elf-343308")

# Unified Chornohora grid: EPSG:32635, 30x30 m, 1333x833 cells (39.99 x 24.99 km)
# Coverage: E [294000..333990], N [5321010..5346000] (Kvasy to Dzembronia, Pip Ivan to Zarosliak)
# [RU] Единая сетка Черногоры: EPSG:32635, 30x30 м, 1333x833 ячеек (39.99 x 24.99 км)
# [RU] Покрытие: E [294000..333990], N [5321010..5346000]
# [RU] (от Квасов до Дземброни, от Поп-Ивана до Заросляка)
CRS = "EPSG:32635"
X_MIN = 294000
Y_MAX = 5346000
DIMENSIONS = "1333x833"

TRANSFORM_30M = [30, 0, X_MIN, 0, -30, Y_MAX]
TRANSFORM_10M = [10, 0, X_MIN, 0, -10, Y_MAX]
TRANSFORM_20M = [20, 0, X_MIN, 0, -20, Y_MAX]

# AOI polygon for filtering GEE collections (with a small buffer around the grid)
# [RU] Полигон для фильтрации коллекций (с небольшим запасом вокруг сетки)
roi = ee.Geometry.Rectangle(
    [X_MIN - 1000, Y_MAX - 833 * 30 - 1000, X_MIN + 1333 * 30 + 1000, Y_MAX + 1000],
    proj=CRS,
    evenOdd=False,
)

# ---------------------------------------------------------------------------
# 1. Sentinel-2 SR Harmonized + Cloud Score+ (strictly UTM zone 35N)
# [RU] 1. Sentinel-2 SR Harmonized + Cloud Score+ (строго зона UTM 35N)
# ---------------------------------------------------------------------------
# 3 seasons to completely fill cloud gaps across the Carpathians
# [RU] 3 сезона для полного закрытия облачных дыр в Карпатах
YEARS = [2024, 2025, 2026]


def get_s2_masked_collection(start_md: str, end_md: str, years: list[int], filter_snow: bool = False):
    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(roi)
        .filter(ee.Filter.stringStartsWith("MGRS_TILE", "35"))
    )
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED").filterBounds(roi)

    cols = []
    for y in years:
        f = ee.Filter.date(f"{y}-{start_md}", f"{y}-{end_md}")
        cols.append(s2.filter(f).linkCollection(cs, ["cs_cdf"]))

    merged = cols[0]
    for c in cols[1:]:
        merged = merged.merge(c)

    def _mask(img):
        clear = img.select("cs_cdf").gte(0.60)
        if filter_snow:
            # Filter out early October snow along the main ridge
            # [RU] Отсечка раннего октябрьского снега на гребне
            ndsi = img.normalizedDifference(["B3", "B11"])
            clear = clear.And(ndsi.lt(0.20))
        return img.updateMask(clear).divide(10000.0)

    return merged.map(_mask)


# Summer composite (July 1 - September 15)
# [RU] Летний композит (01.07 - 15.09)
s2_sum_col = get_s2_masked_collection("07-01", "09-15", YEARS, filter_snow=False)
s2_sum_med = s2_sum_col.median()

# 10 m bands + NDVI (mean and stdDev strictly computed at 10 m)
# [RU] 10-метровые каналы + NDVI (mean и stdDev строго по 10 м)
s2_10m = (
    s2_sum_med.select(["B2", "B3", "B4", "B8"])
    .addBands(s2_sum_med.normalizedDifference(["B8", "B4"]).rename("NDVI"))
    .setDefaultProjection(crs=CRS, crsTransform=TRANSFORM_10M)
)
s2_10m_mean = s2_10m.reduceResolution(
    reducer=ee.Reducer.mean(), maxPixels=64
).rename(["B2_mean", "B3_mean", "B4_mean", "B8_mean", "NDVI_sum_mean"])

s2_10m_std = s2_10m.reduceResolution(
    reducer=ee.Reducer.stdDev(), maxPixels=64
).rename(["B2_std", "B3_std", "B4_std", "B8_std", "NDVI_sum_std"])

# 20 m bands (incl. red-edge) + NDMI (mean only, no stdDev)
# [RU] 20-метровые каналы (вкл. red-edge) + NDMI (только mean, без stdDev)
s2_20m = (
    s2_sum_med.select(["B5", "B6", "B7", "B8A", "B11", "B12"])
    .addBands(s2_sum_med.normalizedDifference(["B8", "B11"]).rename("NDMI"))
    .setDefaultProjection(crs=CRS, crsTransform=TRANSFORM_20M)
)
s2_20m_mean = s2_20m.reduceResolution(
    reducer=ee.Reducer.mean(), maxPixels=64
).rename(["B5_mean", "B6_mean", "B7_mean", "B8A_mean", "B11_mean", "B12_mean", "NDMI_sum_mean"])

# Number of clear summer observations (data quality layer, not an ML feature)
# [RU] Число чистых летних наблюдений (слой качества данных, не признак ML)
clear_obs = (
    s2_sum_col.select("B4")
    .count()
    .setDefaultProjection(crs=CRS, crsTransform=TRANSFORM_10M)
    .reduceResolution(reducer=ee.Reducer.min(), maxPixels=64)
    .rename("clear_obs")
    .toFloat()
)

# Autumn composite (September 20 - October 20, prior to persistent snow)
# [RU] Осенний композит (20.09 - 20.10, до устойчивого снега)
s2_aut_med = get_s2_masked_collection("09-20", "10-20", YEARS, filter_snow=True).median()

aut_ndvi = (
    s2_aut_med.normalizedDifference(["B8", "B4"])
    .setDefaultProjection(crs=CRS, crsTransform=TRANSFORM_10M)
    .reduceResolution(reducer=ee.Reducer.mean(), maxPixels=64)
    .rename("NDVI_aut_mean")
)
aut_ndmi = (
    s2_aut_med.normalizedDifference(["B8", "B11"])
    .setDefaultProjection(crs=CRS, crsTransform=TRANSFORM_20M)
    .reduceResolution(reducer=ee.Reducer.mean(), maxPixels=64)
    .rename("NDMI_aut_mean")
)

s2_stack = ee.Image.cat([
    s2_10m_mean, s2_20m_mean, s2_10m_std, aut_ndvi, aut_ndmi, clear_obs
]).toFloat()

# ---------------------------------------------------------------------------
# 2. FABDEM 30 m elevation (explicit bilinear resampling)
# [RU] 2. Рельеф FABDEM 30m (явный bilinear)
# ---------------------------------------------------------------------------
fabdem_col = ee.ImageCollection("projects/sat-io/open-datasets/FABDEM").filterBounds(roi)
fabdem_proj = fabdem_col.first().projection()
fabdem = (
    fabdem_col.mosaic()
    .setDefaultProjection(fabdem_proj)
    .resample("bilinear")
    .rename("dem")
    .toFloat()
)

# ---------------------------------------------------------------------------
# 3. ESA WorldCover 10 m -> per-class area fractions in 30 m grid cells
# [RU] 3. ESA WorldCover 10m -> доли классов в 30-метровой ячейке
# ---------------------------------------------------------------------------
esa = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
ESA_CLASSES = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]

esa_fracs = ee.Image.cat([
    esa.eq(code)
    .toFloat()
    .reduceResolution(reducer=ee.Reducer.mean(), bestEffort=True, maxPixels=64)
    .rename(f"esa_frac_{code}")
    for code in ESA_CLASSES
]).toFloat()

# ---------------------------------------------------------------------------
# 4. Launch Google Drive exports (strictly crs + crsTransform + dimensions)
# [RU] 4. Запуск экспорта на Google Drive (строго crs + crsTransform + dimensions)
# ---------------------------------------------------------------------------
exports = [
    ("chornohora_s2_30m", s2_stack),
    ("chornohora_fabdem_30m", fabdem),
    ("chornohora_esa_frac_30m", esa_fracs),
]

for name, img in exports:
    task = ee.batch.Export.image.toDrive(
        image=img,
        description=name,
        folder="offtrail_chornohora_v3",
        fileNamePrefix=name,
        crs=CRS,
        crsTransform=TRANSFORM_30M,
        dimensions=DIMENSIONS,
        fileFormat="GeoTIFF",
        maxPixels=1e9,
    )
    task.start()
    print(f"Started export task: {name}")