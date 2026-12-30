---
trigger: glob
globs: "pipeline/**/*.py, notebooks/**/*.ipynb"
description: "Strict rules for GEE export, EPSG:32635 grid alignment, Sentinel-2/FABDEM features, labeling, spatial validation, calibration, and layers_vN.npz assembly."
---

# Offline GIS & ML Pipeline Rules

**English** | [Русский](../../docs/ru/rules/gis-ml-pipeline.ru.md)

## 1. Unified Coordinate Grid & GEE
* **Projection & Grid:** `EPSG:32635` (UTM Zone 35N), cell size strictly `30 x 30 m`; raw GEE export is `1333 x 833` (`X_MIN = 294000`, `Y_MAX = 5346000`), cleaned working grid after cropping the empty western UTM 34N strip (`col < 200` in `pipeline/prepare_step2_qgis.py`) is strictly `1133 x 833` cells (`943,789` nodes; `X_MIN = 300000`, `Y_MAX = 5346000`).
* **GEE Alignment:** Export strictly via explicit `crs`, `crsTransform`, and `dimensions` (NEVER pass `scale` or `region` alongside `crsTransform`). Grid origin must be evenly divisible by `10 m` and `30 m` (exact `3 x 3` Sentinel-2 pixels per `30 m` cell).
* **Projection-Reset Guard:** After `.median()` and `.mosaic()`, always call `.setDefaultProjection(...)` before `.reduceResolution(...)` or `.resample('bilinear')`.
* **UTM Zone 35N:** Filter the Sentinel-2 collection by `MGRS_TILE` starting with `"35"` to prevent mixing UTM 34N/35N grids.

## 2. Data Sources & Feature Engineering
* **Topography (`FABDEM 30m`):**
  * Reproject from `EPSG:4326` to `EPSG:32635` explicitly via `bilinear`. Claims of "no interpolation" are forbidden.
  * Derivatives **for ML:** elevation `h`, **Horn slope magnitude** `|slope|` (signed pixel slope is undefined!), aspect (`sin`, `cos` of azimuth), solar illumination `cos(i)`.
  * Derivatives **for router:** directed edge slope `S_uv = (h_v - h_u) / l_uv` (computed in the router) and unsmoothed maximum local cell slope `slope_max` (for the `> 35°` hazard barrier mask).
* **Spectral Features (`COPERNICUS/S2_SR_HARMONIZED` + `Cloud Score+`):**
  * Strictly use `S2_SR_HARMONIZED` (due to the `+1000` offset in Processing Baseline 04.00).
  * **Summer median composite (`~01.07–15.09`):** `reduceResolution(ee.Reducer.mean())` across `B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12` (including red-edge) plus `NDVI`, `NDMI`. `NBR` is excluded.
  * **Sub-pixel texture:** Compute `reduceResolution(ee.Reducer.stdDev())` **strictly on 10 m bands** (`B2, B3, B4, B8`) and `NDVI`. Computing `stdDev` on 20 m `B11`, `B12`, or `NDMI` is **forbidden** (grid phase-shift artifacts).
  * **Autumn median composite (`~20.09–20.10`, prior to persistent snow, NDSI-filtered):** `NDVI_autumn`, `NDMI_autumn` (`mean`), and phenological deltas `dNDVI`, `dNDMI`.
  * **Quality layer (`clear_obs`):** Count of cloud-free summer observations. Use ONLY as a reliability/warning mask; **NEVER pass as an ML feature**.
* **Background (`ESA WorldCover 10m`):** Aggregate to `30 m` strictly as **class fractions** `esa_frac[k]` (NOT mode), summing to `1.0` across all classes.
* **OSM Vector Layers:**
  * Trails (`highway=path,track,footway`) and access roads (`highway=unclassified,service,residential,tertiary`): 8-connected rasterization (override ML, water penalty, and `slope_max > 35°` barrier in the cost model).
  * Rivers & streams (`waterway=river,stream` + `natural=water` polygons with `water=river`): finite water-crossing penalty mask (never `inf`).
  * Standing lakes (`natural=water` where `water != 'river'`): hard barrier `inf`.
  * Cliffs (`natural=cliff`): `rasterio.features.rasterize(..., all_touched=True)` -> `inf`.
  * Protected areas (Carpathian Biosphere Reserve, Carpathian National Nature Park / WDPA), major valley rivers (`major_river`), and border zone: UI warning masks.

## 3. ML Domain, Labeling & Leakage Prevention
* **ML Application Domain:** Train and infer strictly inside the **subalpine belt mask** (`h >= 1200 m`); outside the mask, use baseline `esa_frac[k]` only.
* **Target Class:** Dense impassable subalpine krummholz (primary class: dense dwarf pine *Pinus mugo*, locally *zherep*; green alder *Alnus alnobetula* is sub-tagged, with the final decision to include in class `1` or treat as a hard negative made from the Weeks 1–2 pilot).
* **Spatial Split:** `~2 x 2 km` blocks inside the subalpine mask, stratified by macro-aspect and elevation into `Train` (`~75%`) and sealed `Gold Standard Test` (`~25%`). Random pixel-wise splits are forbidden.
* **Train (60–80 polygons):** Area `>= 0.5 ha`, MMU `0.09 ha`, internal negative buffer `>= 1` cell (`30 m`), record imagery date, enforce quotas across aspect/elevation/patch size, **cap at 25–50 pixels per polygon** (or `1/n` sample weight). Must include verified ESA background and *hard negatives* (subalpine meadows, bilberry heath, juniper, upper spruce treeline, shaded north-facing slopes, scree/talus, and alder if excluded).
* **Gold Standard Test (150 cells of `30 m`):** Stratified random sampling strictly inside test blocks (target balance `>= 60–75` positive cells) retaining stratum weights (Olofsson et al., 2014). Blind labeling on a `3 x 3` dot grid (`>= 5/9` -> class `1`); **do not discard** mixed cells — isolate them as a dedicated analysis stratum.
* **Labeling Consistency Check (pilot):** Blind relabeling of 20% (`~30`) control points after 1–2 weeks; target threshold Cohen's kappa `kappa >= 0.7`.
* **Test Isolation:** `Gold Standard Test` is strictly off-limits for training, hyperparameter tuning, `Rule-based` threshold selection, calibration, and the null-signal pilot test. Evaluate on the test set **exactly once** after freezing the model.

## 4. Calibration, Uncertainty & Output Artifacts
* **Calibration (no separate calibration split, no prior-shift bias):**
  * Fit Platt Scaling (`sigmoid`; Isotonic is **forbidden** due to small sample size) on out-of-fold predictions of spatial-block `GroupKFold` (account for `FrozenEstimator` in `scikit-learn >= 1.6`).
  * Apply analytical logit prior-shift correction (Saerens et al., 2002):
    `logit(P_real) = logit(P_train) + ln((pi_real * (1 - pi_train)) / (pi_train * (1 - pi_real)))`,
    where `pi_real` is estimated via stratified weights.
* **Epistemic Uncertainty:** Compute via CatBoost virtual ensembles (`virtual_ensembles_predict`, Malinin et al., ICLR 2021) -> `unc_ens` layer. Do NOT use binary entropy `H(v)` or custom AOA/DI.
* **Output Artifacts in `data/artifacts/`:**
  * `layers_vN.npz` (`~25–40 MB`): primitives only (`dem`, `slope_max`, `p_zherep`, `unc_ens`, `clear_obs`, `esa_frac`, masks `trail`, `water`, `cliff`, `protected`, `subalpine`, `component_id`, `affine`, `crs`). No baked cost weights!
  * `manifest.json`: data version, input hashes, `crsTransform` parameters, model version.
  * Pre-rendered `P_zherep` and `unc_ens` PNG overlays in `EPSG:3857` (via `gdalwarp`).
