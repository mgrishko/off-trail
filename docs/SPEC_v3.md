# Project Knowledge Base v3 (Single Source of Truth): Off-Trail Routing System (Chornohora)

**English** | [Русский](SPEC_v3.ru.md)

> **Document status:** Final technical specification following technical audit (CTO), scientific ML review (Professor), and engineering synthesis (Principal Engineer). Use as the Single Source of Truth (SSoT) for implementation and thesis writing.

---

## 0. Frozen Decisions Log (Do Not Reopen in Future Sessions)

To avoid repeating settled discussions, the following architectural and methodological trade-offs are locked in:

* **Timeline & balance:** Hard limit of **12 weeks** (1 developer); 60% geodata, ML, and experimental validation, 40% routing engine, API, UI, and containerization.
* **Service seasonality:** Strictly the **summer hiking season (summer low-water season)**. The autumn Sentinel-2 composite is used **strictly offline as a phenological ML feature** (separates evergreen dwarf pine from deciduous shrubs and grasses).
* **Rivers & streams:** All rivers and streams within the study area (`waterway=river,stream` + `natural=water` polygons with `water=river`) are **readily fordable during summer low-water season** with a moderate finite crossing penalty (`water_crossing_penalty_s = 60 s`, `esa_weights[80] = 4.0`, `esa_water_impassable = false`), never $\infty$. Bridges and crossings on trails and access roads (`trail`/`road`) override the water penalty; major valley rivers (`major_river`) are flagged as UI warnings.
* **Hard barriers ($\infty$):** OSM cliffs (`natural=cliff`, rasterized with `all_touched=True`), standing lakes `lake` (`natural=water`, `water != 'river'`), and unsmoothed maximum local slope to the 8 neighbors `slope_max_deg` $> 35^\circ$ ($|G| > 0.70$) outside marked OSM trails and access roads (`trail`/`road`).
* **Manual labeling volume:** Fixed at **60–80 training polygons + 150 stratified test cells** (the statistical power limitation for distinguishing RF vs CatBoost is accepted explicitly and documented in the thesis text).
* **Deployment infrastructure:** `Dockerfile` + **`docker-compose.yml`** (single-command launch via `docker compose up --build`, mounting `layers_vN.npz` and `cost_config.yaml` as read-only volumes).
* **Excluded from MVP (deferred to Future Work):** "After-rain" mode, PostGIS, MapLibre GL JS, $\text{HPA}^*$, binary entropy $H(v)$ as a scientific quantity, ECE, custom AOA/DI from scratch, Jensen heuristic $h_2(n)$, risk parameter $\kappa$, DTW, GPX duration MAE, standalone `/profile` endpoint, Hansen GFC layer, `locust` load testing.

---

## 1. Objective, Scope & Formal Scientific Hypotheses

* **Thesis objective:** Improve the reliability of the traversability map for off-trail hiking route calculation in the subalpine belt of the Chornohora massif (Ukrainian Carpathians) by refining ESA WorldCover with a calibrated probabilistic model of dense dwarf pine built from Sentinel-2 and FABDEM data, with quantitative evaluation of route-level impact.
* **ML application domain:** The model is applied strictly inside the **subalpine belt mask** ($h \ge 1200\text{ m}$); outside the mask, baseline ESA WorldCover class fractions are used.
* **Target correction class:** Dense impassable subalpine krummholz (primary class: dense dwarf pine *Pinus mugo*, locally *zherep*; green alder *Alnus alnobetula* is sub-tagged, with the final decision to include it in the positive class or isolate it as a hard negative made from the Week 1 pilot).
* **Formal hypotheses (pre-registered before experiments; a null result is accepted a priori):**
  * **$H_1$ (detection quality):** On a spatially independent test set, the calibrated classifier achieves statistically higher dwarf-pine recall at comparable precision than `ESA WorldCover Proxy` and `Rule-based Baseline` ($H_0$: the 95% confidence interval of the difference includes $0$).
  * **$H_2$ (spectral contribution):** Sentinel-2 spectral and phenological features deliver a statistically significant performance gain over FABDEM topographic morphometry alone.
  * **$H_3$ (decision-level utility):** Routes planned over the ML-refined map reduce intrusion length into reference dwarf-pine thickets and align better with off-trail corridors than baseline ESA WorldCover, at a controlled travel-time overhead.

---

## 2. System Architecture (Data Decoupled from Weights)

Traversal weights are **never baked** into the binary raster artifact. The offline pipeline exports primitives only, and the traversal cost surface is vectorized at service startup from a YAML configuration file.

```text
+---------------------------------------------------------------------------------------+
|                         Offline GIS & ML Pipeline (pipeline/)                         |
|                                                                                       |
|  [GEE: S2_SR_HARMONIZED Summer + Autumn (Cloud Score+, reduceResolution),             |
|        FABDEM bilinear, ESA WorldCover fractions, clear_obs mask]                     |
|  + [OSM: trails, rivers/streams, natural=cliff, CBR/CNNP borders] + [QGIS Labeling]   |
|                                         |                                             |
|                                         v                                             |
|  [ESA-proxy | Rule-based | LogReg | RF | CatBoost + Spatial OOF Platt + Saerens]      |
|                                         |                                             |
|                                         v                                             |
|  layers_vN.npz (primitives: DEM, slope_max, P_zherep, unc_ens, clear_obs, esa_frac[k],|
|                 masks, component_id, affine/CRS) + manifest.json + PNG (EPSG:3857)    |
+---------------------------------------------------------+-----------------------------+
                                                          | docker-compose volume (ro)
                                                          | startup (~10 ms):
                                                          | cost_config.yaml -> 8-graph
                                                          v
+---------------------------------------------------------------------------------------+
|                Online Service (Docker Compose: 1 FastAPI Process + Numba)             |
|                                                                                       |
|  POST /route --> Numba A* (@njit, nogil=True) --> Douglas-Peucker + Supercover        |
|                  |_ GeoJSON, elevation profile, time, segment flags, data_version     |
|  POST /gpx   --> Stateless GPX export from submitted geometry                         |
|  static/     --> Leaflet SPA (ESA vs ML, P_zherep, unc_ens, profile, disclaimer)      |
+---------------------------------------------------------------------------------------+
```

---

## 3. Geodata, Coordinate Grid & GEE Pipeline

* **Unified coordinate grid:** UTM Zone 35N (`EPSG:32635`), cell size $30 \times 30\text{ m}$; cleaned working grid in `data/processed/` is **`1133 × 833` cells** (`943,789` nodes, `X_MIN = 300000`, `Y_MAX = 5346000`), obtained by cropping the empty western UTM 34N strip (`col < 200` in `pipeline/prepare_step2_qgis.py`) from the raw $1333 \times 833$ GEE export (`X_MIN = 294000`).
* **Strict GEE alignment:** Export exclusively via explicit `crsTransform` (never `scale`), with grid origin evenly divisible by the 10 m Sentinel-2 grid (exact $3 \times 3$ S2 pixels per $30\text{ m}$ cell). Enforce that tiles originate from UTM Zone 35N.
* **Topography (`FABDEM 30m`):** Reprojected from its native `EPSG:4326` grid ($1''$, $\approx 31 \times 21\text{ m}$ at $48^\circ\text{N}$) into `EPSG:32635` using `bilinear` resampling (explicitly documented in the methodology; claims of "no interpolation" are forbidden). Derived layers:
  * *for the ML classifier:* elevation $h$, **Horn ($3\times 3$) slope magnitude** `slope_deg` (signed pixel slope is undefined), aspect ($\sin, \cos$ of azimuth), solar illumination $\cos(i)$;
  * *for the router:* directed edge slope $S_{uv} = \Delta h / \ell_{uv}$ (Tobler's hiking function) and unsmoothed maximum local slope to the 8 neighbors `slope_max_deg` (hazard barrier mask).
* **Spectral features (`COPERNICUS/S2_SR_HARMONIZED` + `Cloud Score+`):** Using the harmonized collection is mandatory due to the $+1000$ offset introduced in Processing Baseline 04.00; 3 summer–autumn seasons (`2024–2026`) are composited.
  * *Summer median composite ($\approx \text{01.07–15.09}$):* explicit `reduceResolution(ee.Reducer.mean())` across `B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12` (including red-edge) plus `NDVI = (B8 - B4)/(B8 + B4)` and `NDMI = (B8 - B11)/(B8 + B11)` (redundant `NBR` is excluded).
  * *Sub-pixel texture:* `reduceResolution(ee.Reducer.stdDev())` computed **strictly on 10 m bands** (`B2, B3, B4, B8`) and `NDVI` (20 m `B11`/`B12` and `NDMI` `std` are forbidden to avoid grid phase-shift artifacts).
  * *Autumn median composite ($\approx \text{20.09–20.10}$, prior to persistent snow):* `NDVI_autumn`, `NDMI_autumn` (`mean`), and phenological deltas $\Delta\text{NDVI}$, $\Delta\text{NDMI}$.
  * *Data quality layer (not an ML feature):* number of cloud-free observations in the summer composite (`clear_obs`) for the reliability mask.
* **Background land cover (`ESA WorldCover 10m`):** Aggregated onto the 30 m grid strictly as **class fractions** `esa_frac[k]` (not mode) so the baseline cost varies smoothly:
  $$w_{\text{ESA}}(v) = \sum_{k} \text{frac}_k(v) \cdot w_k$$
* **OSM vector layers & regulatory boundaries:**
  * Trails (`highway=path,track,footway`) and access roads (`highway=unclassified,service,residential,tertiary`) — 8-connected rasterization (override ML, water penalty, and `slope_max_deg > 35°` in the cost model).
  * Rivers and streams (`waterway=river,stream` + `natural=water` polygons with `water=river`) — finite water-crossing penalty mask (readily fordable in summer low-water season, never $\infty$).
  * Standing lakes (`natural=water`, `water != 'river'`) $\to \infty$.
  * Cliffs (`natural=cliff`) — rasterized via `rasterio.features.rasterize(..., all_touched=True)` $\to \infty$.
  * Protected areas (`protected`: Carpathian Biosphere Reserve and Carpathian National Nature Park boundaries), major valley rivers (`major_river`), and border zone — UI warning masks (accompanied by an explicit disclaimer).

---

## 4. Labeling, ML Models, Calibration & Uncertainty

### 4.1. Labeling & Spatial Partitioning
* **Spatial blocks:** Grid of $\approx 2 \times 2\text{ km}$ blocks inside the subalpine mask (block size checked against residual spatial autocorrelation range). Stratified block split by macro-aspect and elevation into `Train` ($\approx 75\%$) and sealed `Gold Standard Test` ($\approx 25\%$).
* **Training set (`Train`):**
  * **60–80 manual polygons** of dense dwarf pine digitized in QGIS over sub-meter imagery (recording imagery date; polygon area $\ge 0.5\text{ ha}$, minimum mapping unit $0.09\text{ ha}$, internal negative buffer $\ge 1$ cell to eliminate georeferencing shift and edge pixels).
  * Quotas across aspects, elevations, macro-slopes, and patch sizes; **cap of 25–50 pixels per polygon** (or $1/n$ weighting) to prevent spatial pseudo-replication.
  * Negatives: stratified verified ESA background plus mandatory subalpine *hard negatives* (subalpine meadows, bilberry heath, juniper, upper spruce treeline, shaded north-facing slopes, scree/talus, and green alder if not merged with dwarf pine).
* **Test set (`Gold Standard Test Set`):**
  * **150 control cells ($30\text{ m}$)** drawn via **stratified random sampling** strictly inside sealed test blocks (target balance $\ge 60\text{--}75$ positive cells) with stratum weights preserved for unbiased accuracy estimation (Olofsson et al., 2014).
  * **Blind labeling** on a $3 \times 3$ dot grid inside each cell over high-resolution imagery (positive class at cover fraction $\ge 5/9$). Mixed cells are **never discarded**, but tracked in a separate analysis stratum.
  * Strict isolation: the test set is sealed from training, hyperparameter tuning, threshold tuning, and calibration; evaluated **exactly once** after model freeze.
* **Labeling consistency audit (pilot, Weeks 1–2):** Blind relabeling of 20% ($\approx 30$) control points after 1–2 weeks; target threshold Cohen's kappa $\kappa \ge 0.7$.

### 4.2. Models, Calibration & Uncertainty
* **5 compared models:**
  1. `ESA WorldCover Proxy` (explicitly fixed baseline: `Shrubland (20)` class inside the subalpine mask; optionally also `Shrubland U Tree` above $h_0$).
  2. `Rule-based Heuristic Baseline`: $\hat{y}_{\text{rule}}(v) = \mathbb{I}(h(v) \in [h_{\min}, h_{\max}] \land \text{NDVI}(v) \ge \tau_{\text{NDVI}} \land \text{NDMI}(v) \ge \tau_{\text{NDMI}})$; thresholds chosen via Grid Search strictly on training blocks.
  3. `Logistic Regression (L2)` with feature standardization (tests necessity of nonlinearity).
  4. `RandomForest`.
  5. `CatBoostClassifier` (primary model; compact grid `depth` $\in \{4, 6\}$, `l2_leaf_reg` $\in \{3, 10\}$, early stopping on a spatial fold; justified as strong tabular gradient boosting with robust defaults and native virtual-ensemble support).
* **Calibration without a separate calibration split (leak-free and prior-shift corrected):**
  * Platt Scaling (`sigmoid`; Isotonic is excluded due to small sample size) is fitted on out-of-fold predictions from spatial-block `GroupKFold` (ensure `FrozenEstimator` compatibility for `scikit-learn` $\ge 1.6$).
  * Because training prevalence $\pi_{\text{train}}$ is artificially inflated relative to true mask prevalence $\pi_{\text{real}}$ (estimated via stratified weights), an analytical logit prior-shift correction is applied (Saerens et al., 2002):
    $$\text{logit}(P_{\text{real}}) = \text{logit}(P_{\text{train}}) + \ln\frac{\pi_{\text{real}}(1 - \pi_{\text{train}})}{\pi_{\text{train}}(1 - \pi_{\text{real}})}$$
  * Calibration is reported in a separate before/after table (`Log-Loss`, `Brier Score`, 5-bin reliability diagram with bootstrap CIs), not as a "sixth model" (Platt scaling is monotonic and does not change PR-AUC / ROC-AUC).
* **Epistemic uncertainty:** **CatBoost virtual ensembles** (`virtual_ensembles_predict`, Malinin et al., ICLR 2021) $\to$ `unc_ens` layer + low-observation reliability mask `clear_obs`.

---

## 5. Mathematical Cost Model & Routing Engine (Numba $A^*$)

### 5.1. Cost Function (Configured via `cost_config.yaml`)
At service startup, the resistance matrix $\eta(v)$ and 8 directed edge-cost arrays (`float32`) are assembled from `layers_vN.npz` primitives in $\approx 10\text{ ms}$:

$$\eta_{\text{ML}}(v) = \big(1 - P_{\text{zherep}}(v)\big) \cdot w_{\text{ESA}}(v) + P_{\text{zherep}}(v) \cdot w_{\text{zherep}}$$

$$c(u \to v) = \frac{\eta_{uv} \cdot \ell_{uv}}{v_T(S_{uv})} + p_{\text{water}}(v), \quad \eta_{uv} = \frac{\eta_u + \eta_v}{2}, \quad v_T(S) = 6 \cdot e^{-3.5|S + 0.05|}\text{ km/h}$$

where $\ell_{uv} \in \{30, 30\sqrt{2}\}\text{ m}$ is horizontal step length and $S_{uv} = (h_v - h_u)/\ell_{uv}$. The formula $\eta_{\text{ML}}(v)$ represents the risk-neutral expected traversal time under a Bernoulli land-cover model.

* **Critical OSM trail & road priority rule:** Marked trails (`trail`) and access roads (`road`) **override ML predictions, the water penalty, and the `slope_max_deg > 35°` barrier**, always receiving $\eta_{\min} = 1.0$ so established corridors and bridges remain passable.
* **Weight normalization (defined in `config/cost_config.yaml`, frozen prior to Experiment #2):**
  * OSM trail / access road: $\eta_{\min} = 1.0$.
  * Off-trail open meadow / polonyna (`ESA 30`): $\eta = 1.6$ (within $1.5\text{--}1.67$, matching Tobler's $\times 0.6$ off-trail factor); forest (`ESA 10`): `2.1`; shrubland (`ESA 20`): `4.5`; scree/bare (`ESA 60`): `2.2`.
  * Dense dwarf pine (*zherep*): $w_{\text{zherep}} = 15.0$ (baseline value within $10\text{--}30$; tested across sensitivity multipliers $\times \{0.5, 1, 2, 5\}$).
  * Rivers & streams (summer low-water): easy summer ford — additive entry penalty $p_{\text{water}} = 60\text{ s}$ (`water_crossing_penalty_s = 60.0`), weight `esa_weights[80] = 4.0`, `esa_water_impassable = false` (discourages walking along riverbeds while permitting perpendicular crossings).
* **Risk-averse cost (offline, Experiment #3):** Entropic risk measure parameterized by $\theta > 0$ ($\text{h}^{-1}$), computed via `logaddexp`:
  $$c_v^\theta = \frac{1}{\theta} \ln\Big[(1 - p)\,e^{\theta t_v w_{\text{ESA}}} + p\,e^{\theta t_v w_{\text{zherep}}}\Big]$$
  where $t_v = \ell_{uv} / v_T(S_{uv})$. This measure is strictly additive, monotonic in $p$, converges to $\mathbb{E}[t_v \eta]$ as $\theta \to 0$, and preserves $A^*$ heuristic admissibility ($c_v^\theta \ge t_v \min(w_{\text{ESA}}, w_{\text{zherep}}) \ge \ell \eta_{\min} / V_{\max}$).

### 5.2. Graph Topology, $A^*$ & Topologically Safe Smoothing
* **Hard barriers ($\infty$):** `natural=cliff` (`all_touched=True`), standing lakes `lake` (`natural=water`, `water != 'river'`), and `slope_max_deg` $> 35^\circ$ ($|G| > 0.70$) outside `trail`/`road`.
* **No diagonal corner-cutting:** A diagonal transition $u \to v$ is allowed only when both orthogonally adjacent cells are passable ($\ne \infty$).
* **Connectivity:** Connected components are precomputed offline (`scipy.ndimage.label`) for $O(1)$ unreachability responses and snapping A/B endpoints to the nearest passable cell in the same component.
* **$A^*$ implementation:** `Python + Numba (@njit(nogil=True, cache=True))` using a custom binary heap over preallocated arrays (`g` in `float64`, edge weights in `float32`).
* **Admissible and consistent heuristic:**
  $$h(n) = \frac{d_{\text{euclid}}(n, \text{goal}) \cdot \eta_{\min}}{V_{\max}}, \quad \eta_{\min} = 1.0, \quad V_{\max} = 6.0\text{ km/h}$$
  Guarantees exact path optimality **on the discrete 8-connected graph** whenever $\eta_{uv} \ge \eta_{\min}$, $v_T \le V_{\max}$, $p_{\text{water}} \ge 0$, and SI units (seconds/meters) are consistent.
* **Correctness verification & benchmark:**
  * 100% cost match against reference `scipy.sparse.csgraph.dijkstra` (relative error $\le 10^{-6}$) on $1,000$ random pairs;
  * property tests: zero $\infty$-cells on raw and smoothed paths, empirical check $h \le C^*$;
  * measured `p50`/`p95`/`p99` latencies across $1/5/10/20/40\text{ km}$ pairs (realistic SLA target $\le 0.5\text{--}2\text{ s}$).
* **Safe smoothing:** Douglas–Peucker simplification validating each candidate chord via **supercover traversal (Amanatides–Woo algorithm)**. A shortcut is accepted only if it touches zero $\infty$-cells **and** increases actual route cost by $\le 1\text{--}2\%$ (preventing corner-cutting through dwarf pine). Final duration is recomputed along the smoothed geometry.

---

## 6. Engineering Implementation & Docker Compose

* **Offline pipeline artifacts (`pipeline/`):**
  * `layers_vN.npz` ($\approx 25\text{--}40\text{ MB}$): `dem`, `slope_max`, `p_zherep`, `unc_ens`, `clear_obs`, `esa_frac[k]`, masks (`trail`, `road`, `water`, `major_river`, `lake`, `cliff`, `protected`, `subalpine`), `component_id`, `affine`, `crs`;
  * `manifest.json`: data version, source file hashes, `crsTransform` grid metadata, model version;
  * `cost_config.yaml`: land-cover traversal weights and penalties;
  * pre-rendered $P_{\text{zherep}}$ and `unc_ens` PNG overlays in `EPSG:3857` (`gdalwarp`).
* **Backend (`FastAPI`, 1 worker process + threadpool):** Loads matrices into RAM and warms up Numba JIT at startup (a single process avoids duplicating matrices across workers; `nogil=True` enables concurrency).
  * `POST /route` — accepts A/B coordinates and routing mode (`esa` / `ml`), returns route GeoJSON, elevation profile, time estimate range (e.g., $\pm 30\%$), segment risk flags (off-trail share, high `unc_ens`, low `clear_obs`, slope $> 25^\circ$, stream crossings, protected areas), and `data_version`.
  * `POST /gpx` — stateless GPX generation (`gpxpy`) from submitted geometry.
* **Frontend (`static/`):** Single HTML/JS page on **Leaflet** (no bundler, no React, no MapLibre):
  * A/B click interaction $\to$ toggle or side-by-side **"ESA route vs ML route"** comparison;
  * $P_{\text{zherep}}$ and `unc_ens` overlays (`L.imageOverlay`), risk-colored route segments;
  * elevation profile, GPX download, unreachable/snapping feedback;
  * explicit disclaimer ($30\text{ m}$ resolution, imagery dates, summer low-water assumption, protected areas, excludes weather/windfall/micro-cliffs, not a substitute for navigation skills).
* **Containerization (`Dockerfile` + `docker-compose.yml`):**
  * single service container launched via `docker compose up --build`;
  * `layers_vN.npz`, `manifest.json`, and `cost_config.yaml` mounted as `:ro` volumes (weight updates require no image rebuild);
  * Numba cache persisted inside the image or volume for fast cold starts.

---

## 7. Experimental Protocol

### 7.1. Experiment #1 (Pixel Level — Classification, Ablation, Calibration)
* **5-model comparison** (`ESA-proxy`, `Rule-based`, `LogReg`, `RF`, `CatBoost`) on the sealed `Gold Standard Test Set` ($150$ stratified points):
  * Target-class Recall and Precision (with Wilson intervals), $F_2$, PR-AUC (with base class prevalence reported), ROC-AUC; Accuracy for reference only;
  * 95% spatial-block bootstrap confidence intervals + paired McNemar's test (explicitly noting that at $n=150$, statistical power targets `CatBoost` vs `ESA-proxy` and `Rule-based`, whereas `RF` and `CatBoost` may be statistically indistinguishable).
* **Ablation Study:** `Topography only (FABDEM)` $\to$ `S2 summer (mean)` $\to$ `S2 summer (mean) + FABDEM` $\to$ `+ 10 m std` $\to$ `+ S2 autumn (NDVI/NDMI)`.
* **Validation integrity proof:** **Random CV vs Spatial CV** comparison on train (metric inflation under spatial leakage) + **learning curve** ($25/50/75/100\%$ of polygons).
* **Calibration analysis (`CatBoost`):** Before/after Platt + Saerens table (`Log-Loss`, `Brier Score`, 5-bin reliability diagram with CIs).

### 7.2. Experiment #2 (Decision Level — Routing Validation)
* **Configurations:** `A` (Tobler without land cover), `B` (Tobler + ESA), `B+` (ESA + Rule-based), `ML-Router` (ESA + calibrated CatBoost).
* **Primary objective metric (GPX-independent):** Across $100+$ A–B pairs traversing held-out test blocks, measure route **intrusion length** into verified test dwarf-pine polygons and **time overhead** relative to `B` (paired Wilcoxon signed-rank test). *Optional:* if real off-trail GPX tracks remain scarce by the end of Week 2, digitize 1–2 compact reference areas to compute **regret** relative to `Oracle`: $C^*(\text{pred}) - C^*(\text{oracle})$.
* **Real GPX track validation (secondary / parallel):** Extract **off-trail segments** of length $\ge 300\text{ m}$ outside a 30 m OSM trail buffer — discrete Fréchet distance and Corridor Overlap ($50\text{ m}$). DTW and GPX duration MAE are excluded.

### 7.3. Experiment #3 (Sensitivity, Risk & Error Analysis)
* **Sensitivity analysis & Pareto curve:** Vary $w_{\text{zherep}} \times \{0.5, 1, 2, 5\}$ and entropic risk parameter $\theta$ $\to$ Pareto curve ("intrusion length vs time detour") + check configuration ranking preservation (`ML > ESA > A`).
* **Uncertainty validation:** **Risk–coverage curve** (selective prediction) over CatBoost virtual-ensemble `unc_ens`.
* **Stratified error analysis:** Error breakdown by slope aspect, shaded northern cirques, mixed cells, and green alder + visual walk-through of 3–4 concrete cases (including connected FN holes exploited by the $A^*$ optimizer).

---

## 8. 12-Week Roadmap (Parallel E2E Approach)

| Weeks | Stage | Key Tasks | Milestone Gate |
| :--- | :--- | :--- | :--- |
| **1–2** | **GEE, Null-Signal Pilot & E2E Prototype** | 1. Export aligned GeoTIFFs from GEE (`S2_SR_HARMONIZED`, `Cloud Score+`, `crsTransform`, summer+autumn, red-edge, 10 m `std`, `FABDEM` bilinear, ESA fractions, `clear_obs`) + OSM layers (`cliff`, rivers, trails, protected areas).<br>2. **Labeling pilot + null-signal test:** 15–20 polygons and $\approx 40$ points, blind relabeling ($\kappa \ge 0.7$), quick RF run ("topography only vs topography + S2"), and off-trail GPX inventory.<br>3. **End-to-end prototype:** baseline $A^*$ (ESA + Tobler) + minimal Leaflet page in `docker-compose`. | Confirmed S2 signal, $\kappa \ge 0.7$, working E2E prototype |
| **3–4** | **Final Labeling, ML & Experiment #1** | 1. Complete labeling (60–80 polygons capped at 25–50 px/polygon + 150 stratified $3 \times 3$ test cells).<br>2. Train `ESA-proxy`, `Rule`, `LogReg`, `RF`, `CatBoost`; Random vs Spatial CV, ablation, learning curve, OOF Platt + Saerens, virtual ensembles.<br>3. Single-shot evaluation on sealed test set (**Experiment #1**), build `layers_v1.npz` + `manifest.json`.<br>4. Start thesis write-up ($\approx 20\%$ weekly time allocation). | **G1 (end of Week 4):** freeze model v1 and `layers_v1.npz` |
| **5–6** | **Numba $A^*$ Core & Smoothing** | 1. Parse `cost_config.yaml`, OSM trail priority, water penalties, `cliff`/`slope_max` barriers, no corner-cutting, connected components.<br>2. Numba $A^*$ with binary heap + verification against SciPy Dijkstra on 1,000 pairs.<br>3. Douglas–Peucker + supercover smoothing ($\le 1\text{--}2\%$), property tests, and `p50`/`p95` benchmark. | **G2 (end of Week 6):** 100% match with reference, measured latency |
| **7–8** | **Experiments #2 & #3** | 1. Freeze `cost_config.yaml` weights strictly prior to testing.<br>2. Run **Experiment #2** (intrusion into held-out polygons + off-trail GPX segments) and **Experiment #3** (sensitivity $\times\{0.5, 1, 2, 5\}$, entropic risk $\theta$, Pareto, risk–coverage, error breakdown).<br>3. Figures, tables, and draft of the experimental chapter. | Complete results for all 3 experiments |
| **9–10** | **Web Demo & Docker Compose** | 1. Finalize FastAPI (`/route`, `/gpx`, segment flags).<br>2. Leaflet UI: `ESA vs ML` toggle, $P$ and `unc_ens` PNG overlays, elevation profile, GPX, disclaimer.<br>3. Final `Dockerfile` + `docker-compose.yml` build, validate 3 demo scenarios. | **G3 (end of Week 10):** feature freeze |
| **11–12** | **Thesis Text, Slides & Defense** | 1. Finalize and proofread thesis (including candid limitations section: sample size $n=150$, no field survey, FABDEM `CC BY-NC-SA 4.0` license, summer low-water scope).<br>2. Slides, backup demo recording, defense rehearsal. | Thesis and demo ready for defense |

*Schedule-protection rule:* If G1/G2 slips, cut `RandomForest` and the UI `unc_ens` overlay first — never cut ablation, $A^*$ verification, or the thesis write-up.

---

## 9. Defense Theses (Pre-Experimental Formulations)

1. **Rigorous multi-season GIS pipeline:** An aligned 30 m grid (`EPSG:32635`, `crsTransform`), harmonized `S2_SR_HARMONIZED` (`reduceResolution`, `std` strictly at $10\text{ m}$), red-edge bands, summer–autumn phenological contrast, and fractional ESA WorldCover prevent resampling artifacts and isolate spectral signal beyond FABDEM topography ($H_2$).
2. **Strict spatial ML validation:** Spatial block partitioning eliminates spatial-autocorrelation optimism (confirmed by Random CV vs Spatial CV), while comparing `CatBoost` against explicit `ESA-proxy`, `Rule-based`, and `LogReg` baselines on a stratified blind test set is quantified with confidence intervals and McNemar's test ($H_1$).
3. **Bayesian-consistent cost & topologically safe pathfinding:** OOF Platt Scaling with Saerens (2002) prior-shift correction enables both risk-neutral expected cost and additive entropic risk $c_v^\theta$ without breaking $A^*$ heuristic admissibility; CatBoost virtual ensembles quantify epistemic uncertainty, while no diagonal corner-cutting, OSM trail priority, and supercover smoothing guarantee trajectory validity on the discrete graph (verified against reference Dijkstra).
4. **Decision-level evaluation:** Pixel metrics alone miss connected FN holes exploited by the $A^*$ optimizer; route-level evaluation (intrusion length into held-out thickets, off-trail GPX segments, and the weight/risk $\theta$ Pareto frontier) directly measures practical utility of ML refinement ($H_3$).

---

## 10. Key References for Thesis Citations

* Spatial validation & map accuracy: Roberts et al. (2017, *Ecography*); Valavi et al. (2019, *Methods Ecol. Evol.*); Ploton et al. (2020, *Nature Communications*); Olofsson et al. (2014, *RSE*); Stehman & Foody (2019, *RSE*).
* Calibration, prior shift & boosting: Platt (1999); Saerens et al. (2002, *Neural Computation*); Niculescu-Mizil & Caruana (2005, *ICML*); Prokhorenkova et al. (2018, *NeurIPS*, CatBoost); Malinin et al. (2021, *ICLR*, CatBoost virtual ensembles).
* Geodata & routing: Hawker et al. (2022, *Environ. Res. Lett.*, FABDEM); Zanaga et al. (2021/2022, ESA WorldCover); Pasquarella et al. (2023, *CVPRW*, Cloud Score+); Tobler (1993); Hart, Nilsson & Raphael (1968, $A^*$); Amanatides & Woo (1987, supercover voxel traversal).
