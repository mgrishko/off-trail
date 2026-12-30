# Chornohora Off-Trail Routing System

**English** | [Русский](README.ru.md)

Probabilistic off-trail hiking route planning for the subalpine belt of the **Chornohora mountain range (Ukrainian Carpathians)**. The system refines ESA WorldCover with a calibrated Sentinel-2 + CatBoost probability map of dense dwarf pine (*Pinus mugo*, locally *zherep*), computes topologically safe optimal routes via a Numba-accelerated $A^*$ engine, and exposes side-by-side **ESA vs ML** route comparison in a lightweight FastAPI + Leaflet web app.

> **Project status:** `v0.6-s2only-preview` (Gate G2 routing verification passed; the blind Gold Standard Test of 150 cells remains strictly sealed — `test_evaluated: false`). Full technical specification: [`docs/SPEC_v3.md`](docs/SPEC_v3.md) ([Русский](docs/SPEC_v3.ru.md)).

---

## Key Features

* **Data & weights decoupling:** The offline pipeline exports only raster primitives (`layers_vN.npz`), while traversal weights and penalties live in [`config/cost_config.yaml`](config/cost_config.yaml) and are vectorized into an 8-connected directed cost graph at startup (~127 ms).
* **Calibrated dwarf-pine ML layer:** Multi-season Sentinel-2 (`COPERNICUS/S2_SR_HARMONIZED` + Cloud Score+, summer & autumn composites, 10 m sub-pixel `stdDev` texture) on a strictly aligned 30 m UTM 35N grid (`833 × 1133`, `943,789` cells, `EPSG:32635`), trained with CatBoost (`posterior_sampling=True`), OOF Platt Scaling + Saerens et al. (2002) prior-shift correction, and virtual-ensemble epistemic uncertainty (`unc_ens`).
* **Risk-aware cost model:** Tobler's hiking function with OSM trail/road priority ($\eta_{\min} = 1.0$), finite summer low-water stream-crossing penalty (`60 s`), strict impassable barriers (`natural=cliff` with `all_touched=True`, standing lakes, and `slope_max_deg > 35°` off-trail), risk-neutral expectation (`mode="ml"`), and additive entropic risk ($c_v^\theta$ via `logaddexp`, `theta_per_hour > 0`) that preserves $A^*$ admissibility.
* **Topologically safe Numba $A^*$ & smoothing:** `@njit(nogil=True, cache=True)` binary-heap $A^*$ (`float64` `g`-scores, `float32` edge weights), no diagonal corner-cutting past barriers, 4-connected `component_id` for $O(1)$ reachability checks and A/B snapping, plus Douglas–Peucker simplification validated by **Amanatides–Woo supercover** traversal (zero barrier touches, cost increase $\le 2\%$).
* **Zero-bundler web demo:** Single-process FastAPI backend (`/route`, `/gpx`, `/health`, `/meta`, `/overlays/{filename}`) + standalone Leaflet SPA (`static/index.html`) packaged with `Dockerfile` and `docker-compose.yml`.

---

## Architecture

```text
Offline GIS & ML Pipeline (pipeline/)
  [GEE: S2_SR_HARMONIZED Summer+Autumn (Cloud Score+), FABDEM bilinear, ESA fractions]
  + [OSM: trails, roads, rivers/streams, lakes, cliffs, protected areas] + [QGIS labeling]
                                        |
                                        v
  [CatBoost + Spatial OOF Platt Scaling + Saerens Prior Shift + Virtual Ensembles]
                                        |
                                        v
  data/artifacts/layers_vN.npz (primitives only) + manifest.json + EPSG:3857 PNG overlays
                                        |
                                        | docker-compose read-only volumes (:ro)
                                        | startup (~127 ms): cost_config.yaml -> 8-graph
                                        v
Online Service (app/ + router/ + static/)
  POST /route  --> Numba A* (@njit, nogil=True) --> Douglas-Peucker + Supercover
                   |_ GeoJSON, elevation profile, time range, risk flags, data_version
  POST /gpx    --> Stateless GPX export (gpxpy)
  GET  /       --> Leaflet SPA (ESA vs ML comparison, P_zherep & unc_ens overlays)
```

---

## Verified Gate G2 Results

Verified against `scipy.sparse.csgraph.dijkstra` on `layers_v0_6_s2only.npz` (full report: [`experiments/step3_router_g2/gate_g2_report.json`](experiments/step3_router_g2/gate_g2_report.json)):

* **Exact optimality:** `1,000 / 1,000` random A–B pairs match SciPy Dijkstra with **`max_rel_err = 0.0`** (median $A^*$ latency: `36.3 ms`); all routing modes (`tobler`, `esa`, `ml` at $\theta=0$ and $\theta=2$) verified at `0.0` relative error with entropic monotonicity confirmed.
* **Latency benchmark** (25 pairs per distance bucket):

| Distance bucket | p50 (ms) | p95 (ms) | p99 (ms) | Median expanded nodes |
| :--- | ---: | ---: | ---: | ---: |
| 1–3 km | 2.6 | 4.1 | 6.0 | 9,308 |
| 3–7 km | 7.8 | 16.8 | 29.8 | 49,769 |
| 7–15 km | 18.0 | 38.4 | 41.7 | 122,698 |
| 15–25 km | 53.4 | 87.6 | 88.1 | 367,627 |
| 25–35 km | 88.2 | 114.7 | 122.5 | 607,488 |

* **Example ESA vs ML off-trail detours (preview `v0.6`):**
  * *Shpytsi → Hutyn Tomnatyk*: cuts `P(zherep) >= 0.5` intrusion from **`272 m` to `0 m`** (`+11 min`, `4.19 km → 4.55 km`).
  * *Breskul → Turkul*: cuts `P(zherep) >= 0.5` intrusion from **`297 m` to `85 m`**.

---

## Repository Structure

```text
.
├── config/cost_config.yaml           # Traversal weights, barriers, smoothing & UI thresholds
├── docs/SPEC_v3.md                   # Single Source of Truth specification (English; RU: docs/SPEC_v3.ru.md)
├── pipeline/                         # Offline GEE, OSM, QGIS prep, ML training & artifact rendering
│   ├── export_gee.py                 # Aligned GEE export (crsTransform, UTM 35N)
│   ├── parse_osm_pbf.py              # OSM PBF extraction into GeoPackages
│   ├── prepare_step2_qgis.py         # Raster crop (1133x833), FABDEM derivatives, spatial blocks
│   ├── rasterize_osm.py              # OSM rasterization into data/processed/osm_masks.npz
│   ├── build_layers_v0.py            # Baseline ESA-only layers_v0_esa.npz builder
│   ├── run_step2_ml.py               # Spatial CV, ablation, Platt+Saerens, virtual ensembles
│   └── render_step2_artifacts.py     # Figures + EPSG:3857 PNG overlays for Leaflet
├── router/                           # Routing core (5 focused modules + lazy Numba __init__)
│   ├── schemas.py                    # Frozen Pydantic v2 CostConfig, RasterLayers, RoutingGraph
│   ├── cost_model.py                 # Tobler/ESA/ML/entropic 8-graph builder, barriers & snapping
│   ├── astar.py                      # Numba @njit(nogil=True) A* binary-heap search kernel
│   ├── smoothing.py                  # Douglas-Peucker + Amanatides-Woo supercover & route stats
│   └── engine.py                     # CoordinateMapper (4-corner bbox) & RoutingEngine facade
├── app/                              # FastAPI service (1 worker + threadpool, DI via create_app)
│   ├── settings.py                   # AppSettings (env/DI), presets & disclaimer
│   ├── schemas.py                    # Request & Response Pydantic v2 OpenAPI models
│   ├── service.py                    # RoutingService, artifact resolution, GeoJSON & GPX export
│   ├── routes.py                     # FastAPI APIRouter with Depends(get_routing_service)
│   └── main.py                       # create_app() factory & uvicorn entrypoint (app.main:app)
├── static/index.html                 # Leaflet SPA UI (ESA vs ML, overlays, elevation, GPX)
├── tests/                            # Pytest suite (unit, Hypothesis property, ML guards, integration)
│   ├── unit/                         # Isolated unit tests & scientific anti-leakage AST guards
│   ├── property/                     # Hypothesis mathematical & topological invariant tests
│   └── integration/                  # Golden signature routes, E2E FastAPI & Gate G2 pytest
├── experiments/                      # Preview ML plots, Gate G2 JSON reports & benchmark runners
├── data/artifacts/                   # Manifests, overlay bounds & EPSG:3857 PNGs (.npz gitignored)
├── Dockerfile
├── docker-compose.yml
└── requirements-app.txt
```

---

## Quick Start (Web Demo)

> **Note:** Heavy binary rasters and `data/artifacts/layers_*.npz` are gitignored. Ensure either `data/artifacts/layers_v1.npz` or `data/artifacts/layers_v0_6_s2only.npz` has been generated locally (see [Offline Pipeline](#reproducing-the-offline-pipeline) below) before launching the service.

### Option 1: Docker Compose (recommended)

```bash
docker compose up --build
```

Open `http://localhost:8000` in your browser. Both `data/artifacts/` and `config/cost_config.yaml` are mounted read-only (`:ro`), so cost weights can be edited and reloaded on container restart without rebuilding the image.

### Option 2: Local Python

```bash
pip install -r requirements-app.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

---

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the Leaflet SPA (`static/index.html`) |
| `GET` | `/health` | Service status, active `data_version`, grid shape, loaded modes |
| `GET` | `/meta` | WGS84 bounding box, EPSG:3857 overlay metadata, preset routes, disclaimer |
| `GET` | `/overlays/{filename}` | Whitelisted PNG overlays from `data/artifacts/` |
| `POST` | `/route` | Computes `both` / `ml` / `esa` / `tobler` route (`start`, `goal`, optional `theta_per_hour`) returning GeoJSON, elevation profile, time range, risk flags, and ESA vs ML comparison |
| `POST` | `/gpx` | Stateless GPX XML export (`gpxpy`) from route coordinates |

---

## Reproducing the Offline Pipeline

1. **Install full pipeline dependencies:**
   ```bash
   pip install earthengine-api rasterio geopandas pandas numpy scipy scikit-learn catboost numba fastapi uvicorn gpxpy pyyaml shapely pyproj tifffile matplotlib
   earthengine authenticate
   ```
2. **Export Earth Engine rasters & extract OSM layers:**
   ```bash
   python pipeline/export_gee.py
   # Download chornohora_s2_30m.tif, chornohora_fabdem_30m.tif, chornohora_esa_frac_30m.tif to data/raw/
   osmium extract -b 24.22,47.99,24.79,48.26 -s smart data/raw/ukraine-latest-internal.osm.pbf -o data/raw/chornohora.osm.pbf -O
   python pipeline/parse_osm_pbf.py
   ```
3. **Crop rasters (`1133 × 833`, 0% NaN), compute terrain derivatives & rasterize OSM:**
   ```bash
   python pipeline/prepare_step2_qgis.py
   python pipeline/rasterize_osm.py
   python pipeline/build_layers_v0.py
   ```
4. **Train calibrated ML model & render Leaflet overlays:**
   ```bash
   python pipeline/run_step2_ml.py
   python pipeline/render_step2_artifacts.py
   ```

---

## Verification & Tests

```bash
# Fast unit tests, Hypothesis property invariants & ML anti-leakage guards (no .npz required)
pytest -m "unit or property or ml_guard"

# Golden signature routes & FastAPI E2E integration tests (requires local layers_v0_6_s2only.npz)
pytest -m "integration and not slow"

# Full Gate G2: 1,000-pair A* vs SciPy Dijkstra verification & SLA check
pytest -m slow

# Regenerate experiments/step3_router_g2/gate_g2_report.json with distance-bucket latency stats
python experiments/step3_router_g2/run_gate_g2_benchmark.py
```

---

## Safety Disclaimer & Data Licenses

* **Navigation safety:** Map resolution is `30 × 30 m` and the model is calibrated strictly for the **summer low-water season**. It does not account for weather, snowpack, windfall, or small rock ledges. Parts of Chornohora fall within the **Carpathian Biosphere Reserve** and **Carpathian National Nature Park**, where special protection rules apply. Never rely on this tool as a substitute for offline topographic maps, GPS, and mountain navigation skills.
* **Third-party data & attribution:**
  * **Sentinel-2** (`COPERNICUS/S2_SR_HARMONIZED` + Cloud Score+) — Copernicus / ESA.
  * **FABDEM 30 m** — Hawker et al. (2022), licensed under **`CC BY-NC-SA 4.0`** (non-commercial research/educational use).
  * **ESA WorldCover v200** — Zanaga et al. (2022), `CC BY 4.0`.
  * **OpenStreetMap** contributors — `ODbL`.
