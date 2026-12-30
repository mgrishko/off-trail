# Off-Trail Routing System (Chornohora) — Project Instructions

**English** | [Русский](GEMINI.ru.md)

Full technical specification and Single Source of Truth (SSoT): `docs/SPEC_v3.md` ([Russian version](docs/SPEC_v3.ru.md)).
In case of any discrepancy between code, legacy notes, and `docs/SPEC_v3.md`, `docs/SPEC_v3.md` and this file always take precedence.

## Project Scope & Constraints
* **Goal:** Improve traversability map reliability for off-trail hiking route planning in the subalpine belt of the Chornohora massif (Ukrainian Carpathians) by refining ESA WorldCover with a calibrated probabilistic model of dense dwarf pine (*Pinus mugo*, locally *zherep*) built on Sentinel-2 and FABDEM data, with quantitative evaluation of route-level impact.
* **Timeline & Balance:** Hard limit of **12 weeks** (1 developer); 60% geodata, ML, and experimental validation, 40% routing engine, API, UI, and containerization.
* **Tech Stack:** Python (GEE API, `rasterio`, `geopandas`, `scikit-learn`, `catboost`, `scipy`, `numba`, `fastapi`, `gpxpy`), frontend — single-page HTML/JS app on **Leaflet** with zero bundler, deployment — `Dockerfile` + `docker-compose.yml`.

## Repository Structure
```text
/Users/mgrishko/study/diploma/off-trail-project/
├── GEMINI.md                    # This file (always in context)
├── GEMINI.ru.md                 # Russian copy of project instructions
├── docs/SPEC_v3.md              # Full v3 specification (EN, Single Source of Truth)
├── docs/SPEC_v3.ru.md           # Full v3 specification (RU copy)
├── docs/ru/rules/               # Russian reference copies of agent rules
├── .agents/rules/               # Modular agent rules (gis-ml, routing, experiments)
├── config/cost_config.yaml      # Traversal weights & penalties (mounted :ro)
├── pipeline/                    # Offline GEE, OSM, labeling, ML, layers_vN.npz assembly
├── router/                      # Numba A* core, cost model, supercover smoothing
├── app/                         # FastAPI service (1 worker + threadpool)
├── static/                      # Leaflet SPA UI (no React/bundlers)
├── experiments/                 # Scripts & artifacts for Experiments #1–3
├── tests/                       # Dijkstra verification, property tests, benchmarks
├── data/
│   ├── raw/                     # GEE GeoTIFFs, OSM extracts (.gitignored)
│   ├── qgis/                    # Spatial blocks, grids, QGIS labeling
│   └── artifacts/               # layers_vN.npz, manifest.json, EPSG:3857 PNG overlays
├── Dockerfile
└── docker-compose.yml
```
