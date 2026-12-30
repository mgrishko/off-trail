---
trigger: glob
globs: "router/**/*.py, app/**/*.py, tests/**/*.py, config/cost_config.yaml"
description: "Rules for the Numba A* routing core, cost model, supercover smoothing, Dijkstra verification, and FastAPI service."
---

# Routing Engine Rules (SPEC v3)

**English** | [Русский](../../docs/ru/rules/routing-engine.ru.md)

## 1. Data & Weights Decoupling
* `data/artifacts/layers_vN.npz` stores **primitives only** (`dem`, `slope_max`, `p_zherep`, `unc_ens`, `clear_obs`, `esa_frac[k]`, masks `trail`, `road`, `water`, `major_river`, `lake`, `cliff`, `protected`, `subalpine`, `component_id`, `affine`, `crs`).
* Traversal weights and penalties are configured in `config/cost_config.yaml` (mounted `:ro` in Docker Compose) and vectorized at service startup (~10 ms) to construct the traversal resistance matrix $\eta(v)$ and 8 directed edge-cost arrays (`float32`).

## 2. Cost Function & A* Admissibility
* **Base directed edge cost ($u \to v$):**
  $$\eta_{\text{ML}}(v) = (1 - P_{\text{zherep}}(v)) \cdot w_{\text{ESA}}(v) + P_{\text{zherep}}(v) \cdot w_{\text{zherep}}$$
  $$c(u \to v) = \frac{\eta_{uv} \cdot \ell_{uv}}{v_T(S_{uv})} + p_{\text{water}}(v), \quad \eta_{uv} = \frac{\eta_u + \eta_v}{2}$$
  where $\ell_{uv} \in \{30, 30\sqrt{2}\}\text{ m}$, $S_{uv} = (h_v - h_u)/\ell_{uv}$, $v_T(S) = 6 \cdot e^{-3.5|S + 0.05|}\text{ km/h}$ (convert to consistent SI units: meters, seconds, m/s).
* **Entropic risk (offline, Experiment #3):** computed via `logaddexp` from the calibrated Bernoulli probability $p = P_{\text{zherep}}$ (NOT from `unc_ens`):
  $$c_v^\theta = \frac{1}{\theta} \ln\Big[(1 - p)\,e^{\theta t_v w_{\text{ESA}}} + p\,e^{\theta t_v w_{\text{zherep}}}\Big], \quad t_v = \ell_{uv}/v_T(S_{uv})$$
* **OSM Trail & Road Priority:** `trail` and `road` cells override ML/ESA, water penalty, and the `slope_max > 35°` barrier, receiving $\eta_{\min} = 1.0$.
* **Normalization:** `trail = 1.0` ($\eta_{\min} = 1.0$), off-trail open meadow `~1.5–1.67` (Tobler off-trail factor $\times 0.6$), `w_zherep` in `[10, 30]`. Every cell must satisfy $\eta \ge \eta_{\min} = 1.0$ and $p_{\text{water}} \ge 0$.

## 3. Barriers, 8-Graph Topology & Smoothing
* **Hard barriers ($\infty$):** `cliff` (`all_touched=True`), standing lakes `lake` (`natural=water`, `water != 'river'`), and `slope_max > 35°` outside OSM trails/roads.
* **Rivers & streams (`water` and `esa_frac_80`):** passable during the summer low-water season with a moderate finite penalty $p_{\text{water}}(v) > 0$ and weight `esa_weights[80]` from `config/cost_config.yaml` (never `inf`). Major rivers (`major_river`) and protected areas (`protected`) are UI warning flags only.
* **No diagonal corner-cutting:** a diagonal move $u \to v$ is allowed only if both orthogonally adjacent cells are passable ($\ne \infty$).
* **Connectivity:** precomputed `component_id` (`scipy.ndimage.label`) enables $O(1)$ unreachability checks and snapping of A/B to the nearest passable cell in the same component.
* **Pathfinding:** `Numba @njit(nogil=True, cache=True)` with a custom binary heap over preallocated arrays (`g` in `float64`, edges in `float32`) and admissible, consistent heuristic $h(n) = d_{\text{euclid}}(n, \text{goal}) \cdot \eta_{\min} / V_{\max}$ ($V_{\max} = 6.0\text{ km/h} = 1.6666667\text{ m/s}$).
* **Verification & tests:** 100% cost match against `scipy.sparse.csgraph.dijkstra` (`rel_err <= 1e-6`) on 1,000 random pairs + property tests guaranteeing zero $\infty$-cells.
* **Smoothing:** Douglas–Peucker + validation of every simplified segment via **supercover traversal (Amanatides–Woo)**; a shortcut is accepted only if it touches zero $\infty$-cells and increases true cost by $\le 1\text{--}2\%$; final duration is recomputed along the smoothed geometry.

## 4. FastAPI Service (`app/`)
* 1 FastAPI worker process + threadpool (shared matrices in RAM, Numba JIT warm-up at startup).
* `POST /route`: A/B and mode (`esa` / `ml`) $\to$ GeoJSON, elevation profile, time range, `data_version`, and segment flags (off-trail share, `unc_ens`, `clear_obs`, slope $> 25^\circ$, stream crossings, `major_river`, `protected`).
* `POST /gpx`: stateless GPX export (`gpxpy`) from submitted geometry.
