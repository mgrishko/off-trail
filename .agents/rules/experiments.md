---
trigger: model_decision
description: "Apply when writing code for Experiments #1–3, computing metrics, statistical tests, plots, tables, and interpreting results for the thesis."
---

# Experimental & Scientific Validation Protocol (v3)

**English** | [Русский](../../docs/ru/rules/experiments.ru.md)

All experiments test pre-registered hypotheses `H1`, `H2`, and `H3` (from `docs/SPEC_v3.md`). A null result is accepted a priori — tuning thresholds, weights, or samples to chase attractive numbers is strictly forbidden.

## Experiment #1 — Pixel Level (Classification, Ablation, Calibration)
* **Sample:** Sealed `Gold Standard Test Set` (150 stratified `30 m` cells, `3 x 3` dot grid). Evaluated **exactly once** after full freeze of models and calibrator.
* **5 Compared Models:**
  1. `ESA WorldCover Proxy`: `Shrubland (20)` class inside the subalpine mask `h >= 1200 m` (optionally also `Shrubland U Tree` above `h0`).
  2. `Rule-based Heuristic Baseline`: `I(h in [h_min, h_max] & NDVI >= tau_NDVI & NDMI >= tau_NDMI)` — thresholds selected via Grid Search strictly on training blocks.
  3. `Logistic Regression (L2)` with feature standardization (tests necessity of nonlinearity).
  4. `RandomForest`.
  5. `CatBoostClassifier` (primary model; compact grid `depth in {4, 6}`, `l2_leaf_reg in {3, 10}`, early stopping on a spatial fold).
* **Metrics & Statistics:**
  * Target-class Recall and Precision (with Wilson confidence intervals), `F2`, `PR-AUC` (always report base class prevalence), `ROC-AUC`; `Accuracy` for reference only.
  * 95% block-bootstrap confidence intervals over spatial blocks + paired McNemar's test.
  * Explicitly acknowledge power limits at `n = 150`: statistical power targets `CatBoost` vs `ESA-proxy` and `Rule-based`, whereas `RF` and `CatBoost` may be statistically indistinguishable.
* **Ablation Study (strict step order):**
  `Topography only (FABDEM)` -> `S2 summer (mean)` -> `S2 summer (mean) + FABDEM` -> `+ 10 m std` -> `+ S2 autumn (NDVI/NDMI)`.
* **Validation Integrity Proof (on `Train`):**
  * **Random CV vs Spatial CV** table/plot (demonstrating metric inflation under spatial autocorrelation).
  * **Learning curve** at `25% / 50% / 75% / 100%` of training polygons.
* **Calibration Analysis (`CatBoost`):**
  * Present as a separate "before / after OOF Platt + Saerens" table, **NOT** as a "sixth model" (Platt scaling is monotonic and does not alter PR-AUC / ROC-AUC).
  * Metrics: `Log-Loss`, `Brier Score`, and 5-bin reliability diagram with bootstrap CIs. Do NOT use `ECE`.

## Experiment #2 — Decision Level (Routing Validation)
* **Weight Freeze:** Values in `config/cost_config.yaml` are frozen **strictly before** running the experiment.
* **4 Configurations:**
  1. `A`: Tobler without surface cover.
  2. `B`: Tobler + raw `ESA WorldCover`.
  3. `B+`: `ESA + Rule-based Baseline`.
  4. `ML-Router`: `ESA + calibrated CatBoost`.
* **Primary Objective Metric (GPX-independent):**
  * On `100+` A–B pairs crossing held-out test blocks, measure route **intrusion length** into verified test dwarf-pine polygons and **time detour** relative to `B`.
  * Statistical significance via paired Wilcoxon signed-rank test (`scipy.stats.wilcoxon`).
  * *Optional:* If 1–2 compact reference areas are digitized, also compute `regret` relative to `Oracle`: `C*(pred) - C*(oracle)`.
* **Secondary Check on Real GPX Tracks:**
  * Extract only **off-trail segments of length `>= 300 m`** outside a 30 m OSM trail buffer.
  * Metrics: **discrete Fréchet distance** and **Corridor Overlap (`50 m`)**.
  * Computing `DTW` or time `MAE` on GPX tracks is **forbidden**.

## Experiment #3 — Sensitivity, Entropic Risk & Error Analysis
* **Sensitivity Analysis & Pareto Curve:**
  * Vary `w_zherep` by multipliers `{0.5, 1, 2, 5}` and entropic risk parameter `theta > 0`.
  * Plot the **Pareto curve** ("dwarf-pine intrusion length vs time detour") and verify ranking preservation (`ML > ESA > A`).
* **Uncertainty Validation:**
  * Plot the **risk–coverage curve** (selective prediction) using `CatBoost` virtual-ensemble `unc_ens`.
* **Stratified Error Analysis:**
  * Break down errors by slope aspect, shaded northern cirques, mixed cells (`test`), and green alder.
  * Visual case study of 3–4 concrete map cases, including demonstration of connected FN "holes" exploited by the `A*` optimizer.

## Mandatory Citations for Interpretation & Thesis Text
* Spatial validation & map accuracy: Roberts et al. (2017), Valavi et al. (2019), Ploton et al. (2020), Olofsson et al. (2014), Stehman & Foody (2019).
* Calibration, prior shift & boosting: Platt (1999), Saerens et al. (2002), Niculescu-Mizil & Caruana (2005), Prokhorenkova et al. (2018), Malinin et al. (2021).
* Geodata & routing: Hawker et al. (2022, FABDEM), Zanaga et al. (2022, ESA WorldCover), Pasquarella et al. (2023, Cloud Score+), Tobler (1993), Hart et al. (1968, A*), Amanatides & Woo (1987, supercover).
