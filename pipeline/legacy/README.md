# Archive of Pilot and One-Off QGIS Scripts (`pipeline/legacy/`)

**English** | [Русский](README.ru.md)

This directory preserves historical scripts from Weeks 1–2 and the QGIS labeling phase (`docs/SPEC_v3.md`, §8) without deletion to ensure reproducibility of pilot results and the thesis text:

* `crop_map.py` — early prototype for downloading OSM layers via `osmnx` (replaced by `pipeline/parse_osm_pbf.py`).
* `pilot_signal_test.py` — null-signal pilot test ($H_2$: FABDEM vs Sentinel-2, `-15 m` / `-30 m` buffers, `pinus_mugo vs spruce` and `alnus` diagnostics).
* `train_ml_pilot.py` — draft ML run on 40 polygons for the `layers_v0_5_pilot.npz` artifact (replaced by `pipeline/run_step2_ml.py`).
* `build_labeling_targets.py` — generator of 55 target pins and 24 priority train blocks for additional QGIS labeling.
* `setup_qgis_project.py` — generator for QGIS project v3 (`chornohora_labeling.qgz`).
* `setup_qgis_project_v4.py` — generator for QGIS project v4 (`chornohora_labeling_v4.qgz`).
* `setup_qgis_kappa_round2.py` — generator for the blind round-2 relabeling QGIS project (`chornohora_kappa30_round2.qgz`).
* `setup_variant_b_qgis.py` — adds 9 Hard Negative points (Variant B) to `chornohora_labeling.qgz`.
