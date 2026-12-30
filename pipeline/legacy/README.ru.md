# Архив пилотных и одноразовых QGIS-скриптов (`pipeline/legacy/`)

[English](README.md) | **Русский**

В этой директории сохранены исторические скрипты Недель 1–2 и этапа разметки QGIS (`docs/SPEC_v3.ru.md`, §8) без удаления, для воспроизводимости пилотных результатов и текста пояснительной записки:

* `crop_map.py` — ранний прототип выгрузки слоёв OSM через `osmnx` (заменён на `pipeline/parse_osm_pbf.py`).
* `pilot_signal_test.py` — пилотный тест на нулевой сигнал ($H_2$: FABDEM vs Sentinel-2, буферы `-15 м` / `-30 м`, диагностика `pinus_mugo vs spruce` и `alnus`).
* `train_ml_pilot.py` — черновой ML-прогон на 40 полигонах для артефакта `layers_v0_5_pilot.npz` (заменён на `pipeline/run_step2_ml.py`).
* `build_labeling_targets.py` — генератор 55 целевых точек и 24 приоритетных train-блоков для доразметки в QGIS.
* `setup_qgis_project.py` — генератор проекта QGIS v3 (`chornohora_labeling.qgz`).
* `setup_qgis_project_v4.py` — генератор проекта QGIS v4 (`chornohora_labeling_v4.qgz`).
* `setup_qgis_kappa_round2.py` — генератор слепого проекта переразметки round 2 (`chornohora_kappa30_round2.qgz`).
* `setup_variant_b_qgis.py` — добавление 9 точек Hard Negatives (Вариант B) в `chornohora_labeling.qgz`.
