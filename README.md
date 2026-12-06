Чистый пошаговый порядок запуска проекта `/Users/mgrishko/study/diploma/off-trail-project` с нуля до готового сервиса (уже с учётом всех исправлений сетки `1133 × 833`, OSM и слепого теста):

1. **Инициализация проекта и окружения (один раз в начале)**
* Создай структуру папок и установи зависимости:
```bash
cd /Users/mgrishko/study/diploma/off-trail-project
mkdir -p {.agents/rules,docs,config,pipeline,router,app,static,experiments,tests,data/{raw,processed,qgis,artifacts}}
pip install earthengine-api rasterio geopandas pandas numpy scipy scikit-learn catboost numba fastapi uvicorn gpxpy pyyaml shapely pyproj
earthengine authenticate

```


* Положи в корень `GEMINI.md`, в `docs/SPEC_v3.md` — финальную спецификацию, в `.agents/rules/` — три файла правил (`gis-ml-pipeline.md`, `routing-engine.md`, `experiments.md`), а `data/raw/` и `*.tif` добавь в `.gitignore`.


2. **Выгрузка и подготовка геоданных (Неделя 1)**
* **GEE (растры):** запусти `python pipeline/export_gee.py` (с фильтром `MGRS_TILE` на `"35"` и `crsTransform`), дождись статуса `COMPLETED` и скачай из папки Google Drive `offtrail_chornohora_v3` в `data/raw/` три файла: `chornohora_s2_30m.tif`, `chornohora_fabdem_30m.tif`, `chornohora_esa_frac_30m.tif`.
* **OSM (векторы):** вырежи квадрат Черногоры из дампа Украины и извлеки слои в `data/raw/osm/`:
```bash
osmium extract -b 24.22,47.99,24.79,48.26 -s smart data/raw/ukraine-latest-internal.osm.pbf -o data/raw/chornohora.osm.pbf -O
python pipeline/parse_osm_pbf.py

```


*(При последующей растеризации OSM обязательно отбросить `Point`, у `Polygon` в `trails`/`cliffs`/`water` брать `.boundary`, а также довыгрузить озёра `natural=water` в $\infty$ и подъездные дороги).*
* **Обрезка, рельеф и заготовки для QGIS:** запусти оба скрипта подряд — они отрежут пустую западную полосу (`col < 200`), положат чистые растры `1133 × 833` (`0%` NaN) и `fabdem_derivatives.npz` в `data/processed/`, а в `data/qgis/` создадут блоки $2 \times 2\text{ км}$ (`train`/`test`) и 150 слепых тестовых ячеек с буфером `150 м`:
```bash
python pipeline/prepare_step2_qgis.py
python pipeline/fix_step2_test_set.py

```


3. **Пилот разметки, тест на сигнал и E2E-скелет (Недели 1–2)**
* **В QGIS (`EPSG:32635`):** поверх спутниковой подложки размети 15–20 пилотных полигонов стланика ($\ge 3 \times 3$ ячейки сетки `grid_30m_train.gpkg`) + 15–20 `hard negatives` строго в зелёных `train`-блоках (`train_polygons_pilot.gpkg`), а также вслепую пройди первые 30–40 ячеек из `test_cells_blind_150.gpkg` по сетке $3 \times 3$ (через 1–2 недели переразметишь их для проверки $\kappa \ge 0.7$).
* **Тест на нулевой сигнал:** запусти `python pipeline/pilot_signal_test.py` (Spatial CV на `train`-блоках: `RandomForest` по одному рельефу против рельефа + Sentinel-2), чтобы подтвердить вклад спектров и решить вопрос по зелёной ольхе.
* **Параллельно в Antigravity:** собери базовый сквозной прототип (`ESA + Тоблер + A* + Leaflet` в `docker-compose.yml`) и проверь архив реальных off-trail GPX-треков.


4. **Финальная разметка, обучение ML и Эксперимент №1 (Недели 3–4, Gate G1)**
* Доразметь в QGIS обучающую выборку до 60–80 полигонов и все 150 слепых тестовых ячеек.
* Запусти обучение 5 моделей (`ESA-proxy` в двух вариантах, `Rule-based`, `LogReg`, `RF`, `CatBoost`), абляцию признаков, `Random vs Spatial CV`, OOF Platt Scaling + поправку Саеренса и `virtual_ensembles_predict`.
* Выполни однократную оценку на закрытом тесте (**Эксперимент №1**) и собери `data/artifacts/layers_v1.npz`, `manifest.json` и PNG-оверлеи `P_zherep` / `unc_ens` в `EPSG:3857`.


5. **Ядро Numba $A^*$ и Эксперименты №2–3 (Недели 5–8, Gate G2)**
* Реализуй `Numba A*` (`@njit(nogil=True)`), запрет диагональных утечек, приоритет троп OSM ($\eta_{\min} = 1.0$) и сглаживание `Douglas-Peucker + supercover` ($\le 1\text{--}2\%$ роста стоимости); проверь совпадение с `scipy.sparse.csgraph.dijkstra` на 1000 парах (`pytest tests/`).
* Зафиксируй веса в `config/cost_config.yaml` и прогони **Эксперимент №2** (длина вторжения в отложенные полигоны + off-trail сегменты GPX $\ge 300\text{ м}$) и **Эксперимент №3** (чувствительность $\times\{0.5, 1, 2, 5\}$, энтропийный риск $\theta$, кривая Парето, кривая риск–покрытие, разбор ошибок).


6. **Веб-демо, Docker Compose и защита (Недели 9–12, Gate G3)**
* Собери `FastAPI` (`/route`, `/gpx`) и `static/index.html` на `Leaflet` (сравнение `ESA vs ML`, профиль высот, экспорт GPX, дисклеймер).
* Запусти финальный контейнер одной командой `docker compose up --build` (с монтированием `layers_v1.npz` и `cost_config.yaml` как `:ro`) и оформи пояснительную записку и презентацию.