# Off-Trail Routing System (Черногора)

[English](README.md) | **Русский**

Вероятностная система расчёта пешеходных off-trail маршрутов для субальпийского пояса **массива Черногора (Украинские Карпаты)**. Система уточняет карту земного покрова ESA WorldCover откалиброванной вероятностной моделью плотного стланика (жереп *Pinus mugo*) по данным Sentinel-2 и CatBoost, строит топологически безопасные оптимальные маршруты с помощью ядра `Numba A*` и предоставляет интерактивное сравнение **ESA vs ML** в лёгком веб-приложении на FastAPI и Leaflet.

> **Текущий статус:** `v0.6-s2only-preview` (верификация ядра маршрутизации Gate G2 пройдена; закрытый слепой `Gold Standard Test` на 150 ячеек не вскрывался — `test_evaluated: false`). Полная спецификация (Single Source of Truth): [`docs/SPEC_v3.md`](docs/SPEC_v3.md) ([русская версия](docs/SPEC_v3.ru.md)).

---

## Ключевые особенности

* **Разделение данных и весов:** офлайн-пайплайн сохраняет в `layers_vN.npz` только растровые примитивы, а веса проходимости и штрафы задаются в [`config/cost_config.yaml`](config/cost_config.yaml) и векторизованно собираются в 8-связный ориентированный граф при старте сервиса (~127 мс).
* **Откалиброванный ML-слой стланика:** мультисезонные композиты Sentinel-2 (`COPERNICUS/S2_SR_HARMONIZED` + Cloud Score+, лето + осень, субпиксельная текстура `stdDev` строго по 10 м каналам) на выровненной 30-метровой сетке UTM 35N (`833 × 1133`, `943 789` ячеек, `EPSG:32635`), модель CatBoost (`posterior_sampling=True`), калибровка OOF Platt Scaling + поправка на сдвиг априорной вероятности Saerens et al. (2002) и оценка эпистемической неопределённости виртуальными ансамблями (`unc_ens`).
* **Риск-ориентированная модель стоимости:** функция Тоблера, приоритет троп и подъездных дорог OSM ($\eta_{\min} = 1.0$), конечный штраф летнего брода рек и ручьёв (`60 с`), жёсткие барьеры (`natural=cliff` с `all_touched=True`, стоячие озёра и `slope_max_deg > 35°` вне троп/дорог), риск-нейтральное матожидание (`mode="ml"`) и аддитивный энтропийный риск ($c_v^\theta$ через `logaddexp` при `theta_per_hour > 0`) с сохранением допустимости эвристики $A^*$.
* **Топологически безопасный `Numba A*` и сглаживание:** `@njit(nogil=True, cache=True)` с собственной бинарной кучей (`g` в `float64`, рёбра в `float32`), запрет диагональных утечек мимо барьеров, 4-связные `component_id` для ответа «нет пути» за $O(1)$ и привязки A/B, а также упрощение Дугласа–Пейкера с проверкой обходом **supercover (Amanatides–Woo)** (0 касаний барьеров, рост стоимости $\le 2\%$).
* **Веб-демо без сборщиков:** один процесс FastAPI (`/route`, `/gpx`, `/health`, `/meta`, `/overlays/{filename}`) + автономная SPA-страница на Leaflet (`static/index.html`) в контейнере `Dockerfile` + `docker-compose.yml`.

---

## Архитектура

```text
Офлайн GIS & ML пайплайн (pipeline/)
  [GEE: S2_SR_HARMONIZED Лето+Осень (Cloud Score+), FABDEM bilinear, доли ESA]
  + [OSM: тропы, дороги, реки/ручьи, озёра, обрывы, ООПТ] + [Разметка QGIS]
                                        |
                                        v
  [CatBoost + Spatial OOF Platt Scaling + поправка Saerens + виртуальные ансамбли]
                                        |
                                        v
  data/artifacts/layers_vN.npz (только примитивы) + manifest.json + PNG-оверлеи EPSG:3857
                                        |
                                        | docker-compose read-only volumes (:ro)
                                        | старт (~127 мс): cost_config.yaml -> 8-граф
                                        v
Онлайн-сервис (app/ + router/ + static/)
  POST /route  --> Numba A* (@njit, nogil=True) --> Douglas-Peucker + Supercover
                   |_ GeoJSON, профиль высот, диапазон времени, флаги риска, data_version
  POST /gpx    --> Stateless-экспорт GPX (gpxpy)
  GET  /       --> SPA на Leaflet (ESA vs ML, оверлеи P_zherep и unc_ens)
```

---

## Подтверждённые результаты Gate G2

Верификация относительно эталонной `scipy.sparse.csgraph.dijkstra` на `layers_v0_6_s2only.npz` (полный отчёт: [`experiments/step3_router_g2/gate_g2_report.json`](experiments/step3_router_g2/gate_g2_report.json)):

* **Точная оптимальность:** `1000 / 1000` случайных пар A–B совпали со SciPy Dijkstra с **`max_rel_err = 0.0`** (медианное время $A^*$ — `36.3 мс`); проверены все режимы (`tobler`, `esa`, `ml` при $\theta=0$ и $\theta=2$) и монотонность энтропийного риска.
* **Бенчмарк задержек** (по 25 пар в каждом диапазоне):

| Диапазон расстояний | p50 (мс) | p95 (мс) | p99 (мс) | Медиана узлов |
| :--- | ---: | ---: | ---: | ---: |
| 1–3 км | 2.6 | 4.1 | 6.0 | 9 308 |
| 3–7 км | 7.8 | 16.8 | 29.8 | 49 769 |
| 7–15 км | 18.0 | 38.4 | 41.7 | 122 698 |
| 15–25 км | 53.4 | 87.6 | 88.1 | 367 627 |
| 25–35 км | 88.2 | 114.7 | 122.5 | 607 488 |

* **Примеры обхода жерепа `ESA vs ML` (превью `v0.6`):**
  * *Шпиці → Гутин Томнатик*: сокращение вторжения в `P(zherep) >= 0.5` с **`272 м` до `0 м`** (`+11 мин`, `4.19 км → 4.55 км`).
  * *Брескул → Туркул*: сокращение вторжения в `P(zherep) >= 0.5` с **`297 м` до `85 м`**.

---

## Структура репозитория

```text
.
├── config/cost_config.yaml           # Веса проходимости, барьеры, сглаживание и пороги UI
├── docs/SPEC_v3.md                   # Полная спецификация v3 (EN; русская копия: docs/SPEC_v3.ru.md)
├── pipeline/                         # Офлайн GEE, OSM, QGIS-подготовка, ML и рендер оверлеев
│   ├── export_gee.py                 # Выровненный экспорт из GEE (crsTransform, UTM 35N)
│   ├── parse_osm_pbf.py              # Извлечение векторных слоёв OSM в GeoPackage
│   ├── prepare_step2_qgis.py         # Обрезка растров (1133x833), рельеф FABDEM, блоки 2x2 км
│   ├── rasterize_osm.py              # Растеризация OSM в data/processed/osm_masks.npz
│   ├── build_layers_v0.py            # Сборка базового ESA-only артефакта layers_v0_esa.npz
│   ├── run_step2_ml.py               # Spatial CV, абляция, Platt+Saerens, виртуальные ансамбли
│   └── render_step2_artifacts.py     # Графики + PNG-оверлеи в EPSG:3857 для Leaflet
├── router/                           # Ядро маршрутизации (5 модулей + ленивый __init__)
│   ├── schemas.py                    # Frozen Pydantic v2 CostConfig, RasterLayers, RoutingGraph
│   ├── cost_model.py                 # Построение 8-графа (Tobler/ESA/ML/энтроп. риск), барьеры, привязка
│   ├── astar.py                      # Ядро поиска пути Numba @njit(nogil=True) A* с бинарной кучей
│   ├── smoothing.py                  # Douglas-Peucker + Amanatides-Woo supercover и аналитика маршрута
│   └── engine.py                     # CoordinateMapper (4-угловой bbox) и фасад RoutingEngine
├── app/                              # FastAPI-сервис (1 воркер + threadpool, DI через create_app)
│   ├── settings.py                   # AppSettings (env/DI), пресеты и дисклеймер
│   ├── schemas.py                    # Request/Response Pydantic v2 схемы OpenAPI
│   ├── service.py                    # RoutingService, резолвер артефактов, GeoJSON и экспорт GPX
│   ├── routes.py                     # FastAPI APIRouter с Depends(get_routing_service)
│   └── main.py                       # Фабрика create_app() и точка входа uvicorn (app.main:app)
├── static/index.html                 # SPA UI на Leaflet (ESA vs ML, оверлеи, профиль, GPX)
├── tests/                            # Набор pytest (unit, Hypothesis property, anti-leak гарды, integration)
│   ├── unit/                         # Изолированные unit-тесты и научные AST-гарды
│   ├── property/                     # Property-based инварианты на Hypothesis
│   └── integration/                  # Golden-маршруты, E2E FastAPI и Gate G2 pytest
├── experiments/                      # Превью-графики ML, JSON-отчёты Gate G2 и скрипты бенчмарков
├── data/artifacts/                   # Манифесты, границы и PNG-оверлеи EPSG:3857 (.npz в .gitignore)
├── Dockerfile
├── docker-compose.yml
└── requirements-app.txt
```

---

## Быстрый старт (веб-демо)

> **Примечание:** тяжёлые растры и бинарные артефакты `data/artifacts/layers_*.npz` исключены через `.gitignore`. Перед запуском сервиса убедитесь, что локально собран `data/artifacts/layers_v1.npz` или `data/artifacts/layers_v0_6_s2only.npz` (см. раздел ниже).

### Вариант 1: Docker Compose (рекомендуется)

```bash
docker compose up --build
```

Откройте `http://localhost:8000`. Папка `data/artifacts/` и файл `config/cost_config.yaml` монтируются в режиме `:ro`, поэтому веса можно менять с перезапуском контейнера без пересборки образа.

### Вариант 2: Локальный запуск Python

```bash
pip install -r requirements-app.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

---

## Эндпоинты API

| Метод | Путь | Назначение |
| :--- | :--- | :--- |
| `GET` | `/` | Веб-интерфейс Leaflet (`static/index.html`) |
| `GET` | `/health` | Состояние сервиса, `data_version`, размер сетки, активные режимы |
| `GET` | `/meta` | Границы карты (WGS84), метаданные оверлеев EPSG:3857, пресеты маршрутов, дисклеймер |
| `GET` | `/overlays/{filename}` | Белый список PNG-оверлеев из `data/artifacts/` |
| `POST` | `/route` | Расчёт маршрута (`both` / `ml` / `esa` / `tobler`, опционально `theta_per_hour`): GeoJSON, профиль высот, диапазон времени, флаги риска и сравнение ESA vs ML |
| `POST` | `/gpx` | Stateless-экспорт GPX (`gpxpy`) из переданной геометрии |

---

## Воспроизведение офлайн-пайплайна с нуля

1. **Установка полных зависимостей пайплайна:**
   ```bash
   pip install earthengine-api rasterio geopandas pandas numpy scipy scikit-learn catboost numba fastapi uvicorn gpxpy pyyaml shapely pyproj tifffile matplotlib
   earthengine authenticate
   ```
2. **Выгрузка растров GEE и извлечение слоёв OSM:**
   ```bash
   python pipeline/export_gee.py
   # Скачать chornohora_s2_30m.tif, chornohora_fabdem_30m.tif, chornohora_esa_frac_30m.tif в data/raw/
   osmium extract -b 24.22,47.99,24.79,48.26 -s smart data/raw/ukraine-latest-internal.osm.pbf -o data/raw/chornohora.osm.pbf -O
   python pipeline/parse_osm_pbf.py
   ```
3. **Обрезка сетки (`1133 × 833`, 0% NaN), производные рельефа и растеризация OSM:**
   ```bash
   python pipeline/prepare_step2_qgis.py
   python pipeline/rasterize_osm.py
   python pipeline/build_layers_v0.py
   ```
4. **Обучение откалиброванной ML-модели и рендер оверлеев:**
   ```bash
   python pipeline/run_step2_ml.py
   python pipeline/render_step2_artifacts.py
   ```

---

## Верификация и тесты

```bash
# Быстрые unit-тесты, Hypothesis property-тесты и anti-leakage гарды (без .npz)
pytest -m "unit or property or ml_guard"

# Golden-маршруты Черногоры и E2E-тесты FastAPI (требуется локальный layers_v0_6_s2only.npz)
pytest -m "integration and not slow"

# Полная верификация Gate G2: 1000 пар A* vs SciPy Dijkstra и проверка SLA
pytest -m slow

# Пересборка отчёта experiments/step3_router_g2/gate_g2_report.json с разбивкой задержек по дистанциям
python experiments/step3_router_g2/run_gate_g2_benchmark.py
```

---

## Дисклеймер и лицензии данных

* **Безопасность навигации:** разрешение сетки — `30 × 30 м`, модель откалибрована строго под **летний туристический сезон (летнюю межень)**. Система не учитывает погоду, снежники, бурелом и мелкие скальные выступы; на территории **Карпатского биосферного заповедника (КБЗ)** и **Карпатского НПП (КНПП)** действует заповедный режим. Не заменяет офлайн-карту, GPS и навыки горной навигации.
* **Источники и лицензии данных:**
  * **Sentinel-2** (`COPERNICUS/S2_SR_HARMONIZED` + Cloud Score+) — Copernicus / ESA.
  * **FABDEM 30 м** — Hawker et al. (2022), лицензия **`CC BY-NC-SA 4.0`** (некоммерческое использование).
  * **ESA WorldCover v200** — Zanaga et al. (2022), `CC BY 4.0`.
  * **OpenStreetMap** contributors — `ODbL`.
