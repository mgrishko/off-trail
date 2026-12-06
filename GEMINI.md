# Off-Trail Routing System (Черногора) — Инструкции проекта

Полная спецификация и единый источник истины (Single Source of Truth): `docs/SPEC_v3.md`.
При любом противоречии между кодом, старыми заметками и `docs/SPEC_v3.md` приоритет всегда у `docs/SPEC_v3.md` и данного файла.

## Суть и границы проекта
* **Цель:** повысить достоверность карты проходимости для расчета пешеходных off-trail маршрутов в субальпийском поясе массива Черногора (Украинские Карпаты) за счет уточнения ESA WorldCover откалиброванной вероятностной моделью плотного стланика (жереп *Pinus mugo*) по данным Sentinel-2 и FABDEM, с количественной оценкой влияния на маршруты.
* **Срок и баланс:** жесткий лимит **12 недель** (1 разработчик); 60% — геоданные, ML и экспериментальная валидация, 40% — движок маршрутизации, API, UI и контейнеризация.
* **Стек:** Python (GEE API, `rasterio`, `geopandas`, `scikit-learn`, `catboost`, `scipy`, `numba`, `fastapi`, `gpxpy`), фронтенд — одна HTML/JS страница на **Leaflet** без сборщика, деплой — `Dockerfile` + `docker-compose.yml`.

## Структура репозитория
```text
/Users/mgrishko/study/diploma/off-trail-project/
├── GEMINI.md                    # Этот файл (всегда в контексте)
├── docs/SPEC_v3.md              # Полная спецификация v3
├── .agents/rules/               # Модульные правила (gis-ml, routing, experiments)
├── config/cost_config.yaml      # Веса проходимости и штрафы (монтируется :ro)
├── pipeline/                    # Офлайн GEE, OSM, разметка, ML, сборка layers_vN.npz
├── router/                      # Ядро Numba A*, cost-модель, supercover-сглаживание
├── app/                         # FastAPI (1 процесс + threadpool)
├── static/                      # SPA UI на Leaflet (без React/сборщиков)
├── experiments/                 # Скрипты и артефакты Экспериментов №1–3
├── tests/                       # Верификация Дейкстрой, property-тесты, бенчмарки
├── data/
│   ├── raw/                     # GeoTIFF из GEE, OSM (в .gitignore)
│   ├── qgis/                    # Пространственные блоки, сетки, разметка
│   └── artifacts/               # layers_vN.npz, manifest.json, PNG EPSG:3857
├── Dockerfile
└── docker-compose.yml