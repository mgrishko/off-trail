"""FastAPI application factory and uvicorn entrypoint (app.main:app).

Endpoints:
  GET  /                    -> static/index.html (Leaflet SPA)
  GET  /health              -> service health, data version, grid size, modes
  GET  /meta                -> bbox, EPSG:3857 overlays, presets, disclaimer
  GET  /overlays/{filename} -> PNG overlay (allowlisted *.png from data/artifacts/)
  POST /route               -> route calculation (both / ml / esa / tobler), GeoJSON, profile, flags
  POST /gpx                 -> stateless GPX export (gpxpy)

[RU]
Фабрика FastAPI-приложения (Application Factory) и точка входа для uvicorn (app.main:app).

Эндпоинты:
  GET  /                    -> static/index.html (Leaflet SPA)
  GET  /health              -> состояние, версия данных, размер сетки, режимы
  GET  /meta                -> bbox, оверлеи EPSG:3857, пресеты, дисклеймер
  GET  /overlays/{filename} -> PNG-оверлей (белый список *.png из data/artifacts/)
  POST /route               -> расчёт маршрута (both / ml / esa / tobler), GeoJSON, профиль, флаги
  POST /gpx                 -> stateless-экспорт GPX (gpxpy)
"""

from __future__ import annotations

import math
import os
from contextlib import asynccontextmanager

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.routes import router as api_router
from app.service import RoutingService
from app.settings import DEFAULT_STATIC_DIR, AppSettings
from router.smoothing import format_duration_hm

# Backward-compatibility alias.
# [RU] Псевдоним для обратной совместимости.
_fmt_hm = format_duration_hm


def _sanitize_non_finite(obj: object) -> object:
    """Recursively replace NaN/Inf with strings so JSONResponse(allow_nan=False) never raises 500.

    [RU] Рекурсивно заменить NaN/Inf на строки, чтобы JSONResponse(allow_nan=False) не падал с 500.
    """
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_non_finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_non_finite(v) for v in obj]
    return obj


def create_app(
    settings: AppSettings | None = None,
    *,
    service: RoutingService | None = None,
) -> FastAPI:
    """Create an isolated FastAPI instance with Dependency Injection and no global state.

    [RU] Создать изолированный экземпляр FastAPI с Dependency Injection без глобального state.
    """

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        eff_settings = (
            settings
            if settings is not None
            else (service.settings if service is not None else AppSettings.from_env())
        )
        fastapi_app.state.settings = eff_settings
        fastapi_app.state.routing_service = (
            service if service is not None else RoutingService.from_settings(eff_settings)
        )
        yield

    application = FastAPI(title="Chornohora Off-Trail Router", version="0.6", lifespan=lifespan)

    @application.exception_handler(RequestValidationError)
    async def _validation_exception_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        safe_detail = _sanitize_non_finite(jsonable_encoder(exc.errors()))
        return JSONResponse(status_code=422, content={"detail": safe_detail})

    static_dir = settings.static_dir if settings is not None else DEFAULT_STATIC_DIR
    if static_dir.exists():
        application.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    application.include_router(api_router)
    return application


app = create_app()

__all__ = [
    "AppSettings",
    "RoutingService",
    "create_app",
    "app",
    "_fmt_hm",
]
