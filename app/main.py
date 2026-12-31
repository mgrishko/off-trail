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

import base64
import math
import os
import secrets
from contextlib import asynccontextmanager

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse

from app.routes import router as api_router
from app.service import RoutingService
from app.settings import AppSettings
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


def _check_basic_auth(auth_header: str | None, expected_user: str, expected_password: str) -> bool:
    """Validate an HTTP Basic Authorization header using constant-time comparison."""
    if not auth_header or not auth_header.startswith("Basic "):
        return False
    try:
        decoded = base64.b64decode(auth_header[6:].strip(), validate=True).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return False
    username, sep, password = decoded.partition(":")
    if not sep:
        return False
    user_ok = secrets.compare_digest(username.encode("utf-8"), expected_user.encode("utf-8"))
    pass_ok = secrets.compare_digest(password.encode("utf-8"), expected_password.encode("utf-8"))
    return user_ok and pass_ok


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

    @application.middleware("http")
    async def _basic_auth_middleware(request: Request, call_next):
        eff_settings: AppSettings | None = getattr(request.app.state, "settings", None) or settings
        if eff_settings is not None and eff_settings.basic_auth_enabled:
            assert eff_settings.basic_auth_user is not None
            assert eff_settings.basic_auth_password is not None
            if not _check_basic_auth(
                request.headers.get("authorization"),
                eff_settings.basic_auth_user,
                eff_settings.basic_auth_password,
            ):
                return PlainTextResponse(
                    "Unauthorized",
                    status_code=401,
                    headers={
                        "WWW-Authenticate": 'Basic realm="Chornohora Off-Trail Router", charset="UTF-8"',
                        "Cache-Control": "no-store",
                    },
                )
            response = await call_next(request)
            response.headers["Cache-Control"] = "private, no-store"
            return response
        return await call_next(request)

    @application.exception_handler(RequestValidationError)
    async def _validation_exception_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        safe_detail = _sanitize_non_finite(jsonable_encoder(exc.errors()))
        return JSONResponse(status_code=422, content={"detail": safe_detail})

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
