"""FastAPI HTTP routes with Dependency Injection (sync handlers -> AnyIO threadpool).

[RU] HTTP-роуты FastAPI с Dependency Injection (синхронные обработчики -> AnyIO threadpool).
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, Response

from app.schemas import (
    GpxRequest,
    HealthResponse,
    MetaResponse,
    RouteRequest,
    RouteResponse,
)
from app.service import (
    InvalidGpxCoordinateError,
    InvalidOverlayFilenameError,
    OverlayNotFoundError,
    RoutingService,
    build_gpx_export,
)
from app.settings import AppSettings
from router.engine import OutOfGridError

router = APIRouter()


def get_settings(request: Request) -> AppSettings:
    return request.app.state.settings


def get_routing_service(request: Request) -> RoutingService:
    service: RoutingService | None = getattr(request.app.state, "routing_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Routing service is not initialized")
    return service


@router.get("/", include_in_schema=False)
def index(settings: AppSettings = Depends(get_settings)) -> FileResponse:
    return FileResponse(settings.static_dir / "index.html")


@router.get("/health", response_model=HealthResponse)
def health(service: RoutingService = Depends(get_routing_service)) -> HealthResponse:
    return service.get_health()


@router.get("/meta", response_model=MetaResponse)
def meta(service: RoutingService = Depends(get_routing_service)) -> MetaResponse:
    return service.get_meta()


@router.get("/overlays/{filename}")
def get_overlay(
    filename: str,
    service: RoutingService = Depends(get_routing_service),
) -> FileResponse:
    try:
        path = service.resolve_overlay_path(filename)
    except InvalidOverlayFilenameError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OverlayNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(path, media_type="image/png")


@router.post("/route", response_model=RouteResponse, response_model_exclude_none=True)
def route(
    req: RouteRequest,
    service: RoutingService = Depends(get_routing_service),
) -> RouteResponse:
    try:
        return service.compute_route(req)
    except OutOfGridError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/gpx")
def export_gpx(req: GpxRequest) -> Response:
    try:
        xml, safe_name = build_gpx_export(req)
    except InvalidGpxCoordinateError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return Response(
        content=xml,
        media_type="application/gpx+xml",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}.gpx"'},
    )
