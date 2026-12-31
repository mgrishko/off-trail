"""Pydantic v2 request and response schemas for the FastAPI service.

[RU] Pydantic v2 схемы запросов и ответов FastAPI-сервиса.
"""

from __future__ import annotations

import math
from typing import Any, Final, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

MAX_WAYPOINTS: Final[int] = 15


def _validate_latlon_pair(v: tuple[float, float] | list[float]) -> tuple[float, float]:
    lat, lon = float(v[0]), float(v[1])
    if not (math.isfinite(lat) and math.isfinite(lon)):
        raise ValueError("Coordinates must be finite numbers")
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        raise ValueError("Coordinates out of WGS84 range (lat in [-90, 90], lon in [-180, 180])")
    return (lat, lon)


class RouteRequest(BaseModel):
    start: tuple[float, float] | None = Field(default=None, description="[lat, lon] in WGS84")
    goal: tuple[float, float] | None = Field(default=None, description="[lat, lon] in WGS84")
    waypoints: list[tuple[float, float]] | None = Field(
        default=None,
        min_length=2,
        max_length=MAX_WAYPOINTS,
        description="Ordered list of 2..15 [lat, lon] waypoints in WGS84",
    )
    mode: Literal["both", "ml", "esa", "tobler"] = "both"
    theta_per_hour: float = Field(0.0, ge=0.0, le=100.0)

    @field_validator("start", "goal")
    @classmethod
    def _validate_latlon(cls, v: tuple[float, float] | None) -> tuple[float, float] | None:
        if v is None:
            return None
        return _validate_latlon_pair(v)

    @field_validator("waypoints")
    @classmethod
    def _validate_waypoints(
        cls, v: list[tuple[float, float]] | None
    ) -> list[tuple[float, float]] | None:
        if v is None:
            return None
        return [_validate_latlon_pair(pt) for pt in v]

    @field_validator("theta_per_hour")
    @classmethod
    def _validate_theta(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("theta_per_hour must be finite")
        return v

    @model_validator(mode="after")
    def _validate_endpoints(self) -> RouteRequest:
        has_pair = self.start is not None or self.goal is not None
        has_wp = self.waypoints is not None
        if has_pair and has_wp:
            raise ValueError("Provide either 'waypoints' or 'start' and 'goal', not both")
        if not has_wp and (self.start is None or self.goal is None):
            raise ValueError(
                f"Provide either 'waypoints' (2..{MAX_WAYPOINTS} points) or both 'start' and 'goal'"
            )
        return self

    @property
    def resolved_waypoints(self) -> tuple[tuple[float, float], ...]:
        if self.waypoints is not None:
            return tuple(self.waypoints)
        assert self.start is not None and self.goal is not None
        return (self.start, self.goal)


class GpxWaypoint(BaseModel):
    lat: float
    lon: float
    name: str = Field(..., min_length=1, max_length=64)
    ele: float | None = None

    @model_validator(mode="after")
    def _validate_coords(self) -> GpxWaypoint:
        _validate_latlon_pair((self.lat, self.lon))
        if self.ele is not None and not math.isfinite(self.ele):
            raise ValueError("Waypoint elevation must be a finite number")
        return self


class GpxRequest(BaseModel):
    name: str = Field("Chornohora off-trail route", max_length=120)
    coordinates: list[list[float]] = Field(
        ..., min_length=2, description="[[lon, lat] or [lon, lat, ele], ...]"
    )
    waypoints: list[GpxWaypoint] | None = Field(default=None, max_length=MAX_WAYPOINTS)


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    data_version: str
    test_evaluated: bool
    grid: list[int]
    modes: list[str] = Field(default_factory=lambda: ["tobler", "esa", "ml", "both"])


class OverlayInfo(BaseModel):
    url: str
    file: str
    leaflet_bounds_4326: list[list[float]]
    size_kb: float | None = None


class PresetRoute(BaseModel):
    id: str
    label: str
    start: list[float]
    goal: list[float]


class MetaResponse(BaseModel):
    data_version: str
    test_evaluated: bool
    layers_file: str | None
    grid: list[int]
    bbox_4326: list[list[float]]
    overlays: dict[str, OverlayInfo]
    presets: list[PresetRoute]
    warnings_config: dict[str, Any]
    disclaimer: str
    max_waypoints: int = MAX_WAYPOINTS


class RouteFlags(BaseModel):
    trail_pct: float
    offtrail_pct: float
    zherep_p50_m: float
    mean_p_zherep: float
    max_unc_ens: float
    high_unc_m: float
    min_clear_obs: float
    low_clear_obs_px: int
    max_slope_deg: float
    steep_gt25_m: float
    water_crossings: int
    touches_major_river: bool
    touches_protected: bool


class ProfilePoint(BaseModel):
    d_km: float
    h_m: float
    on_trail: bool
    p_zherep: float
    unc_ens: float


class GeoJsonLineGeometry(BaseModel):
    type: Literal["LineString"] = "LineString"
    coordinates: list[list[float]]


class GeoJsonFeature(BaseModel):
    type: Literal["Feature"] = "Feature"
    properties: dict[str, Any]
    geometry: GeoJsonLineGeometry


class GeoJsonFeatureCollection(BaseModel):
    type: Literal["FeatureCollection"] = "FeatureCollection"
    features: list[GeoJsonFeature]


class RouteLegSummary(BaseModel):
    index: int
    distance_km: float
    time_min: float
    time_str: str
    ascent_m: int
    descent_m: int
    astar_ms: float
    cum_distance_km: float


class UnreachableRouteResponse(BaseModel):
    mode: Literal["both", "ml", "esa", "tobler"]
    reachable: Literal[False] = False
    reason: str
    data_version: str
    snap_start_m: float | None = None
    snap_goal_m: float | None = None
    snapped_start: list[float] | None = None
    snapped_goal: list[float] | None = None
    snapped_waypoints: list[list[float]] | None = None
    snap_distances_m: list[float] | None = None
    failed_point_index: int | None = None
    failed_leg_index: int | None = None


class SingleRouteResponse(BaseModel):
    mode: Literal["tobler", "esa", "ml"]
    theta_per_hour: float
    reachable: Literal[True] = True
    data_version: str
    distance_km: float
    time_min: float
    time_str: str
    time_range_str: str
    ascent_m: int
    descent_m: int
    astar_ms: float
    expanded_nodes: int
    nodes_raw_smooth: list[int]
    snap_start_m: float
    snap_goal_m: float
    snapped_start: list[float] | None = None
    snapped_goal: list[float] | None = None
    snapped_waypoints: list[list[float]] | None = None
    snap_distances_m: list[float] | None = None
    legs: list[RouteLegSummary] | None = None
    flags: RouteFlags
    geojson: GeoJsonFeatureCollection
    profile: list[ProfilePoint]


class BothRoutesResponse(BaseModel):
    mode: Literal["both"] = "both"
    reachable: bool
    data_version: str
    snapped_start: list[float]
    snapped_goal: list[float]
    snapped_waypoints: list[list[float]] | None = None
    snap_distances_m: list[float] | None = None
    esa: SingleRouteResponse | UnreachableRouteResponse
    ml: SingleRouteResponse | UnreachableRouteResponse
    comparison: dict[str, float]


RouteResponse = BothRoutesResponse | SingleRouteResponse | UnreachableRouteResponse
