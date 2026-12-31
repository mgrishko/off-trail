"""Routing service business logic: artifacts, RoutingService, GeoJSON/profile, and GPX export.

[RU] Бизнес-логика сервиса маршрутизации: артефакты, RoutingService, GeoJSON/профиль и GPX-экспорт.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import gpxpy
import gpxpy.gpx
import numpy as np

from app.schemas import (
    MAX_WAYPOINTS,
    BothRoutesResponse,
    GeoJsonFeature,
    GeoJsonFeatureCollection,
    GeoJsonLineGeometry,
    GpxRequest,
    HealthResponse,
    MetaResponse,
    OverlayInfo,
    PresetRoute,
    ProfilePoint,
    RouteFlags,
    RouteLegSummary,
    RouteRequest,
    RouteResponse,
    SingleRouteResponse,
    UnreachableRouteResponse,
)
from app.settings import DISCLAIMER_TEXT, PRESET_RC, AppSettings
from router.engine import OutOfGridError, RoutingEngine
from router.schemas import RoutePlanResult, RoutingMode, parse_routing_mode
from router.smoothing import classify_route_segments, format_duration_hm

logger = logging.getLogger(__name__)


class InvalidOverlayFilenameError(ValueError):
    """Invalid PNG overlay filename (e.g., path traversal or unsupported extension).

    [RU] Некорректное имя файла PNG-оверлея (например, path traversal или неверное расширение).
    """


class OverlayNotFoundError(FileNotFoundError):
    """Overlay is absent from the allowlist or missing on disk.

    [RU] Оверлей отсутствует в белом списке или на диске.
    """


class InvalidGpxCoordinateError(ValueError):
    """Invalid coordinates in a GPX export request.

    [RU] Некорректные координаты в запросе экспорта GPX.
    """


def _first_existing(candidates: list[Path]) -> Path | None:
    for path in candidates:
        if path.exists():
            return path
    return None


def resolve_artifacts(settings: AppSettings) -> tuple[Path, Path | None, Path | None]:
    """Resolve (layers_npz, manifest_json, overlays_bounds_json) artifact paths.

    When LAYERS_PATH is explicitly set, matches only the corresponding manifest/overlays
    (never substitutes an unrelated manifest_v0_6_s2only.json for a custom artifact).

    [RU]
    Разрешить пути (layers_npz, manifest_json, overlays_bounds_json).

    При явном LAYERS_PATH подбирает только соответствующий манифест/оверлеи (никогда не подменяет
    чужой manifest_v0_6_s2only.json на произвольный пользовательский артефакт).
    """
    art_dir = settings.artifacts_dir

    if settings.layers_path is not None:
        lp = settings.layers_path
        manifest_candidates: list[Path] = []
        overlay_candidates: list[Path] = []

        if lp.name == "layers_v1.npz":
            manifest_candidates = [lp.parent / "manifest.json", art_dir / "manifest.json"]
            overlay_candidates = [lp.parent / "overlays_v1_bounds.json", art_dir / "overlays_v1_bounds.json"]
        elif lp.stem.startswith("layers_"):
            tag = lp.stem.removeprefix("layers_")
            manifest_candidates = [lp.parent / f"manifest_{tag}.json", art_dir / f"manifest_{tag}.json"]
            if lp.name == "layers_v0_6_s2only.npz":
                overlay_candidates = [
                    lp.parent / "overlays_v0_6_bounds.json",
                    art_dir / "overlays_v0_6_bounds.json",
                ]
            else:
                overlay_candidates = [
                    lp.parent / f"overlays_{tag}_bounds.json",
                    art_dir / f"overlays_{tag}_bounds.json",
                ]
        else:
            manifest_candidates = [lp.with_name(f"{lp.stem}_manifest.json")]

        return lp, _first_existing(manifest_candidates), _first_existing(overlay_candidates)

    if (art_dir / "layers_v1.npz").exists():
        lp = art_dir / "layers_v1.npz"
        mp = art_dir / "manifest.json"
        op = art_dir / "overlays_v1_bounds.json"
    else:
        lp = art_dir / "layers_v0_6_s2only.npz"
        mp = art_dir / "manifest_v0_6_s2only.json"
        op = art_dir / "overlays_v0_6_bounds.json"

    return lp, (mp if mp.exists() else None), (op if op.exists() else None)


class RoutingService:
    """Stateless FastAPI service layer over RoutingEngine (no global state).

    [RU] Сервисный слой над RoutingEngine для FastAPI (без глобального состояния).
    """

    def __init__(
        self,
        *,
        settings: AppSettings,
        engine: RoutingEngine,
        layers_path: Path,
        manifest: dict | None = None,
        overlays: dict[str, OverlayInfo] | None = None,
        presets: list[PresetRoute] | None = None,
    ) -> None:
        self.settings = settings
        self.engine = engine
        self.layers_path = layers_path
        self.manifest = manifest or {}
        self.data_version = str(self.manifest.get("version", layers_path.stem))
        self.test_evaluated = bool(self.manifest.get("test_evaluated", False))
        self.overlays: dict[str, OverlayInfo] = overlays or {}
        self.presets: list[PresetRoute] = presets if presets is not None else self._build_presets()
        self._bbox_4326 = self.engine.mapper.bbox_4326()

    @classmethod
    def from_settings(cls, settings: AppSettings, *, warmup_jit: bool = True) -> RoutingService:
        """Load raster artifacts, initialize RoutingEngine, and warm up Numba JIT.

        [RU] Загрузить артефакты, инициализировать RoutingEngine и прогреть Numba JIT.
        """
        t0 = time.perf_counter()
        lp, mp, op = resolve_artifacts(settings)
        if not lp.exists():
            raise RuntimeError(f"Layers artifact not found: {lp}")

        engine = RoutingEngine.from_files(
            lp,
            settings.cost_config_path,
            warmup_jit=warmup_jit,
            theta_cache_maxsize=settings.theta_cache_maxsize,
        )

        manifest: dict = {}
        if mp is not None and mp.exists():
            manifest = json.loads(mp.read_text(encoding="utf-8"))

        overlays: dict[str, OverlayInfo] = {}
        if op is not None and op.exists():
            raw_ov = json.loads(op.read_text(encoding="utf-8"))
            for key in ("p_zherep", "unc_ens"):
                if key not in raw_ov:
                    continue
                fname = str(raw_ov[key]["file"])
                if (settings.artifacts_dir / fname).exists() or (op.parent / fname).exists():
                    overlays[key] = OverlayInfo(
                        url=f"/overlays/{fname}",
                        file=fname,
                        leaflet_bounds_4326=raw_ov[key]["leaflet_bounds_4326"],
                        size_kb=raw_ov[key].get("size_kb"),
                    )

        service = cls(
            settings=settings,
            engine=engine,
            layers_path=lp,
            manifest=manifest,
            overlays=overlays,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "[STARTUP OK] %s (%s), grid=(%dx%d), test_evaluated=%s, warmup=%.0f ms",
            service.data_version,
            lp.name,
            service.h,
            service.w,
            service.test_evaluated,
            dt_ms,
        )
        return service

    def _build_presets(self) -> list[PresetRoute]:
        presets: list[PresetRoute] = []
        for p in PRESET_RC:
            sr_p, sc_p = p["start"]
            gr_p, gc_p = p["goal"]
            if self.engine.mapper.in_bounds(sr_p, sc_p) and self.engine.mapper.in_bounds(gr_p, gc_p):
                presets.append(
                    PresetRoute(
                        id=str(p["id"]),
                        label=str(p["label"]),
                        start=self.rc_to_latlon(sr_p, sc_p),
                        goal=self.rc_to_latlon(gr_p, gc_p),
                    )
                )
        return presets

    @property
    def h(self) -> int:
        return self.engine.layers.height

    @property
    def w(self) -> int:
        return self.engine.layers.width

    @property
    def bbox_4326(self) -> list[list[float]]:
        return self._bbox_4326

    def rc_to_lonlat(self, r: int | float, c: int | float) -> tuple[float, float]:
        return self.engine.mapper.rc_to_lonlat(r, c)

    def rc_to_latlon(self, r: int | float, c: int | float) -> list[float]:
        return self.engine.mapper.rc_to_latlon(r, c)

    def latlon_to_rc(self, lat: float, lon: float) -> tuple[int, int]:
        return self.engine.mapper.latlon_to_rc(lat, lon)

    def get_health(self) -> HealthResponse:
        return HealthResponse(
            status="ok",
            data_version=self.data_version,
            test_evaluated=self.test_evaluated,
            grid=[self.h, self.w],
            modes=["tobler", "esa", "ml", "both"],
        )

    def get_meta(self) -> MetaResponse:
        return MetaResponse(
            data_version=self.data_version,
            test_evaluated=self.test_evaluated,
            layers_file=self.layers_path.name,
            grid=[self.h, self.w],
            bbox_4326=self.bbox_4326,
            overlays=self.overlays,
            presets=self.presets,
            warnings_config=self.engine.cfg.warnings.model_dump(),
            disclaimer=DISCLAIMER_TEXT,
            max_waypoints=MAX_WAYPOINTS,
        )

    def resolve_overlay_path(self, filename: str) -> Path:
        """Validate an overlay filename against the allowlist and return its disk path.

        [RU] Проверить имя оверлея по белому списку и вернуть путь на диске.
        """
        if Path(filename).name != filename or not filename.endswith(".png"):
            raise InvalidOverlayFilenameError("Invalid overlay filename")
        allowed = {ov.file for ov in self.overlays.values()}
        if filename not in allowed:
            raise OverlayNotFoundError("Overlay not found")
        path = self.settings.artifacts_dir / filename
        if not path.exists():
            raise OverlayNotFoundError("Overlay file missing")
        return path

    def _plan_to_response(
        self,
        plan: RoutePlanResult,
    ) -> SingleRouteResponse | UnreachableRouteResponse:
        """Convert a RoutingEngine plan result into an API response with GeoJSON, profile, flags, and legs.

        [RU] Преобразовать результат RoutingEngine в API-ответ с GeoJSON, профилем, флагами и участками.
        """
        mode_lit: Literal["tobler", "esa", "ml"] = plan.mode.value  # type: ignore[assignment]
        snapped_waypoints = (
            [self.rc_to_latlon(r, c) for r, c in plan.snapped_waypoints_rc]
            if plan.snapped_waypoints_rc
            else None
        )
        snap_distances = (
            [round(float(d), 1) for d in plan.snap_distances_m] if plan.snap_distances_m else None
        )

        if not plan.reachable or plan.stats is None:
            return UnreachableRouteResponse(
                mode=mode_lit,
                reachable=False,
                reason=plan.reason or "Path not found.",
                snap_start_m=round(float(plan.snap_start_m), 1),
                snap_goal_m=round(float(plan.snap_goal_m), 1),
                snapped_waypoints=snapped_waypoints,
                snap_distances_m=snap_distances,
                failed_point_index=plan.failed_point_index,
                failed_leg_index=plan.failed_leg_index,
                data_version=self.data_version,
            )

        layers = self.engine.layers
        warnings_cfg = self.engine.cfg.warnings
        r_arr = plan.raw_rows
        c_arr = plan.raw_cols
        sm_r = plan.smooth_rows
        sm_c = plan.smooth_cols
        st = plan.stats

        kinds, seg_summary = classify_route_segments(
            r_arr,
            c_arr,
            layers,
            cell_size_m=layers.cell_size_m,
            high_unc_threshold=warnings_cfg.high_uncertainty_threshold,
            steep_deg_threshold=warnings_cfg.steep_slope_warning_deg,
            zherep_threshold=0.5,
        )

        # Merge consecutive edges with the same risk class into GeoJSON segments.
        # [RU] Объединяем подряд идущие рёбра одного типа риска в GeoJSON-сегменты.
        raw_lonlat = [self.rc_to_lonlat(int(r), int(c)) for r, c in zip(r_arr, c_arr, strict=True)]
        seg_features: list[GeoJsonFeature] = []
        cur_kind: str | None = None
        cur_coords: list[list[float]] = []

        for i, seg_kind in enumerate(kinds):
            kind_str = seg_kind.value
            p0 = [round(raw_lonlat[i][0], 6), round(raw_lonlat[i][1], 6)]
            p1 = [round(raw_lonlat[i + 1][0], 6), round(raw_lonlat[i + 1][1], 6)]
            if kind_str != cur_kind:
                if cur_coords and cur_kind is not None:
                    seg_features.append(
                        GeoJsonFeature(
                            properties={"kind": cur_kind},
                            geometry=GeoJsonLineGeometry(coordinates=cur_coords),
                        )
                    )
                cur_kind = kind_str
                cur_coords = [p0, p1]
            else:
                cur_coords.append(p1)
        if cur_coords and cur_kind is not None:
            seg_features.append(
                GeoJsonFeature(
                    properties={"kind": cur_kind},
                    geometry=GeoJsonLineGeometry(coordinates=cur_coords),
                )
            )

        dem = layers.dem
        smooth_coords_3d: list[list[float]] = []
        for r, c in zip(sm_r, sm_c, strict=True):
            lon, lat = self.rc_to_lonlat(int(r), int(c))
            smooth_coords_3d.append([round(lon, 6), round(lat, 6), round(float(dem[int(r), int(c)]), 1)])

        # Compute effective ML arrays along route points only (without allocating full grids).
        # [RU] Эффективные ML-массивы только вдоль точек маршрута (без аллокации полной матрицы).
        trail_road_pts = layers.trail[r_arr, c_arr].astype(np.bool_) | layers.road[r_arr, c_arr].astype(
            np.bool_
        )
        eff_mask_pts = layers.subalpine[r_arr, c_arr].astype(np.bool_) & (~trail_road_pts)
        eff_p_pts = np.where(eff_mask_pts, layers.p_zherep[r_arr, c_arr], 0.0)
        eff_u_pts = np.where(eff_mask_pts, layers.unc_ens[r_arr, c_arr], 0.0)
        raw_clear = layers.clear_obs[r_arr, c_arr]

        # Compact elevation profile (<= 100 points).
        # [RU] Компактный профиль высот (<= 100 точек).
        n_raw = len(r_arr)
        idx_prof = (
            np.arange(n_raw)
            if n_raw <= 100
            else np.unique(np.round(np.linspace(0, n_raw - 1, 100)).astype(int))
        )
        profile = [
            ProfilePoint(
                d_km=round(float(st["dists_km_arr"][i]), 3),
                h_m=round(float(st["elevs_m_arr"][i]), 1),
                on_trail=bool(st["on_trail_arr"][i]),
                p_zherep=round(float(eff_p_pts[i]), 3),
                unc_ens=round(float(eff_u_pts[i]), 3),
            )
            for i in idx_prof
        ]

        t_min = float(st["smooth_time_min"])
        t_lo = t_min * 0.75
        t_hi = t_min * 1.30

        flags = RouteFlags(
            trail_pct=round(float(st["trail_pct"]), 1),
            offtrail_pct=round(max(0.0, 100.0 - float(st["trail_pct"])), 1),
            zherep_p50_m=round(float(seg_summary["zherep_p50_m"]), 0),
            mean_p_zherep=round(float(np.mean(eff_p_pts)), 4),
            max_unc_ens=round(float(np.max(eff_u_pts)), 4),
            high_unc_m=round(float(seg_summary["high_unc_m"]), 0),
            min_clear_obs=float(np.min(raw_clear)),
            low_clear_obs_px=int((raw_clear < warnings_cfg.low_clear_obs_threshold).sum()),
            max_slope_deg=round(float(st["max_slope_deg"]), 1),
            steep_gt25_m=round(float(seg_summary["steep_gt25_m"]), 0),
            water_crossings=int(st["water_crossings"]),
            touches_major_river=bool(np.any(layers.major_river[r_arr, c_arr])),
            touches_protected=bool(np.any(layers.protected[r_arr, c_arr])),
        )

        legs_summary = [
            RouteLegSummary(
                index=leg.index,
                distance_km=round(float(leg.smooth_distance_km), 2),
                time_min=round(float(leg.smooth_cost_s / 60.0), 1),
                time_str=format_duration_hm(float(leg.smooth_cost_s / 60.0)),
                ascent_m=round(float(leg.ascent_m)),
                descent_m=round(float(leg.descent_m)),
                astar_ms=round(float(leg.astar_ms), 1),
                cum_distance_km=round(float(leg.cum_raw_distance_km), 3),
            )
            for leg in plan.legs
        ]

        return SingleRouteResponse(
            mode=mode_lit,
            theta_per_hour=float(plan.theta_per_hour),
            reachable=True,
            data_version=self.data_version,
            distance_km=round(float(st["smooth_distance_km"]), 2),
            time_min=round(t_min, 1),
            time_str=format_duration_hm(t_min),
            time_range_str=f"{format_duration_hm(t_lo)} – {format_duration_hm(t_hi)}",
            ascent_m=round(float(st["ascent_m"])),
            descent_m=round(float(st["descent_m"])),
            astar_ms=round(float(plan.astar_ms), 1),
            expanded_nodes=int(plan.expanded_nodes),
            nodes_raw_smooth=[int(st["n_raw_points"]), int(st["n_smooth_points"])],
            snap_start_m=round(float(plan.snap_start_m), 1),
            snap_goal_m=round(float(plan.snap_goal_m), 1),
            snapped_waypoints=snapped_waypoints,
            snap_distances_m=snap_distances,
            legs=legs_summary,
            flags=flags,
            geojson=GeoJsonFeatureCollection(
                features=[
                    GeoJsonFeature(
                        properties={"kind": "route_smooth", "mode": mode_lit},
                        geometry=GeoJsonLineGeometry(coordinates=smooth_coords_3d),
                    ),
                    *seg_features,
                ]
            ),
            profile=profile,
        )

    def compute_single_route_rc(
        self,
        mode: str | RoutingMode,
        sr: int,
        sc: int,
        gr: int,
        gc: int,
        s_snap_m: float,
        g_snap_m: float,
        theta_per_hour: float = 0.0,
    ) -> SingleRouteResponse | UnreachableRouteResponse:
        """Compute a single route between pre-snapped pixels and build GeoJSON, profile, and flags.

        [RU] Построить одиночный маршрут между уже привязанными пикселями и собрать GeoJSON/профиль/флаги.
        """
        routing_mode = parse_routing_mode(mode)
        plan = self.engine.plan_rc(
            (sr, sc),
            (gr, gc),
            mode=routing_mode,
            theta_per_hour=theta_per_hour,
            already_snapped=True,
            snap_distances_m=(s_snap_m, g_snap_m),
        )
        return self._plan_to_response(plan)

    def compute_waypoints_route_rc(
        self,
        mode: str | RoutingMode,
        points_rc: Sequence[tuple[int, int]],
        snap_distances_m: Sequence[float],
        theta_per_hour: float = 0.0,
    ) -> SingleRouteResponse | UnreachableRouteResponse:
        """Compute a continuous multi-waypoint route across pre-snapped grid cells.

        [RU] Построить непрерывный многоточечный маршрут между уже привязанными ячейками сетки.
        """
        routing_mode = parse_routing_mode(mode)
        plan = self.engine.plan_waypoints_rc(
            points_rc,
            mode=routing_mode,
            theta_per_hour=theta_per_hour,
            already_snapped=True,
            snap_distances_m=snap_distances_m,
        )
        return self._plan_to_response(plan)

    def compute_route(self, req: RouteRequest) -> RouteResponse:
        """Handle a POST /route request (2..15 waypoints; modes: both / ml / esa / tobler).

        [RU] Обработать запрос POST /route (2..15 точек; режимы both / ml / esa / tobler).
        """
        pts = req.resolved_waypoints
        n_pts = len(pts)

        raw_rc: list[tuple[int, int]] = []
        for idx, (lat, lon) in enumerate(pts):
            r0, c0 = self.latlon_to_rc(lat, lon)
            if not self.engine.mapper.in_bounds(r0, c0):
                if n_pts == 2:
                    label = "Point A" if idx == 0 else "Point B"
                    raise OutOfGridError(f"{label} is outside the Chornohora working grid.")
                raise OutOfGridError(f"Point {idx + 1} is outside the Chornohora working grid.")
            raw_rc.append((r0, c0))

        snapped_rc: list[tuple[int, int]] = []
        raw_snap_dists: list[float] = []
        for idx, (r0, c0) in enumerate(raw_rc):
            sn = self.engine.snap_point(r0, c0, max_radius=self.settings.snap_max_radius)
            if sn is None:
                reason = (
                    "Point A or B is too far from passable terrain "
                    "(near cliffs, lakes, or slopes > 35°)."
                    if n_pts == 2
                    else f"Point {idx + 1} is too far from passable terrain "
                    "(near cliffs, lakes, or slopes > 35°)."
                )
                return UnreachableRouteResponse(
                    mode=req.mode,
                    reachable=False,
                    reason=reason,
                    data_version=self.data_version,
                    failed_point_index=idx,
                )
            snapped_rc.append((sn[0], sn[1]))
            raw_snap_dists.append(float(sn[2]))

        snap_dists = [round(d, 1) for d in raw_snap_dists]
        snapped_latlon = [self.rc_to_latlon(r, c) for r, c in snapped_rc]
        snapped_start = snapped_latlon[0]
        snapped_goal = snapped_latlon[-1]

        if req.mode == "both":
            esa_res = self.compute_waypoints_route_rc(RoutingMode.ESA, snapped_rc, raw_snap_dists, 0.0)
            ml_res = self.compute_waypoints_route_rc(
                RoutingMode.ML, snapped_rc, raw_snap_dists, req.theta_per_hour
            )
            comparison: dict[str, float] = {}
            if isinstance(esa_res, SingleRouteResponse) and isinstance(ml_res, SingleRouteResponse):
                comparison = {
                    "delta_dist_km": round(ml_res.distance_km - esa_res.distance_km, 2),
                    "delta_time_min": round(ml_res.time_min - esa_res.time_min, 1),
                    "zherep_avoided_m": round(esa_res.flags.zherep_p50_m - ml_res.flags.zherep_p50_m, 0),
                }
            return BothRoutesResponse(
                mode="both",
                reachable=bool(esa_res.reachable and ml_res.reachable),
                data_version=self.data_version,
                snapped_start=snapped_start,
                snapped_goal=snapped_goal,
                snapped_waypoints=snapped_latlon,
                snap_distances_m=snap_dists,
                esa=esa_res,
                ml=ml_res,
                comparison=comparison,
            )

        single = self.compute_waypoints_route_rc(req.mode, snapped_rc, raw_snap_dists, req.theta_per_hour)
        return single.model_copy(
            update={
                "snapped_start": snapped_start,
                "snapped_goal": snapped_goal,
                "snapped_waypoints": snapped_latlon,
                "snap_distances_m": snap_dists,
            }
        )


def build_gpx_export(req: GpxRequest) -> tuple[str, str]:
    """Build GPX XML and a sanitized filename from coordinates and optional waypoints.

    [RU] Собрать GPX XML и безопасное имя файла из координат и опциональных точек.
    """
    gpx = gpxpy.gpx.GPX()
    gpx.name = req.name
    if req.waypoints:
        for wp in req.waypoints:
            gpx.waypoints.append(
                gpxpy.gpx.GPXWaypoint(
                    latitude=wp.lat,
                    longitude=wp.lon,
                    elevation=wp.ele,
                    name=wp.name,
                )
            )
    trk = gpxpy.gpx.GPXTrack(name=req.name)
    gpx.tracks.append(trk)
    seg = gpxpy.gpx.GPXTrackSegment()
    trk.segments.append(seg)

    for pt in req.coordinates:
        if len(pt) < 2:
            raise InvalidGpxCoordinateError("Each coordinate must be [lon, lat] or [lon, lat, ele]")
        lon, lat = float(pt[0]), float(pt[1])
        ele = float(pt[2]) if len(pt) >= 3 else None
        if not (math.isfinite(lon) and math.isfinite(lat)) or (ele is not None and not math.isfinite(ele)):
            raise InvalidGpxCoordinateError("GPX coordinates must be finite numbers")
        if not (-180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0):
            raise InvalidGpxCoordinateError("GPX coordinate out of WGS84 range")
        seg.points.append(gpxpy.gpx.GPXTrackPoint(latitude=lat, longitude=lon, elevation=ele))

    xml = gpx.to_xml()
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", req.name).strip("_") or "route"
    return xml, safe_name
