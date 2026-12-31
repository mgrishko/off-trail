"""High-level routing facade (RoutingEngine) and coordinate mapper (CoordinateMapper).

[RU] Высокоуровневый фасад маршрутизации (RoutingEngine) и координатный маппер (CoordinateMapper).
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from pyproj import Transformer

from router.astar import astar_search
from router.cost_model import (
    build_graph,
    ensure_consistent_components,
    snap_to_passable,
)
from router.schemas import (
    CostConfig,
    RasterLayers,
    RouteLegResult,
    RoutePlanResult,
    RoutingGraph,
    RoutingMode,
    parse_routing_mode,
)
from router.smoothing import compute_route_stats, smooth_route_supercover

logger = logging.getLogger(__name__)


class OutOfGridError(ValueError):
    """Point coordinates lie outside the working raster grid extent.

    [RU] Координаты точки выходят за границы рабочей растровой сетки.
    """


def _concat_paths(arrays: list[np.ndarray]) -> np.ndarray:
    """Concatenate consecutive leg coordinate arrays without duplicating junction pixels.

    [RU] Склеить массивы координат соседних участков без дублирования стыкового пикселя.
    """
    if not arrays:
        return np.empty(0, dtype=np.int32)
    parts: list[np.ndarray] = [np.asarray(arrays[0], dtype=np.int32)]
    for arr in arrays[1:]:
        part = np.asarray(arr, dtype=np.int32)
        if len(part) > 1:
            parts.append(part[1:])
    return np.concatenate(parts) if len(parts) > 1 else parts[0].copy()


class CoordinateMapper:
    """Coordinate conversion between the UTM pixel grid (row, col) and WGS84 (lat, lon).

    [RU] Преобразование координат между пиксельной сеткой UTM (row, col) и WGS84 (lat, lon).
    """

    def __init__(
        self,
        affine: tuple[float, float, float, float, float, float] | np.ndarray,
        height: int,
        width: int,
        *,
        src_crs: str = "EPSG:32635",
        wgs_crs: str = "EPSG:4326",
    ) -> None:
        self.affine: tuple[float, float, float, float, float, float] = tuple(float(x) for x in affine[:6])  # type: ignore[assignment]
        self.height = int(height)
        self.width = int(width)
        self.cell_size_m = abs(self.affine[0])
        self.src_crs = src_crs
        self.wgs_crs = wgs_crs
        self._to_utm = Transformer.from_crs(wgs_crs, src_crs, always_xy=True)
        self._to_wgs = Transformer.from_crs(src_crs, wgs_crs, always_xy=True)

    def in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.height and 0 <= c < self.width

    def rc_to_lonlat(self, r: int | float, c: int | float) -> tuple[float, float]:
        x = self.affine[2] + (float(c) + 0.5) * self.affine[0]
        y = self.affine[5] + (float(r) + 0.5) * self.affine[4]
        lon, lat = self._to_wgs.transform(x, y)
        return float(lon), float(lat)

    def rc_to_latlon(self, r: int | float, c: int | float, *, precision: int = 6) -> list[float]:
        lon, lat = self.rc_to_lonlat(r, c)
        return [round(lat, precision), round(lon, precision)]

    def latlon_to_rc(self, lat: float, lon: float) -> tuple[int, int]:
        x, y = self._to_utm.transform(float(lon), float(lat))
        c = int(math.floor((x - self.affine[2]) / self.affine[0]))
        r = int(math.floor((y - self.affine[5]) / self.affine[4]))
        return r, c

    def bbox_4326(self, *, precision: int = 6) -> list[list[float]]:
        """Bounding box [[south, west], [north, east]] computed from all 4 UTM grid corners.

        [RU] Охватывающий прямоугольник [[south, west], [north, east]] по всем 4 углам UTM-сетки.
        """
        x_min = self.affine[2]
        y_max = self.affine[5]
        x_max = x_min + self.width * self.affine[0]
        y_min = y_max + self.height * self.affine[4]
        corners_utm = [
            (x_min, y_min),
            (x_min, y_max),
            (x_max, y_min),
            (x_max, y_max),
        ]
        lons: list[float] = []
        lats: list[float] = []
        for x, y in corners_utm:
            lon, lat = self._to_wgs.transform(x, y)
            lons.append(float(lon))
            lats.append(float(lat))
        return [
            [round(min(lats), precision), round(min(lons), precision)],
            [round(max(lats), precision), round(max(lons), precision)],
        ]


class RoutingEngine:
    """Routing core facade: cost graphs, connectivity, snapping, Numba A*, and supercover smoothing.

    [RU] Фасад ядра маршрутизации: графы, связность, привязка, Numba A* и supercover-сглаживание.
    """

    def __init__(
        self,
        layers: RasterLayers | Mapping[str, np.ndarray],
        cfg: CostConfig | Mapping[str, Any],
        *,
        warmup_jit: bool = False,
        theta_cache_maxsize: int = 2,
    ) -> None:
        self.cfg: CostConfig = CostConfig.ensure(cfg)
        self.layers: RasterLayers = RasterLayers.ensure(layers, validate=True)

        self.component_id, self.main_comp, self.components_recomputed = ensure_consistent_components(
            self.layers, self.cfg
        )
        if self.components_recomputed:
            self.layers = self.layers.with_updates(component_id=self.component_id)

        self.mapper = CoordinateMapper(
            self.layers.affine,
            self.layers.height,
            self.layers.width,
            src_crs=self.layers.crs_str,
        )

        self.graphs: dict[RoutingMode, RoutingGraph] = {
            mode: build_graph(self.layers, self.cfg, mode=mode, theta_per_hour=0.0)
            for mode in (RoutingMode.TOBLER, RoutingMode.ESA, RoutingMode.ML)
        }

        self._theta_cache_maxsize = max(0, int(theta_cache_maxsize))
        self._theta_cache: OrderedDict[float, RoutingGraph] = OrderedDict()
        self._theta_lock = threading.Lock()

        if warmup_jit:
            self.warmup()

    @classmethod
    def from_files(
        cls,
        layers_path: str | Path,
        config_path: str | Path,
        *,
        warmup_jit: bool = True,
        theta_cache_maxsize: int = 2,
    ) -> RoutingEngine:
        layers = RasterLayers.from_npz(layers_path, validate=True)
        cfg = CostConfig.from_yaml(config_path)
        return cls(
            layers,
            cfg,
            warmup_jit=warmup_jit,
            theta_cache_maxsize=theta_cache_maxsize,
        )

    def warmup(self) -> None:
        """Warm up Numba JIT on a short passable cell pair inside the main component.

        [RU] Прогреть Numba JIT на короткой проходимой паре внутри основной компоненты.
        """
        if self.main_comp == 0:
            raise RuntimeError("No passable cells found in layers artifact")

        g_ml = self.graphs[RoutingMode.ML]
        h, w = self.layers.shape
        s_w = (
            snap_to_passable(295, 469, self.component_id, self.main_comp, cell_size_m=self.layers.cell_size_m)
            if (0 <= 295 < h and 0 <= 469 < w)
            else None
        )
        g_w = (
            snap_to_passable(298, 472, self.component_id, self.main_comp, cell_size_m=self.layers.cell_size_m)
            if (0 <= 298 < h and 0 <= 472 < w)
            else None
        )
        if s_w is None or g_w is None:
            comp_cells = np.argwhere(self.component_id == self.main_comp)
            if len(comp_cells) == 0:
                raise RuntimeError("No passable cells found in layers artifact")
            p_start = comp_cells[0]
            p_goal = comp_cells[min(len(comp_cells) - 1, 1)]
            s_w = (int(p_start[0]), int(p_start[1]), 0.0)
            g_w = (int(p_goal[0]), int(p_goal[1]), 0.0)

        astar_search(
            g_ml.edge_cost,
            s_w[0],
            s_w[1],
            g_w[0],
            g_w[1],
            g_ml.cell_size_m,
            g_ml.eta_min,
            g_ml.max_speed_ms,
        )

    def get_graph(self, mode: str | RoutingMode, theta_per_hour: float = 0.0) -> RoutingGraph:
        """Return a prebuilt base graph or an LRU-cached entropic graph for theta > 0.

        [RU] Вернуть предсобранный базовый граф или кэшированный энтропийный граф для theta > 0.
        """
        routing_mode = parse_routing_mode(mode)
        theta_val = float(theta_per_hour)
        if theta_val < 0.0:
            raise ValueError(f"theta_per_hour must be >= 0, got {theta_val}")

        if routing_mode is not RoutingMode.ML or theta_val == 0.0:
            return self.graphs[routing_mode]

        key = round(theta_val, 2)
        if self._theta_cache_maxsize == 0:
            return build_graph(self.layers, self.cfg, mode=RoutingMode.ML, theta_per_hour=key)

        with self._theta_lock:
            cached = self._theta_cache.get(key)
            if cached is not None:
                self._theta_cache.move_to_end(key)
                return cached

            graph = build_graph(self.layers, self.cfg, mode=RoutingMode.ML, theta_per_hour=key)
            self._theta_cache[key] = graph
            if len(self._theta_cache) > self._theta_cache_maxsize:
                self._theta_cache.popitem(last=False)
            return graph

    def snap_point(self, r: int, c: int, *, max_radius: int = 20) -> tuple[int, int, float] | None:
        return snap_to_passable(
            r,
            c,
            self.component_id,
            self.main_comp,
            max_radius=max_radius,
            cell_size_m=self.layers.cell_size_m,
        )

    def plan_rc(
        self,
        start_rc: tuple[int, int],
        goal_rc: tuple[int, int],
        *,
        mode: str | RoutingMode = RoutingMode.ML,
        theta_per_hour: float = 0.0,
        snap_radius: int = 20,
        already_snapped: bool = False,
        snap_distances_m: tuple[float, float] = (0.0, 0.0),
    ) -> RoutePlanResult:
        """Plan and smooth a route between pixel coordinates (row, col).

        [RU] Построить и сгладить маршрут между пиксельными координатами (row, col).
        """
        routing_mode = parse_routing_mode(mode)
        sr0, sc0 = int(start_rc[0]), int(start_rc[1])
        gr0, gc0 = int(goal_rc[0]), int(goal_rc[1])

        if not self.mapper.in_bounds(sr0, sc0):
            raise OutOfGridError(f"Start cell {(sr0, sc0)} is outside grid {self.layers.shape}")
        if not self.mapper.in_bounds(gr0, gc0):
            raise OutOfGridError(f"Goal cell {(gr0, gc0)} is outside grid {self.layers.shape}")

        if already_snapped:
            sr, sc = sr0, sc0
            gr, gc = gr0, gc0
            s_snap_m, g_snap_m = float(snap_distances_m[0]), float(snap_distances_m[1])
        else:
            s_sn = self.snap_point(sr0, sc0, max_radius=snap_radius)
            g_sn = self.snap_point(gr0, gc0, max_radius=snap_radius)
            if s_sn is None or g_sn is None:
                return RoutePlanResult(
                    mode=routing_mode,
                    theta_per_hour=float(theta_per_hour),
                    reachable=False,
                    reason=(
                        "Point A or B is too far from passable terrain "
                        "(near cliffs, lakes, or slopes > 35°)."
                    ),
                )
            sr, sc, s_snap_m = s_sn
            gr, gc, g_snap_m = g_sn

        # O(1) connected-component reachability check.
        # [RU] O(1) проверка связности.
        cid_s = int(self.component_id[sr, sc])
        cid_g = int(self.component_id[gr, gc])
        if cid_s != cid_g or cid_s == 0:
            return RoutePlanResult(
                mode=routing_mode,
                theta_per_hour=float(theta_per_hour),
                reachable=False,
                reason=(
                    "Points lie in disconnected passable regions of the map "
                    "(separated by cliffs, lakes, or slopes > 35°)."
                ),
                snap_start_m=float(s_snap_m),
                snap_goal_m=float(g_snap_m),
                snapped_start_rc=(sr, sc),
                snapped_goal_rc=(gr, gc),
            )

        graph = self.get_graph(routing_mode, theta_per_hour=theta_per_hour)
        t0 = time.perf_counter()
        raw_cost_s, raw_rows, raw_cols, expanded = astar_search(
            graph.edge_cost,
            sr,
            sc,
            gr,
            gc,
            graph.cell_size_m,
            graph.eta_min,
            graph.max_speed_ms,
        )
        astar_ms = (time.perf_counter() - t0) * 1000.0

        if not np.isfinite(raw_cost_s) or len(raw_rows) == 0:
            return RoutePlanResult(
                mode=routing_mode,
                theta_per_hour=float(theta_per_hour),
                reachable=False,
                reason="Path not found.",
                astar_ms=astar_ms,
                expanded_nodes=expanded,
                snap_start_m=float(s_snap_m),
                snap_goal_m=float(g_snap_m),
                snapped_start_rc=(sr, sc),
                snapped_goal_rc=(gr, gc),
            )

        sm_rows, sm_cols, sm_cost_s = smooth_route_supercover(
            raw_rows, raw_cols, graph.edge_cost, self.layers, graph, self.cfg
        )
        stats = compute_route_stats(
            raw_rows,
            raw_cols,
            sm_rows,
            sm_cols,
            raw_cost_s,
            sm_cost_s,
            self.layers,
            self.layers.cell_size_m,
        )
        leg = RouteLegResult(
            index=0,
            start_rc=(sr, sc),
            goal_rc=(gr, gc),
            raw_cost_s=float(raw_cost_s),
            smooth_cost_s=float(sm_cost_s),
            distance_km=float(stats["distance_km"]),
            smooth_distance_km=float(stats["smooth_distance_km"]),
            ascent_m=float(stats["ascent_m"]),
            descent_m=float(stats["descent_m"]),
            expanded_nodes=int(expanded),
            astar_ms=float(astar_ms),
            cum_raw_distance_km=float(stats["distance_km"]),
        )
        return RoutePlanResult(
            mode=routing_mode,
            theta_per_hour=float(theta_per_hour),
            reachable=True,
            raw_rows=raw_rows,
            raw_cols=raw_cols,
            smooth_rows=sm_rows,
            smooth_cols=sm_cols,
            raw_cost_s=raw_cost_s,
            smooth_cost_s=sm_cost_s,
            expanded_nodes=expanded,
            astar_ms=astar_ms,
            snap_start_m=float(s_snap_m),
            snap_goal_m=float(g_snap_m),
            snapped_start_rc=(sr, sc),
            snapped_goal_rc=(gr, gc),
            stats=stats,
            legs=(leg,),
            snapped_waypoints_rc=((sr, sc), (gr, gc)),
            snap_distances_m=(float(s_snap_m), float(g_snap_m)),
        )

    def plan_waypoints_rc(
        self,
        points_rc: Sequence[tuple[int, int]],
        *,
        mode: str | RoutingMode = RoutingMode.ML,
        theta_per_hour: float = 0.0,
        snap_radius: int = 20,
        already_snapped: bool = False,
        snap_distances_m: Sequence[float] | None = None,
    ) -> RoutePlanResult:
        """Plan and smooth a continuous route passing through an ordered sequence of grid cells.

        [RU] Построить и сгладить непрерывный маршрут через упорядоченную последовательность ячеек.
        """
        routing_mode = parse_routing_mode(mode)
        n_pts = len(points_rc)
        if n_pts < 2:
            raise ValueError("At least 2 waypoints are required.")

        raw_pts: list[tuple[int, int]] = []
        for idx, pt in enumerate(points_rc):
            r0, c0 = int(pt[0]), int(pt[1])
            if not self.mapper.in_bounds(r0, c0):
                raise OutOfGridError(
                    f"Waypoint {idx + 1} cell {(r0, c0)} is outside grid {self.layers.shape}"
                )
            raw_pts.append((r0, c0))

        if already_snapped:
            snapped_rc = tuple(raw_pts)
            if snap_distances_m is None:
                snaps = (0.0,) * n_pts
            else:
                if len(snap_distances_m) != n_pts:
                    raise ValueError(
                        f"snap_distances_m length ({len(snap_distances_m)}) must match points_rc ({n_pts})"
                    )
                snaps = tuple(float(d) for d in snap_distances_m)
        else:
            snapped_list: list[tuple[int, int]] = []
            snap_list: list[float] = []
            for idx, (r0, c0) in enumerate(raw_pts):
                sn = self.snap_point(r0, c0, max_radius=snap_radius)
                if sn is None:
                    reason = (
                        "Point A or B is too far from passable terrain "
                        "(near cliffs, lakes, or slopes > 35°)."
                        if n_pts == 2
                        else f"Point {idx + 1} is too far from passable terrain "
                        "(near cliffs, lakes, or slopes > 35°)."
                    )
                    return RoutePlanResult(
                        mode=routing_mode,
                        theta_per_hour=float(theta_per_hour),
                        reachable=False,
                        reason=reason,
                        failed_point_index=idx,
                    )
                snapped_list.append((sn[0], sn[1]))
                snap_list.append(float(sn[2]))
            snapped_rc = tuple(snapped_list)
            snaps = tuple(snap_list)

        # Upfront O(1) connected-component check across all waypoints before running A*.
        # [RU] Предварительная O(1) проверка связности всех точек до запуска A*.
        cid0 = int(self.component_id[snapped_rc[0][0], snapped_rc[0][1]])
        if cid0 == 0:
            return RoutePlanResult(
                mode=routing_mode,
                theta_per_hour=float(theta_per_hour),
                reachable=False,
                reason=(
                    "Points lie in disconnected passable regions of the map "
                    "(separated by cliffs, lakes, or slopes > 35°)."
                ),
                snap_start_m=snaps[0],
                snap_goal_m=snaps[-1],
                snapped_start_rc=snapped_rc[0],
                snapped_goal_rc=snapped_rc[-1],
                snapped_waypoints_rc=snapped_rc,
                snap_distances_m=snaps,
                failed_point_index=0,
                failed_leg_index=0,
            )

        for idx in range(1, n_pts):
            cid_i = int(self.component_id[snapped_rc[idx][0], snapped_rc[idx][1]])
            if cid_i != cid0:
                reason = (
                    "Points lie in disconnected passable regions of the map "
                    "(separated by cliffs, lakes, or slopes > 35°)."
                    if n_pts == 2
                    else f"Leg {idx} -> {idx + 1}: points lie in disconnected passable regions "
                    "of the map (separated by cliffs, lakes, or slopes > 35°)."
                )
                return RoutePlanResult(
                    mode=routing_mode,
                    theta_per_hour=float(theta_per_hour),
                    reachable=False,
                    reason=reason,
                    snap_start_m=snaps[0],
                    snap_goal_m=snaps[-1],
                    snapped_start_rc=snapped_rc[0],
                    snapped_goal_rc=snapped_rc[-1],
                    snapped_waypoints_rc=snapped_rc,
                    snap_distances_m=snaps,
                    failed_point_index=idx,
                    failed_leg_index=idx - 1,
                )

        if n_pts == 2:
            return self.plan_rc(
                snapped_rc[0],
                snapped_rc[1],
                mode=routing_mode,
                theta_per_hour=theta_per_hour,
                already_snapped=True,
                snap_distances_m=(snaps[0], snaps[1]),
            )

        leg_plans: list[RoutePlanResult] = []
        raw_r_parts: list[np.ndarray] = []
        raw_c_parts: list[np.ndarray] = []
        sm_r_parts: list[np.ndarray] = []
        sm_c_parts: list[np.ndarray] = []
        junction_raw_indices: list[int] = []
        current_raw_len = 0
        total_astar_ms = 0.0
        total_expanded = 0

        for leg_idx in range(n_pts - 1):
            p0 = snapped_rc[leg_idx]
            p1 = snapped_rc[leg_idx + 1]
            lp = self.plan_rc(
                p0,
                p1,
                mode=routing_mode,
                theta_per_hour=theta_per_hour,
                already_snapped=True,
                snap_distances_m=(snaps[leg_idx], snaps[leg_idx + 1]),
            )
            total_astar_ms += float(lp.astar_ms)
            total_expanded += int(lp.expanded_nodes)
            if not lp.reachable or lp.stats is None:
                return RoutePlanResult(
                    mode=routing_mode,
                    theta_per_hour=float(theta_per_hour),
                    reachable=False,
                    reason=lp.reason or f"Leg {leg_idx + 1} -> {leg_idx + 2}: path not found.",
                    astar_ms=total_astar_ms,
                    expanded_nodes=total_expanded,
                    snap_start_m=snaps[0],
                    snap_goal_m=snaps[-1],
                    snapped_start_rc=snapped_rc[0],
                    snapped_goal_rc=snapped_rc[-1],
                    snapped_waypoints_rc=snapped_rc,
                    snap_distances_m=snaps,
                    failed_point_index=leg_idx + 1,
                    failed_leg_index=leg_idx,
                )

            leg_plans.append(lp)
            raw_r_parts.append(lp.raw_rows)
            raw_c_parts.append(lp.raw_cols)
            sm_r_parts.append(lp.smooth_rows)
            sm_c_parts.append(lp.smooth_cols)

            if leg_idx == 0:
                current_raw_len = len(lp.raw_rows)
            elif len(lp.raw_rows) > 1:
                current_raw_len += len(lp.raw_rows) - 1
            junction_raw_indices.append(max(0, current_raw_len - 1))

        merged_raw_r = _concat_paths(raw_r_parts)
        merged_raw_c = _concat_paths(raw_c_parts)
        merged_sm_r = _concat_paths(sm_r_parts)
        merged_sm_c = _concat_paths(sm_c_parts)
        total_raw_cost = float(sum(lp.raw_cost_s for lp in leg_plans))
        total_sm_cost = float(sum(lp.smooth_cost_s for lp in leg_plans))

        stats = compute_route_stats(
            merged_raw_r,
            merged_raw_c,
            merged_sm_r,
            merged_sm_c,
            total_raw_cost,
            total_sm_cost,
            self.layers,
            self.layers.cell_size_m,
        )

        dists_km_arr = stats["dists_km_arr"]
        legs: list[RouteLegResult] = []
        for leg_idx, (lp, j_idx) in enumerate(zip(leg_plans, junction_raw_indices, strict=True)):
            assert lp.stats is not None
            cum_km = float(dists_km_arr[j_idx]) if len(dists_km_arr) > 0 else 0.0
            legs.append(
                RouteLegResult(
                    index=leg_idx,
                    start_rc=snapped_rc[leg_idx],
                    goal_rc=snapped_rc[leg_idx + 1],
                    raw_cost_s=float(lp.raw_cost_s),
                    smooth_cost_s=float(lp.smooth_cost_s),
                    distance_km=float(lp.stats["distance_km"]),
                    smooth_distance_km=float(lp.stats["smooth_distance_km"]),
                    ascent_m=float(lp.stats["ascent_m"]),
                    descent_m=float(lp.stats["descent_m"]),
                    expanded_nodes=int(lp.expanded_nodes),
                    astar_ms=float(lp.astar_ms),
                    cum_raw_distance_km=cum_km,
                )
            )

        return RoutePlanResult(
            mode=routing_mode,
            theta_per_hour=float(theta_per_hour),
            reachable=True,
            raw_rows=merged_raw_r,
            raw_cols=merged_raw_c,
            smooth_rows=merged_sm_r,
            smooth_cols=merged_sm_c,
            raw_cost_s=total_raw_cost,
            smooth_cost_s=total_sm_cost,
            expanded_nodes=total_expanded,
            astar_ms=total_astar_ms,
            snap_start_m=snaps[0],
            snap_goal_m=snaps[-1],
            snapped_start_rc=snapped_rc[0],
            snapped_goal_rc=snapped_rc[-1],
            stats=stats,
            legs=tuple(legs),
            snapped_waypoints_rc=snapped_rc,
            snap_distances_m=snaps,
        )

    def plan_waypoints_latlon(
        self,
        waypoints_latlon: Sequence[tuple[float, float]],
        *,
        mode: str | RoutingMode = RoutingMode.ML,
        theta_per_hour: float = 0.0,
        snap_radius: int = 20,
    ) -> RoutePlanResult:
        """Plan a continuous route through an ordered sequence of WGS84 (lat, lon) coordinates.

        [RU] Построить непрерывный маршрут через упорядоченную последовательность координат WGS84 (lat, lon).
        """
        n_pts = len(waypoints_latlon)
        if n_pts < 2:
            raise ValueError("At least 2 waypoints are required.")

        pts_rc: list[tuple[int, int]] = []
        for idx, (lat, lon) in enumerate(waypoints_latlon):
            r0, c0 = self.mapper.latlon_to_rc(lat, lon)
            if not self.mapper.in_bounds(r0, c0):
                if n_pts == 2:
                    label = "Point A" if idx == 0 else "Point B"
                    raise OutOfGridError(f"{label} is outside the Chornohora working grid.")
                raise OutOfGridError(f"Point {idx + 1} is outside the Chornohora working grid.")
            pts_rc.append((r0, c0))

        return self.plan_waypoints_rc(
            pts_rc,
            mode=mode,
            theta_per_hour=theta_per_hour,
            snap_radius=snap_radius,
        )

    def plan_latlon(
        self,
        start_latlon: tuple[float, float],
        goal_latlon: tuple[float, float],
        *,
        mode: str | RoutingMode = RoutingMode.ML,
        theta_per_hour: float = 0.0,
        snap_radius: int = 20,
    ) -> RoutePlanResult:
        """Plan a route between WGS84 (lat, lon) coordinates.

        [RU] Построить маршрут между координатами WGS84 (lat, lon).
        """
        sr0, sc0 = self.mapper.latlon_to_rc(start_latlon[0], start_latlon[1])
        gr0, gc0 = self.mapper.latlon_to_rc(goal_latlon[0], goal_latlon[1])
        if not self.mapper.in_bounds(sr0, sc0):
            raise OutOfGridError("Point A is outside the Chornohora working grid.")
        if not self.mapper.in_bounds(gr0, gc0):
            raise OutOfGridError("Point B is outside the Chornohora working grid.")
        return self.plan_rc(
            (sr0, sc0),
            (gr0, gc0),
            mode=mode,
            theta_per_hour=theta_per_hour,
            snap_radius=snap_radius,
        )
