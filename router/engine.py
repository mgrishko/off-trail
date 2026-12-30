"""High-level routing facade (RoutingEngine) and coordinate mapper (CoordinateMapper).

[RU] Высокоуровневый фасад маршрутизации (RoutingEngine) и координатный маппер (CoordinateMapper).
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping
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
