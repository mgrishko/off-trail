"""Ядро маршрутизации Off-Trail (модель стоимости, Numba A*, supercover-сглаживание)."""

from router.cost_model import DIRS, build_graph, load_config, load_layers, snap_to_passable
from router.astar import (
    astar_search,
    compute_route_stats,
    smooth_route_supercover,
    supercover_ray_cells,
)

__all__ = [
    "DIRS",
    "load_config",
    "load_layers",
    "build_graph",
    "snap_to_passable",
    "astar_search",
    "supercover_ray_cells",
    "smooth_route_supercover",
    "compute_route_stats",
]
