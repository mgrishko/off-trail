"""Off-trail routing core (cost model, Numba A*, supercover smoothing, engine facade).

Uses PEP 562 lazy imports for Numba-dependent components (astar_search, RoutingEngine)
so the offline pipeline can import router.cost_model and schemas without Numba JIT init.

[RU]
Ядро маршрутизации Off-Trail (модель стоимости, Numba A*, supercover-сглаживание, фасад).

Использует PEP 562 ленивый импорт для Numba-зависимых компонентов (astar_search, RoutingEngine),
чтобы офлайн-пайплайн мог импортировать router.cost_model / схемы без инициализации Numba JIT.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from router.cost_model import (
    build_graph,
    compute_connected_components,
    compute_impassable_mask,
    compute_resistance,
    compute_w_esa,
    ensure_consistent_components,
    entropic_bernoulli_cost,
    load_config,
    load_layers,
    snap_to_passable,
    tobler_speed_ms,
)
from router.schemas import (
    DIRS,
    EXPECTED_LAYER_KEYS,
    CostConfig,
    RasterLayers,
    RouteLegResult,
    RoutePlanResult,
    RoutingGraph,
    RoutingMode,
    SegmentKind,
)
from router.smoothing import (
    classify_route_segments,
    compute_route_stats,
    compute_zherep_exposure,
    format_duration_hm,
    smooth_route_supercover,
    supercover_ray_cells,
)

if TYPE_CHECKING:
    from router.astar import astar_search
    from router.engine import CoordinateMapper, OutOfGridError, RoutingEngine

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "astar_search": ("router.astar", "astar_search"),
    "CoordinateMapper": ("router.engine", "CoordinateMapper"),
    "OutOfGridError": ("router.engine", "OutOfGridError"),
    "RoutingEngine": ("router.engine", "RoutingEngine"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    import importlib

    module = importlib.import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(_LAZY_EXPORTS.keys()))


__all__ = [
    "DIRS",
    "EXPECTED_LAYER_KEYS",
    "CostConfig",
    "RasterLayers",
    "RoutingGraph",
    "RoutingMode",
    "SegmentKind",
    "RouteLegResult",
    "RoutePlanResult",
    "load_config",
    "load_layers",
    "tobler_speed_ms",
    "entropic_bernoulli_cost",
    "compute_w_esa",
    "compute_impassable_mask",
    "compute_connected_components",
    "ensure_consistent_components",
    "compute_resistance",
    "build_graph",
    "snap_to_passable",
    "astar_search",
    "supercover_ray_cells",
    "smooth_route_supercover",
    "compute_route_stats",
    "compute_zherep_exposure",
    "classify_route_segments",
    "format_duration_hm",
    "CoordinateMapper",
    "OutOfGridError",
    "RoutingEngine",
]
