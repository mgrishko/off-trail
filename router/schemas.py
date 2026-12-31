"""Typed domain contracts and configuration validation for the routing core.

[RU] Типизированные доменные контракты и валидация конфигурации ядра маршрутизации.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, fields
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

DIRS: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (-1, 1),
    (1, -1),
    (1, 1),
)

EXPECTED_LAYER_KEYS: frozenset[str] = frozenset(
    {
        "dem",
        "slope_max",
        "p_zherep",
        "unc_ens",
        "clear_obs",
        "esa_frac",
        "esa_classes",
        "trail",
        "road",
        "water",
        "major_river",
        "lake",
        "cliff",
        "protected",
        "subalpine",
        "component_id",
        "affine",
        "crs",
    }
)

_GRID_2D_FIELDS: tuple[str, ...] = (
    "dem",
    "slope_max",
    "p_zherep",
    "unc_ens",
    "clear_obs",
    "trail",
    "road",
    "water",
    "major_river",
    "lake",
    "cliff",
    "protected",
    "subalpine",
    "component_id",
)

_NO_NAN_FIELDS: tuple[str, ...] = (
    "dem",
    "slope_max",
    "p_zherep",
    "unc_ens",
    "clear_obs",
    "esa_frac",
)


class RoutingMode(StrEnum):
    """Traversal resistance surface computation modes.

    [RU] Режимы расчёта поверхности сопротивления.
    """

    TOBLER = "tobler"
    ESA = "esa"
    ML = "ml"


def parse_routing_mode(mode: str | RoutingMode) -> RoutingMode:
    """Validate and coerce a routing mode string into a RoutingMode enum.

    [RU] Проверить и привести строковый режим маршрутизации к RoutingMode.
    """
    if isinstance(mode, RoutingMode):
        return mode
    try:
        return RoutingMode(mode)
    except ValueError as exc:
        raise ValueError(f"Unsupported routing mode: {mode!r}") from exc


class SegmentKind(StrEnum):
    """Route edge risk category for map visualization and UI warnings.

    [RU] Категория ребра маршрута для визуализации и предупреждений UI.
    """

    TRAIL = "trail"
    ZHEREP = "zherep"
    HIGH_UNC = "high_unc"
    WATER = "water"
    STEEP = "steep"
    OFFTRAIL = "offtrail"


class _FrozenConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ToblerConfig(_FrozenConfig):
    base_speed_kmh: float = Field(gt=0.0)
    slope_decay: float = Field(ge=0.0)
    optimal_slope: float
    max_speed_ms: float = Field(gt=0.0)
    eta_min: float = Field(gt=0.0)

    @property
    def base_speed_ms(self) -> float:
        return self.base_speed_kmh / 3.6


class BarriersConfig(_FrozenConfig):
    max_passable_slope_deg: float = Field(default=35.0, gt=0.0, le=90.0)
    cliff_impassable: bool = True
    lake_impassable: bool = True
    esa_water_impassable: bool = False
    trail_overrides_slope_barrier: bool = True
    road_overrides_slope_barrier: bool = True


class SubalpineConfig(_FrozenConfig):
    min_elevation_m: float = 1200.0


class OsmConfig(_FrozenConfig):
    trail_multiplier: float = Field(default=1.0, gt=0.0)
    road_multiplier: float = Field(default=1.0, gt=0.0)
    trail_overrides_ml: bool = True
    road_overrides_ml: bool = True
    trail_overrides_water_penalty: bool = True
    road_overrides_water_penalty: bool = True
    water_crossing_penalty_s: float = Field(default=60.0, ge=0.0)
    protected_is_warning_only: bool = True
    major_river_is_warning_only: bool = True


class MlZherepConfig(_FrozenConfig):
    w_zherep: float = Field(gt=0.0)
    entropic_risk_theta_per_hour: float = Field(default=0.0, ge=0.0)
    sensitivity_multipliers: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0)


class SmoothingConfig(_FrozenConfig):
    douglas_peucker_epsilon_m: float = Field(default=15.0, ge=0.0)
    max_cost_increase_pct: float = Field(default=2.0, ge=0.0)


class WarningsConfig(_FrozenConfig):
    low_clear_obs_threshold: float = Field(default=3.0, ge=0.0)
    high_uncertainty_threshold: float = Field(default=0.15, ge=0.0)
    steep_slope_warning_deg: float = Field(default=25.0, ge=0.0, le=90.0)


class CostConfig(_FrozenConfig):
    """Validated immutable schema for config/cost_config.yaml.

    [RU] Валидируемая неизменяемая схема config/cost_config.yaml.
    """

    version: str = "v3"
    tobler: ToblerConfig
    barriers: BarriersConfig
    subalpine: SubalpineConfig
    osm: OsmConfig
    esa_weights: dict[int, float]
    ml_zherep: MlZherepConfig
    smoothing: SmoothingConfig
    warnings: WarningsConfig

    @field_validator("esa_weights", mode="before")
    @classmethod
    def _validate_esa_weights(cls, value: Any) -> dict[int, float]:
        if not isinstance(value, Mapping) or len(value) == 0:
            raise ValueError("esa_weights must be a non-empty mapping of ESA class codes to positive weights")
        normalized: dict[int, float] = {}
        for k, v in value.items():
            code = int(k)
            weight = float(v)
            if not math.isfinite(weight) or weight <= 0.0:
                raise ValueError(f"ESA weight for class {code} must be finite and > 0, got {v!r}")
            normalized[code] = weight
        return normalized

    @classmethod
    def from_yaml(cls, path: str | Path) -> CostConfig:
        """Load and validate the cost model YAML configuration.

        [RU] Загрузить и провалидировать YAML-конфигурацию модели стоимости.
        """
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        return cls.model_validate(raw)

    @classmethod
    def ensure(cls, cfg: CostConfig | Mapping[str, Any]) -> CostConfig:
        """Return a CostConfig instance, validating a raw mapping if necessary.

        [RU] Вернуть CostConfig, провалидировав словарь при необходимости.
        """
        if isinstance(cfg, cls):
            return cfg
        return cls.model_validate(cfg)

    def to_dict(self) -> dict[str, Any]:
        """Convert the configuration back into a plain dictionary.

        [RU] Преобразовать конфигурацию обратно в обычный словарь.
        """
        return self.model_dump()

    def with_overrides(
        self,
        *,
        w_zherep: float | None = None,
        theta_per_hour: float | None = None,
        max_passable_slope_deg: float | None = None,
        douglas_peucker_epsilon_m: float | None = None,
        max_cost_increase_pct: float | None = None,
    ) -> CostConfig:
        """Create a config copy with targeted overrides (for sensitivity and Pareto analysis).

        [RU] Создать копию конфига с точечными переопределениями
        (для анализа чувствительности и Парето).
        """
        updates: dict[str, Any] = {}

        ml_updates: dict[str, Any] = {}
        if w_zherep is not None:
            ml_updates["w_zherep"] = w_zherep
        if theta_per_hour is not None:
            ml_updates["entropic_risk_theta_per_hour"] = theta_per_hour
        if ml_updates:
            updates["ml_zherep"] = MlZherepConfig.model_validate({**self.ml_zherep.model_dump(), **ml_updates})

        if max_passable_slope_deg is not None:
            updates["barriers"] = BarriersConfig.model_validate(
                {**self.barriers.model_dump(), "max_passable_slope_deg": max_passable_slope_deg}
            )

        sm_updates: dict[str, Any] = {}
        if douglas_peucker_epsilon_m is not None:
            sm_updates["douglas_peucker_epsilon_m"] = douglas_peucker_epsilon_m
        if max_cost_increase_pct is not None:
            sm_updates["max_cost_increase_pct"] = max_cost_increase_pct
        if sm_updates:
            updates["smoothing"] = SmoothingConfig.model_validate({**self.smoothing.model_dump(), **sm_updates})

        if not updates:
            return self
        return self.model_copy(update=updates)


@dataclass(frozen=True, slots=True)
class RasterLayers:
    """Typed 18-key container for layers_vN.npz raster primitives.

    [RU] Типизированный 18-ключевой контейнер растровых примитивов layers_vN.npz.
    """

    dem: np.ndarray
    slope_max: np.ndarray
    p_zherep: np.ndarray
    unc_ens: np.ndarray
    clear_obs: np.ndarray
    esa_frac: np.ndarray
    esa_classes: np.ndarray
    trail: np.ndarray
    road: np.ndarray
    water: np.ndarray
    major_river: np.ndarray
    lake: np.ndarray
    cliff: np.ndarray
    protected: np.ndarray
    subalpine: np.ndarray
    component_id: np.ndarray
    affine: np.ndarray
    crs: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.dem.shape[0]), int(self.dem.shape[1])

    @property
    def height(self) -> int:
        return int(self.dem.shape[0])

    @property
    def width(self) -> int:
        return int(self.dem.shape[1])

    @property
    def cell_size_m(self) -> float:
        return float(abs(self.affine[0]))

    @property
    def crs_str(self) -> str:
        if self.crs.ndim == 0:
            return str(self.crs.item())
        return str(self.crs)

    def validate(self) -> None:
        """Validate array shapes, absence of NaN values, and valid physical ranges.

        [RU] Проверить формы, отсутствие NaN и допустимые диапазоны слоёв.
        """
        if self.dem.ndim != 2:
            raise ValueError(f"dem must be 2D, got shape {self.dem.shape}")
        expected_shape = self.dem.shape

        for name in _GRID_2D_FIELDS:
            arr = getattr(self, name)
            if arr.shape != expected_shape:
                raise ValueError(f"Layer {name!r} has shape {arr.shape}, expected {expected_shape}")

        expected_esa = (len(self.esa_classes), expected_shape[0], expected_shape[1])
        if self.esa_frac.ndim != 3 or self.esa_frac.shape != expected_esa:
            raise ValueError(f"esa_frac has shape {self.esa_frac.shape}, expected {expected_esa}")

        if self.affine.ndim != 1 or len(self.affine) < 6:
            raise ValueError(f"affine must be 1D with >= 6 elements, got shape {self.affine.shape}")
        if float(abs(self.affine[0])) <= 0.0 or float(abs(self.affine[4])) <= 0.0:
            raise ValueError(f"affine pixel size must be non-zero, got {self.affine[:6]}")

        for name in _NO_NAN_FIELDS:
            arr = getattr(self, name)
            if np.isnan(arr).any():
                raise ValueError(f"NaN values detected in layer {name!r}")

        p_min = float(self.p_zherep.min())
        p_max = float(self.p_zherep.max())
        if p_min < -1e-6 or p_max > 1.0 + 1e-6:
            raise ValueError(f"p_zherep out of [0, 1] range: min={p_min}, max={p_max}")

        unc_min = float(self.unc_ens.min())
        if unc_min < -1e-6:
            raise ValueError(f"unc_ens must be >= 0, got min={unc_min}")

    @classmethod
    def from_dict(cls, data: Mapping[str, np.ndarray], *, validate: bool = True) -> RasterLayers:
        missing = sorted(EXPECTED_LAYER_KEYS - set(data.keys()))
        if missing:
            raise KeyError(f"Missing required raster layer keys: {missing}")
        obj = cls(**{k: data[k] for k in EXPECTED_LAYER_KEYS})
        if validate:
            obj.validate()
        return obj

    @classmethod
    def from_npz(cls, path: str | Path, *, validate: bool = True) -> RasterLayers:
        with np.load(path, allow_pickle=False) as data:
            raw = {k: data[k] for k in data.files}
        return cls.from_dict(raw, validate=validate)

    @classmethod
    def ensure(cls, layers: RasterLayers | Mapping[str, np.ndarray], *, validate: bool = False) -> RasterLayers:
        if isinstance(layers, cls):
            if validate:
                layers.validate()
            return layers
        return cls.from_dict(layers, validate=validate)

    def to_dict(self) -> dict[str, np.ndarray]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def to_npz(self, path: str | Path) -> None:
        np.savez_compressed(path, **self.to_dict())

    def with_updates(self, *, validate: bool = True, **overrides: np.ndarray) -> RasterLayers:
        """Return a copy of layers with replaced arrays (e.g., p_zherep for offline B+ config).

        [RU] Вернуть копию слоёв с подменёнными массивами
        (например, p_zherep для офлайн-конфигурации B+).
        """
        unknown = sorted(set(overrides.keys()) - EXPECTED_LAYER_KEYS)
        if unknown:
            raise KeyError(f"Unknown raster layer keys: {unknown}")
        merged = self.to_dict()
        merged.update(overrides)
        return type(self).from_dict(merged, validate=validate)

    # Backward compatibility with dictionary-style access.
    # [RU] Обратная совместимость со словарным интерфейсом.
    def __getitem__(self, key: str) -> np.ndarray:
        if key not in EXPECTED_LAYER_KEYS:
            raise KeyError(key)
        return getattr(self, key)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in EXPECTED_LAYER_KEYS

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key) if key in EXPECTED_LAYER_KEYS else default

    def keys(self) -> tuple[str, ...]:
        return tuple(f.name for f in fields(self))

    def items(self) -> list[tuple[str, np.ndarray]]:
        return [(f.name, getattr(self, f.name)) for f in fields(self)]

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys())

    def __len__(self) -> int:
        return len(EXPECTED_LAYER_KEYS)


_BASE_GRAPH_KEYS: tuple[str, ...] = (
    "edge_cost",
    "eta",
    "impassable",
    "water_entry_penalty",
    "cell_size_m",
    "eta_min",
    "theta_per_hour",
    "use_entropic",
    "max_speed_ms",
)
_ENTROPIC_GRAPH_KEYS: tuple[str, ...] = ("w_esa", "apply_ml", "w_zherep")


@dataclass(frozen=True, slots=True)
class RoutingGraph:
    """Assembled 8-connected directed graph and cost-model metadata.

    [RU] Собранный 8-связный ориентированный граф и метаданные модели стоимости.
    """

    edge_cost: np.ndarray
    eta: np.ndarray
    impassable: np.ndarray
    water_entry_penalty: np.ndarray
    cell_size_m: float
    eta_min: float
    max_speed_ms: float
    theta_per_hour: float = 0.0
    use_entropic: bool = False
    w_esa: np.ndarray | None = None
    apply_ml: np.ndarray | None = None
    w_zherep: float = 15.0

    def _active_keys(self) -> tuple[str, ...]:
        if self.use_entropic and self.w_esa is not None and self.apply_ml is not None:
            return _BASE_GRAPH_KEYS + _ENTROPIC_GRAPH_KEYS
        return _BASE_GRAPH_KEYS

    def __getitem__(self, key: str) -> Any:
        if key not in self._active_keys():
            raise KeyError(key)
        return getattr(self, key)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self._active_keys()

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key) if key in self._active_keys() else default

    def keys(self) -> tuple[str, ...]:
        return self._active_keys()

    def items(self) -> list[tuple[str, Any]]:
        return [(k, getattr(self, k)) for k in self._active_keys()]

    def __iter__(self) -> Iterator[str]:
        return iter(self._active_keys())

    def __len__(self) -> int:
        return len(self._active_keys())


def _empty_int32() -> np.ndarray:
    return np.empty(0, dtype=np.int32)


@dataclass(frozen=True, slots=True)
class RouteLegResult:
    """Per-leg routing metrics for multi-waypoint routes.

    [RU] Метрики отдельного участка (leg) многоточечного маршрута.
    """

    index: int
    start_rc: tuple[int, int]
    goal_rc: tuple[int, int]
    raw_cost_s: float
    smooth_cost_s: float
    distance_km: float
    smooth_distance_km: float
    ascent_m: float
    descent_m: float
    expanded_nodes: int
    astar_ms: float
    cum_raw_distance_km: float


@dataclass(frozen=True, slots=True)
class RoutePlanResult:
    """Typed route planning result returned by RoutingEngine.

    [RU] Типизированный результат расчёта маршрута движком RoutingEngine.
    """

    mode: RoutingMode
    theta_per_hour: float
    reachable: bool
    reason: str | None = None
    raw_rows: np.ndarray = field(default_factory=_empty_int32)
    raw_cols: np.ndarray = field(default_factory=_empty_int32)
    smooth_rows: np.ndarray = field(default_factory=_empty_int32)
    smooth_cols: np.ndarray = field(default_factory=_empty_int32)
    raw_cost_s: float = math.inf
    smooth_cost_s: float = math.inf
    expanded_nodes: int = 0
    astar_ms: float = 0.0
    snap_start_m: float = 0.0
    snap_goal_m: float = 0.0
    snapped_start_rc: tuple[int, int] | None = None
    snapped_goal_rc: tuple[int, int] | None = None
    stats: dict[str, Any] | None = None
    legs: tuple[RouteLegResult, ...] = ()
    snapped_waypoints_rc: tuple[tuple[int, int], ...] = ()
    snap_distances_m: tuple[float, ...] = ()
    failed_point_index: int | None = None
    failed_leg_index: int | None = None
