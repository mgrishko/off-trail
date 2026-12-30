"""Build traversal resistance surfaces and 8-graph directed edges from layers_vN.npz & cost_config.yaml.

[RU] Построение поверхности сопротивления и направленных рёбер 8-графа
из layers_vN.npz и cost_config.yaml.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, overload

import numpy as np
import yaml
from scipy.ndimage import label

from router.schemas import (
    DIRS,
    CostConfig,
    RasterLayers,
    RoutingGraph,
    RoutingMode,
    parse_routing_mode,
)

logger = logging.getLogger(__name__)

STRUCT4: np.ndarray = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8)
_PROB_CLIP_EPS: float = 1e-9


def load_config(path: str | Path) -> dict[str, Any]:
    """Load and validate the cost model YAML configuration, returning a plain dictionary.

    [RU] Загрузить и провалидировать YAML-конфигурацию модели стоимости, вернув словарь.
    """
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    CostConfig.model_validate(raw)
    return raw


def load_layers(path: str | Path) -> dict[str, np.ndarray]:
    """Load raster primitives from layers_vN.npz into a dictionary of NumPy arrays.

    [RU] Загрузить примитивы из layers_vN.npz в словарь numpy-массивов.
    """
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


@overload
def tobler_speed_ms(
    slope: float,
    base_speed_ms: float,
    slope_decay: float,
    optimal_slope: float,
) -> float: ...


@overload
def tobler_speed_ms(
    slope: np.ndarray,
    base_speed_ms: float,
    slope_decay: float,
    optimal_slope: float,
) -> np.ndarray: ...


def tobler_speed_ms(
    slope: np.ndarray | float,
    base_speed_ms: float,
    slope_decay: float,
    optimal_slope: float,
) -> np.ndarray | float:
    """Unified Tobler hiking speed formula v(S) = v_0 * exp(-k * |S - S_opt|) in m/s.

    [RU] Единая формула скорости Тоблера v(S) = v_0 * exp(-k * |S - S_opt|) в м/с.
    """
    if isinstance(slope, np.ndarray):
        return base_speed_ms * np.exp(-slope_decay * np.abs(slope - optimal_slope))
    return base_speed_ms * math.exp(-slope_decay * abs(float(slope) - optimal_slope))


def entropic_bernoulli_cost_from_logs(
    travel_time_s: np.ndarray | float,
    log_1mp: np.ndarray | float,
    log_p: np.ndarray | float,
    w_esa: np.ndarray | float,
    w_zherep: float,
    theta_per_second: float,
) -> np.ndarray | float:
    """Entropic risk measure (via logaddexp) from precomputed log(1 - p) and log(p).

    [RU] Энтропийная мера риска (logaddexp) по предвычисленным log(1-p) и log(p).
    """
    val = np.logaddexp(
        log_1mp + theta_per_second * travel_time_s * w_esa,
        log_p + theta_per_second * travel_time_s * w_zherep,
    ) / theta_per_second
    if isinstance(travel_time_s, np.ndarray) or isinstance(log_p, np.ndarray) or isinstance(w_esa, np.ndarray):
        return val
    return float(val)


def entropic_bernoulli_cost(
    travel_time_s: np.ndarray | float,
    p_zherep: np.ndarray | float,
    w_esa: np.ndarray | float,
    w_zherep: float,
    theta_per_second: float,
) -> np.ndarray | float:
    """Unified Bernoulli entropic risk cost c_v^theta shared by graph construction and supercover.

    [RU] Единая формула энтропийного риска Бернулли c_v^theta для графа и supercover-сглаживания.
    """
    if isinstance(p_zherep, np.ndarray):
        p_clip = np.clip(p_zherep.astype(np.float64), _PROB_CLIP_EPS, 1.0 - _PROB_CLIP_EPS)
        return entropic_bernoulli_cost_from_logs(
            travel_time_s,
            np.log1p(-p_clip),
            np.log(p_clip),
            w_esa,
            w_zherep,
            theta_per_second,
        )
    p_c = min(max(float(p_zherep), _PROB_CLIP_EPS), 1.0 - _PROB_CLIP_EPS)
    return float(
        entropic_bernoulli_cost_from_logs(
            float(travel_time_s),
            math.log1p(-p_c),
            math.log(p_c),
            float(w_esa),
            float(w_zherep),
            float(theta_per_second),
        )
    )


def compute_w_esa(
    layers: RasterLayers | Mapping[str, np.ndarray],
    cfg: CostConfig | Mapping[str, Any],
) -> np.ndarray:
    """Compute the smooth baseline traversal resistance from ESA WorldCover class fractions.

    [RU] Вычислить базовую гладкую стоимость по долям классов ESA WorldCover.
    """
    parsed_cfg = CostConfig.ensure(cfg)
    dem = layers["dem"]
    esa_frac = layers["esa_frac"].astype(np.float64)
    esa_classes = [int(c) for c in layers["esa_classes"]]
    esa_weights_cfg = parsed_cfg.esa_weights
    eta_min = parsed_cfg.tobler.eta_min
    default_w = float(esa_weights_cfg.get(30, 1.6))

    w_esa = np.zeros(dem.shape, dtype=np.float64)
    frac_sum = np.zeros(dem.shape, dtype=np.float64)
    for idx, code in enumerate(esa_classes):
        w = esa_weights_cfg.get(code, default_w)
        f = esa_frac[idx]
        w_esa += f * w
        frac_sum += f

    # If class fractions sum to slightly under 1.0 (edge/mixed cells), pad with default meadow weight.
    # [RU] Если сумма долей чуть меньше 1.0 (краевые/смешанные эффекты),
    # [RU] дополняем лугом по умолчанию.
    rem = np.clip(1.0 - frac_sum, 0.0, 1.0)
    w_esa += rem * default_w
    return np.maximum(w_esa, eta_min)


# Backward-compatibility alias.
# [RU] Псевдоним для обратной совместимости.
_compute_w_esa = compute_w_esa


def compute_impassable_mask(
    layers: RasterLayers | Mapping[str, np.ndarray],
    cfg: CostConfig | Mapping[str, Any],
) -> np.ndarray:
    """Single Source of Truth for computing the boolean mask of hard impassable barriers (inf).

    [RU] Единый источник истины для расчёта булевой маски жёстких барьеров (inf).
    """
    parsed_cfg = CostConfig.ensure(cfg)
    barriers = parsed_cfg.barriers

    slope_max = layers["slope_max"].astype(np.float64)
    trail = layers["trail"].astype(np.bool_)
    road = layers["road"].astype(np.bool_)
    cliff = layers["cliff"].astype(np.bool_)
    lake = layers["lake"].astype(np.bool_)
    esa_frac = layers["esa_frac"].astype(np.float64)
    esa_classes = [int(c) for c in layers["esa_classes"]]

    impassable = np.zeros(slope_max.shape, dtype=np.bool_)
    if barriers.cliff_impassable:
        impassable |= cliff
    if barriers.lake_impassable:
        impassable |= lake

    slope_override = np.zeros(slope_max.shape, dtype=np.bool_)
    if barriers.trail_overrides_slope_barrier:
        slope_override |= trail
    if barriers.road_overrides_slope_barrier:
        slope_override |= road

    if barriers.esa_water_impassable and 80 in esa_classes:
        idx_80 = esa_classes.index(80)
        impassable |= (esa_frac[idx_80] >= 0.5) & (~slope_override)

    impassable |= (slope_max > barriers.max_passable_slope_deg) & (~slope_override)
    return impassable


def compute_connected_components(impassable: np.ndarray) -> tuple[np.ndarray, int]:
    """Compute 4-connected components of passable cells and the ID of the largest component.

    [RU] Вычислить 4-связные компоненты проходимых ячеек и ID крупнейшей компоненты.
    """
    passable = ~np.asarray(impassable, dtype=np.bool_)
    comp4, _ = label(passable, structure=STRUCT4)
    comp4 = comp4.astype(np.int32)
    counts = np.bincount(comp4.ravel())
    if len(counts) <= 1:
        return comp4, 0
    counts[0] = 0
    main_comp = int(np.argmax(counts))
    return comp4, main_comp


def ensure_consistent_components(
    layers: RasterLayers | Mapping[str, np.ndarray],
    cfg: CostConfig | Mapping[str, Any],
) -> tuple[np.ndarray, int, bool]:
    """Verify consistency of precomputed component_id against the current barrier mask.

    If barrier settings in cost_config.yaml changed relative to layers_vN.npz,
    automatically recomputes 4-connected components and emits a warning log.

    [RU]
    Проверить согласованность предрасчитанного component_id с текущей маской барьеров.

    Если барьеры в cost_config.yaml изменились относительно layers_vN.npz,
    автоматически пересчитывает 4-связные компоненты и пишет предупреждение в лог.
    """
    impassable = compute_impassable_mask(layers, cfg)
    comp_id = np.asarray(layers["component_id"], dtype=np.int32)

    if np.array_equal(comp_id > 0, ~impassable):
        counts = np.bincount(comp_id.ravel())
        if len(counts) <= 1:
            return comp_id, 0, False
        counts[0] = 0
        return comp_id, int(np.argmax(counts)), False

    logger.warning(
        "Precomputed component_id disagrees with barrier mask from cost_config.yaml; "
        "recomputing 4-connected components."
    )
    recomputed, main_comp = compute_connected_components(impassable)
    return recomputed, main_comp, True


def compute_resistance(
    layers: RasterLayers | Mapping[str, np.ndarray],
    cfg: CostConfig | Mapping[str, Any],
    mode: str | RoutingMode = RoutingMode.ESA,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the traversal resistance matrix eta(v) and hard-barrier boolean mask.

    [RU] Вычислить матрицу сопротивления eta(v) и булеву маску жёстких барьеров.
    """
    routing_mode = parse_routing_mode(mode)
    parsed_cfg = CostConfig.ensure(cfg)

    dem = layers["dem"].astype(np.float64)
    trail = layers["trail"].astype(np.bool_)
    road = layers["road"].astype(np.bool_)
    subalpine = layers["subalpine"].astype(np.bool_)
    p_zherep = layers["p_zherep"].astype(np.float64)

    eta_min = parsed_cfg.tobler.eta_min
    w_esa = compute_w_esa(layers, parsed_cfg)

    if routing_mode is RoutingMode.TOBLER:
        eta = np.full(dem.shape, eta_min, dtype=np.float64)
    elif routing_mode is RoutingMode.ML:
        w_zherep = parsed_cfg.ml_zherep.w_zherep
        eta_ml = (1.0 - p_zherep) * w_esa + p_zherep * w_zherep
        eta = np.where(subalpine, eta_ml, w_esa)
    else:
        eta = w_esa

    osm_cfg = parsed_cfg.osm
    if routing_mode is not RoutingMode.TOBLER:
        if osm_cfg.trail_overrides_ml:
            eta = np.where(trail, osm_cfg.trail_multiplier, eta)
        if osm_cfg.road_overrides_ml:
            eta = np.where(road, osm_cfg.road_multiplier, eta)
    eta = np.maximum(eta, eta_min)

    impassable = compute_impassable_mask(layers, parsed_cfg)
    return eta, impassable


def build_graph(
    layers: RasterLayers | Mapping[str, np.ndarray],
    cfg: CostConfig | Mapping[str, Any],
    mode: str | RoutingMode = RoutingMode.ESA,
    theta_per_hour: float | None = None,
) -> RoutingGraph:
    """Build 8 directed edge-cost arrays of shape (8, H, W) in seconds (float32).

    For mode='ml' with theta_per_hour > 0, applies the entropic risk measure
    (logaddexp over the Bernoulli P_zherep model).

    [RU]
    Построить 8 направленных массивов стоимости ребра (8, H, W) в секундах (float32).

    При mode='ml' и theta_per_hour > 0 использует энтропийный риск
    (logaddexp по модели Бернулли P_zherep).
    """
    routing_mode = parse_routing_mode(mode)
    parsed_cfg = CostConfig.ensure(cfg)

    if theta_per_hour is None:
        theta_val = parsed_cfg.ml_zherep.entropic_risk_theta_per_hour
    else:
        theta_val = float(theta_per_hour)
    if theta_val < 0.0:
        raise ValueError(f"theta_per_hour must be >= 0, got {theta_val}")

    eta, impassable = compute_resistance(layers, parsed_cfg, mode=routing_mode)
    dem = layers["dem"].astype(np.float64)
    trail = layers["trail"].astype(np.bool_)
    road = layers["road"].astype(np.bool_)
    water = layers["water"].astype(np.bool_)
    subalpine = layers["subalpine"].astype(np.bool_)

    affine = layers["affine"]
    cell_size_m = float(abs(affine[0]))

    tobler_cfg = parsed_cfg.tobler
    base_speed_ms = tobler_cfg.base_speed_ms
    slope_decay = tobler_cfg.slope_decay
    optimal_slope = tobler_cfg.optimal_slope
    eta_min = tobler_cfg.eta_min

    osm_cfg = parsed_cfg.osm
    water_override = np.zeros(dem.shape, dtype=np.bool_)
    if osm_cfg.trail_overrides_water_penalty:
        water_override |= trail
    if osm_cfg.road_overrides_water_penalty:
        water_override |= road
    water_entry_penalty = np.where(water & (~water_override), osm_cfg.water_crossing_penalty_s, 0.0)

    use_entropic = (routing_mode is RoutingMode.ML) and (theta_val > 0.0)
    w_esa: np.ndarray | None = None
    apply_ml: np.ndarray | None = None
    log_p: np.ndarray | None = None
    log_1mp: np.ndarray | None = None
    w_zherep = parsed_cfg.ml_zherep.w_zherep
    theta_s = theta_val / 3600.0

    if use_entropic:
        w_esa = compute_w_esa(layers, parsed_cfg)
        ml_override = np.zeros(dem.shape, dtype=np.bool_)
        if osm_cfg.trail_overrides_ml:
            ml_override |= trail
        if osm_cfg.road_overrides_ml:
            ml_override |= road
        apply_ml = subalpine & (~ml_override)
        p_clip = np.clip(layers["p_zherep"].astype(np.float64), _PROB_CLIP_EPS, 1.0 - _PROB_CLIP_EPS)
        log_p = np.log(p_clip)
        log_1mp = np.log1p(-p_clip)

    h, w = dem.shape
    edge_cost = np.full((8, h, w), np.inf, dtype=np.float32)

    for d_idx, (dr, dc) in enumerate(DIRS):
        r0_src = max(0, -dr)
        r1_src = min(h, h - dr)
        c0_src = max(0, -dc)
        c1_src = min(w, w - dc)

        r0_dst = r0_src + dr
        r1_dst = r1_src + dr
        c0_dst = c0_src + dc
        c1_dst = c1_src + dc

        step_len = cell_size_m * (math.sqrt(2.0) if (dr != 0 and dc != 0) else 1.0)
        dh = dem[r0_dst:r1_dst, c0_dst:c1_dst] - dem[r0_src:r1_src, c0_src:c1_src]
        slope = dh / step_len
        v_ms = tobler_speed_ms(slope, base_speed_ms, slope_decay, optimal_slope)

        if (
            use_entropic
            and w_esa is not None
            and apply_ml is not None
            and log_p is not None
            and log_1mp is not None
        ):
            t_half = 0.5 * step_len / v_ms
            u_risk = entropic_bernoulli_cost_from_logs(
                t_half,
                log_1mp[r0_src:r1_src, c0_src:c1_src],
                log_p[r0_src:r1_src, c0_src:c1_src],
                w_esa[r0_src:r1_src, c0_src:c1_src],
                w_zherep,
                theta_s,
            )
            v_risk = entropic_bernoulli_cost_from_logs(
                t_half,
                log_1mp[r0_dst:r1_dst, c0_dst:c1_dst],
                log_p[r0_dst:r1_dst, c0_dst:c1_dst],
                w_esa[r0_dst:r1_dst, c0_dst:c1_dst],
                w_zherep,
                theta_s,
            )
            u_cost = np.where(
                apply_ml[r0_src:r1_src, c0_src:c1_src], u_risk, eta[r0_src:r1_src, c0_src:c1_src] * t_half
            )
            v_cost = np.where(
                apply_ml[r0_dst:r1_dst, c0_dst:c1_dst], v_risk, eta[r0_dst:r1_dst, c0_dst:c1_dst] * t_half
            )
            cost = u_cost + v_cost + water_entry_penalty[r0_dst:r1_dst, c0_dst:c1_dst]
        else:
            eta_uv = 0.5 * (eta[r0_src:r1_src, c0_src:c1_src] + eta[r0_dst:r1_dst, c0_dst:c1_dst])
            cost = eta_uv * step_len / v_ms + water_entry_penalty[r0_dst:r1_dst, c0_dst:c1_dst]

        invalid = impassable[r0_src:r1_src, c0_src:c1_src] | impassable[r0_dst:r1_dst, c0_dst:c1_dst]
        # Prevent diagonal corner-cutting past an impassable orthogonal neighbor.
        # [RU] Запрет диагонального срезания углов мимо непроходимой ортогональной ячейки.
        if dr != 0 and dc != 0:
            invalid |= impassable[r0_dst:r1_dst, c0_src:c1_src] | impassable[r0_src:r1_src, c0_dst:c1_dst]

        edge_cost[d_idx, r0_src:r1_src, c0_src:c1_src] = np.where(invalid, np.inf, cost).astype(np.float32)

    return RoutingGraph(
        edge_cost=edge_cost,
        eta=eta.astype(np.float32),
        impassable=impassable,
        water_entry_penalty=water_entry_penalty.astype(np.float32),
        cell_size_m=cell_size_m,
        eta_min=eta_min,
        # Small safety margin (+1e-6) compensates for float32 rounding when storing edge costs.
        # [RU] Небольшой запас (+1e-6) компенсирует округление float32 при хранении рёбер.
        max_speed_ms=base_speed_ms * (1.0 + 1e-6),
        theta_per_hour=theta_val,
        use_entropic=use_entropic,
        w_esa=w_esa.astype(np.float32) if (use_entropic and w_esa is not None) else None,
        apply_ml=apply_ml if (use_entropic and apply_ml is not None) else None,
        w_zherep=w_zherep,
    )


def snap_to_passable(
    r: int,
    c: int,
    component_id: np.ndarray,
    target_comp: int | None = None,
    max_radius: int = 15,
    cell_size_m: float = 30.0,
) -> tuple[int, int, float] | None:
    """Snap (r, c) to the nearest passable cell in the target 4-connected component.

    Returns (row, col, dist_m), where dist_m is the Euclidean snapping distance in meters.

    [RU]
    Привязать (r, c) к ближайшей проходимой ячейке целевой 4-связной компоненты.

    Возвращает (row, col, dist_m), где dist_m — евклидово расстояние привязки в метрах.
    """
    h, w = component_id.shape
    if target_comp is None:
        counts = np.bincount(component_id.ravel())
        if len(counts) <= 1:
            return None
        counts[0] = 0
        target_comp = int(np.argmax(counts))
        if counts[target_comp] == 0:
            return None

    if 0 <= r < h and 0 <= c < w and int(component_id[r, c]) == target_comp:
        return int(r), int(c), 0.0

    r0 = max(0, r - max_radius)
    r1 = min(h, r + max_radius + 1)
    c0 = max(0, c - max_radius)
    c1 = min(w, c + max_radius + 1)

    mask = component_id[r0:r1, c0:c1] == target_comp
    if not np.any(mask):
        return None

    rr, cc = np.nonzero(mask)
    rr = rr + r0
    cc = cc + c0
    d2 = (rr - r) ** 2 + (cc - c) ** 2
    idx = int(np.argmin(d2))
    return int(rr[idx]), int(cc[idx]), float(np.sqrt(d2[idx]) * float(cell_size_m))
