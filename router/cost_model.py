"""Построение поверхности сопротивления и направленных рёбер 8-графа из layers_vN.npz и cost_config.yaml."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import yaml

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


def load_config(path: str | Path) -> dict:
    """Загрузить YAML-конфигурацию модели стоимости."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_layers(path: str | Path) -> dict[str, np.ndarray]:
    """Загрузить примитивы из layers_vN.npz в словарь numpy-массивов."""
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def _compute_w_esa(layers: dict[str, np.ndarray], cfg: dict) -> np.ndarray:
    """Вычислить базовую гладкую стоимость по долям классов ESA WorldCover."""
    dem = layers["dem"]
    esa_frac = layers["esa_frac"].astype(np.float64)
    esa_classes = [int(c) for c in layers["esa_classes"]]
    esa_weights_cfg = {int(k): float(v) for k, v in cfg["esa_weights"].items()}
    eta_min = float(cfg["tobler"]["eta_min"])
    default_w = float(esa_weights_cfg.get(30, 1.6))

    w_esa = np.zeros(dem.shape, dtype=np.float64)
    frac_sum = np.zeros(dem.shape, dtype=np.float64)
    for idx, code in enumerate(esa_classes):
        w = esa_weights_cfg.get(code, default_w)
        f = esa_frac[idx]
        w_esa += f * w
        frac_sum += f

    # Если сумма долей чуть меньше 1.0 (краевые/смешанные эффекты), дополняем лугом по умолчанию
    rem = np.clip(1.0 - frac_sum, 0.0, 1.0)
    w_esa += rem * default_w
    return np.maximum(w_esa, eta_min)


def compute_resistance(
    layers: dict[str, np.ndarray],
    cfg: dict,
    mode: str = "esa",
) -> tuple[np.ndarray, np.ndarray]:
    """Вычислить матрицу сопротивления eta(v) и булеву маску жёстких барьеров."""
    if mode not in ("tobler", "esa", "ml"):
        raise ValueError(f"Unsupported routing mode: {mode!r}")

    dem = layers["dem"].astype(np.float64)
    slope_max = layers["slope_max"].astype(np.float64)
    esa_frac = layers["esa_frac"].astype(np.float64)
    esa_classes = [int(c) for c in layers["esa_classes"]]

    trail = layers["trail"].astype(np.bool_)
    road = layers["road"].astype(np.bool_)
    cliff = layers["cliff"].astype(np.bool_)
    lake = layers["lake"].astype(np.bool_)
    subalpine = layers["subalpine"].astype(np.bool_)
    p_zherep = layers["p_zherep"].astype(np.float64)

    eta_min = float(cfg["tobler"]["eta_min"])
    w_esa = _compute_w_esa(layers, cfg)

    if mode == "tobler":
        eta = np.full(dem.shape, eta_min, dtype=np.float64)
    elif mode == "ml":
        w_zherep = float(cfg["ml_zherep"]["w_zherep"])
        eta_ml = (1.0 - p_zherep) * w_esa + p_zherep * w_zherep
        eta = np.where(subalpine, eta_ml, w_esa)
    else:
        eta = w_esa

    osm_cfg = cfg["osm"]
    if mode != "tobler":
        if osm_cfg.get("trail_overrides_ml", True):
            eta = np.where(trail, float(osm_cfg.get("trail_multiplier", 1.0)), eta)
        if osm_cfg.get("road_overrides_ml", True):
            eta = np.where(road, float(osm_cfg.get("road_multiplier", 1.0)), eta)
    eta = np.maximum(eta, eta_min)

    barriers = cfg["barriers"]
    impassable = np.zeros(dem.shape, dtype=np.bool_)
    if barriers.get("cliff_impassable", True):
        impassable |= cliff
    if barriers.get("lake_impassable", True):
        impassable |= lake

    slope_override = np.zeros(dem.shape, dtype=np.bool_)
    if barriers.get("trail_overrides_slope_barrier", True):
        slope_override |= trail
    if barriers.get("road_overrides_slope_barrier", True):
        slope_override |= road

    if barriers.get("esa_water_impassable", False) and 80 in esa_classes:
        idx_80 = esa_classes.index(80)
        impassable |= (esa_frac[idx_80] >= 0.5) & (~slope_override)

    max_slope = float(barriers.get("max_passable_slope_deg", 35.0))
    impassable |= (slope_max > max_slope) & (~slope_override)

    return eta, impassable


def build_graph(
    layers: dict[str, np.ndarray],
    cfg: dict,
    mode: str = "esa",
    theta_per_hour: float | None = None,
) -> dict[str, np.ndarray | float]:
    """Построить 8 направленных массивов стоимости ребра (8, H, W) в секундах (float32).

    При mode='ml' и theta_per_hour > 0 использует энтропийный риск (logaddexp по модели Бернулли P_zherep).
    """
    if theta_per_hour is None:
        theta_per_hour = float(cfg.get("ml_zherep", {}).get("entropic_risk_theta_per_hour", 0.0))
    else:
        theta_per_hour = float(theta_per_hour)
    if theta_per_hour < 0.0:
        raise ValueError(f"theta_per_hour must be >= 0, got {theta_per_hour}")

    eta, impassable = compute_resistance(layers, cfg, mode=mode)
    dem = layers["dem"].astype(np.float64)
    trail = layers["trail"].astype(np.bool_)
    road = layers["road"].astype(np.bool_)
    water = layers["water"].astype(np.bool_)
    subalpine = layers["subalpine"].astype(np.bool_)

    affine = layers["affine"]
    cell_size_m = float(abs(affine[0]))

    tobler_cfg = cfg["tobler"]
    base_speed_ms = float(tobler_cfg["base_speed_kmh"]) / 3.6
    slope_decay = float(tobler_cfg["slope_decay"])
    optimal_slope = float(tobler_cfg["optimal_slope"])
    eta_min = float(tobler_cfg["eta_min"])

    osm_cfg = cfg["osm"]
    water_penalty_s = float(osm_cfg.get("water_crossing_penalty_s", 60.0))
    water_override = np.zeros(dem.shape, dtype=np.bool_)
    if osm_cfg.get("trail_overrides_water_penalty", True):
        water_override |= trail
    if osm_cfg.get("road_overrides_water_penalty", True):
        water_override |= road
    water_entry_penalty = np.where(water & (~water_override), water_penalty_s, 0.0)

    use_entropic = (mode == "ml") and (theta_per_hour > 0.0)
    w_esa = None
    apply_ml = None
    w_zherep = float(cfg["ml_zherep"]["w_zherep"])
    if use_entropic:
        theta_s = theta_per_hour / 3600.0
        w_esa = _compute_w_esa(layers, cfg)

        ml_override = np.zeros(dem.shape, dtype=np.bool_)
        if osm_cfg.get("trail_overrides_ml", True):
            ml_override |= trail
        if osm_cfg.get("road_overrides_ml", True):
            ml_override |= road
        apply_ml = subalpine & (~ml_override)
        p_clip = np.clip(layers["p_zherep"].astype(np.float64), 1e-9, 1.0 - 1e-9)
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

        step_len = cell_size_m * (np.sqrt(2.0) if (dr != 0 and dc != 0) else 1.0)
        dh = dem[r0_dst:r1_dst, c0_dst:c1_dst] - dem[r0_src:r1_src, c0_src:c1_src]
        slope = dh / step_len
        v_ms = base_speed_ms * np.exp(-slope_decay * np.abs(slope - optimal_slope))

        if use_entropic:
            t_half = 0.5 * step_len / v_ms
            u_risk = (
                np.logaddexp(
                    log_1mp[r0_src:r1_src, c0_src:c1_src] + theta_s * t_half * w_esa[r0_src:r1_src, c0_src:c1_src],
                    log_p[r0_src:r1_src, c0_src:c1_src] + theta_s * t_half * w_zherep,
                )
                / theta_s
            )
            v_risk = (
                np.logaddexp(
                    log_1mp[r0_dst:r1_dst, c0_dst:c1_dst] + theta_s * t_half * w_esa[r0_dst:r1_dst, c0_dst:c1_dst],
                    log_p[r0_dst:r1_dst, c0_dst:c1_dst] + theta_s * t_half * w_zherep,
                )
                / theta_s
            )
            u_cost = np.where(apply_ml[r0_src:r1_src, c0_src:c1_src], u_risk, eta[r0_src:r1_src, c0_src:c1_src] * t_half)
            v_cost = np.where(apply_ml[r0_dst:r1_dst, c0_dst:c1_dst], v_risk, eta[r0_dst:r1_dst, c0_dst:c1_dst] * t_half)
            cost = u_cost + v_cost + water_entry_penalty[r0_dst:r1_dst, c0_dst:c1_dst]
        else:
            eta_uv = 0.5 * (eta[r0_src:r1_src, c0_src:c1_src] + eta[r0_dst:r1_dst, c0_dst:c1_dst])
            cost = eta_uv * step_len / v_ms + water_entry_penalty[r0_dst:r1_dst, c0_dst:c1_dst]

        invalid = impassable[r0_src:r1_src, c0_src:c1_src] | impassable[r0_dst:r1_dst, c0_dst:c1_dst]
        # Запрет диагонального срезания углов мимо непроходимой ортогональной ячейки
        if dr != 0 and dc != 0:
            invalid |= impassable[r0_dst:r1_dst, c0_src:c1_src] | impassable[r0_src:r1_src, c0_dst:c1_dst]

        cost = np.where(invalid, np.inf, cost).astype(np.float32)
        edge_cost[d_idx, r0_src:r1_src, c0_src:c1_src] = cost

    result: dict[str, np.ndarray | float | bool] = {
        "edge_cost": edge_cost,
        "eta": eta.astype(np.float32),
        "impassable": impassable,
        "water_entry_penalty": water_entry_penalty.astype(np.float32),
        "cell_size_m": cell_size_m,
        "eta_min": eta_min,
        "theta_per_hour": theta_per_hour,
        "use_entropic": use_entropic,
        # Небольшой запас (+1e-6) компенсирует округление float32 при хранении рёбер
        "max_speed_ms": base_speed_ms * (1.0 + 1e-6),
    }
    if use_entropic and w_esa is not None and apply_ml is not None:
        result["w_esa"] = w_esa.astype(np.float32)
        result["apply_ml"] = apply_ml
        result["w_zherep"] = w_zherep
    return result


def snap_to_passable(
    r: int,
    c: int,
    component_id: np.ndarray,
    target_comp: int | None = None,
    max_radius: int = 15,
    cell_size_m: float = 30.0,
) -> tuple[int, int, float] | None:
    """Привязать (r, c) к ближайшей проходимой ячейке целевой 4-связной компоненты.

    Возвращает (row, col, dist_m), где dist_m — евклидово расстояние привязки в метрах.
    """
    h, w = component_id.shape
    if target_comp is None:
        counts = np.bincount(component_id.ravel())
        counts[0] = 0
        target_comp = int(np.argmax(counts))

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
