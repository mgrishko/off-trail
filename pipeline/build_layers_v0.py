"""Сборка временного ESA-only артефакта layers_v0_esa.npz и проверка 4-связности графа."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy.ndimage import label
import tifffile
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
CFG_PATH = PROJECT_ROOT / "config" / "cost_config.yaml"
OUT_PATH = PROJECT_ROOT / "data" / "artifacts" / "layers_v0_esa.npz"

EXPECTED_SHAPE = (833, 1133)
ESA_CLASSES = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100], dtype=np.int32)
AFFINE_30M = np.array([30.0, 0.0, 300000.0, 0.0, -30.0, 5346000.0], dtype=np.float64)
CRS_STR = np.array("EPSG:32635")

MAIN_PEAKS = [
    ("Говерла (2061 м)", 295, 469),
    ("Петрос (2020 м)", 245, 276),
    ("Шпиці (1863 м)", 429, 632),
    ("Піп Іван Чорногірський (2028 м)", 725, 772),
    ("Бребенескул (2038 м)", 533, 660),
    ("Туркул (1933 м)", 434, 541),
    ("Ребра (2001 м)", 481, 609),
]


def compute_impassable(
    slope_max: np.ndarray,
    cliff: np.ndarray,
    lake: np.ndarray,
    trail: np.ndarray,
    road: np.ndarray,
    cfg: dict,
    esa_frac_80: np.ndarray | None = None,
) -> np.ndarray:
    """Построить маску жёстких барьеров (inf) строго по config/cost_config.yaml."""
    barriers = cfg["barriers"]
    impassable = np.zeros(slope_max.shape, dtype=np.bool_)

    if barriers.get("cliff_impassable", True):
        impassable |= cliff
    if barriers.get("lake_impassable", True):
        impassable |= lake

    slope_override = np.zeros(slope_max.shape, dtype=np.bool_)
    if barriers.get("trail_overrides_slope_barrier", True):
        slope_override |= trail
    if barriers.get("road_overrides_slope_barrier", True):
        slope_override |= road

    if barriers.get("esa_water_impassable", False) and esa_frac_80 is not None:
        impassable |= (esa_frac_80 >= 0.5) & (~slope_override)

    max_slope = float(barriers.get("max_passable_slope_deg", 35.0))
    impassable |= (slope_max > max_slope) & (~slope_override)
    return impassable


def snap_in_component(
    r: int,
    c: int,
    component_id: np.ndarray,
    target_comp: int,
    max_radius: int = 15,
) -> tuple[int, int, float] | None:
    """Найти ближайшую проходимую ячейку из целевой компоненты связности."""
    h, w = component_id.shape
    if 0 <= r < h and 0 <= c < w and component_id[r, c] == target_comp:
        return r, c, 0.0

    r0 = max(0, r - max_radius)
    r1 = min(h, r + max_radius + 1)
    c0 = max(0, c - max_radius)
    c1 = min(w, c + max_radius + 1)

    sub = component_id[r0:r1, c0:c1] == target_comp
    if not np.any(sub):
        return None

    rr, cc = np.nonzero(sub)
    rr = rr + r0
    cc = cc + c0
    d2 = (rr - r) ** 2 + (cc - c) ** 2
    idx = int(np.argmin(d2))
    return int(rr[idx]), int(cc[idx]), float(np.sqrt(d2[idx]) * 30.0)


def main() -> None:
    with open(CFG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    dem = tifffile.imread(PROC_DIR / "chornohora_fabdem_30m.tif").astype(np.float32)
    assert dem.shape == EXPECTED_SHAPE, f"Unexpected DEM shape: {dem.shape}"
    assert not np.isnan(dem).any(), "NaNs detected in DEM"

    esa_hwc = tifffile.imread(PROC_DIR / "chornohora_esa_frac_30m.tif").astype(np.float32)
    if esa_hwc.ndim != 3:
        raise ValueError(f"Unexpected ESA ndim: {esa_hwc.ndim}")
    if esa_hwc.shape[:2] == EXPECTED_SHAPE and esa_hwc.shape[2] == len(ESA_CLASSES):
        esa_frac = np.transpose(esa_hwc, (2, 0, 1)).copy()
    elif esa_hwc.shape == (len(ESA_CLASSES), *EXPECTED_SHAPE):
        esa_frac = esa_hwc.copy()
    else:
        raise ValueError(f"Unexpected ESA shape: {esa_hwc.shape}")
    assert not np.isnan(esa_frac).any(), "NaNs detected in ESA fractions"

    derivs = np.load(PROC_DIR / "fabdem_derivatives.npz")
    slope_max = derivs["slope_max_deg"].astype(np.float32)
    assert slope_max.shape == EXPECTED_SHAPE and not np.isnan(slope_max).any()

    osm = np.load(PROC_DIR / "osm_masks.npz")
    trail = osm["trail"].astype(np.bool_)
    road = osm["road"].astype(np.bool_)
    cliff = osm["cliff"].astype(np.bool_)
    water = osm["water"].astype(np.bool_)
    major_river = osm["major_river"].astype(np.bool_)
    lake = osm["lake"].astype(np.bool_)
    protected = osm["protected"].astype(np.bool_)
    for name, arr in [
        ("trail", trail),
        ("road", road),
        ("cliff", cliff),
        ("water", water),
        ("major_river", major_river),
        ("lake", lake),
        ("protected", protected),
    ]:
        assert arr.shape == EXPECTED_SHAPE, f"Unexpected {name} shape: {arr.shape}"

    min_elev = float(cfg["subalpine"]["min_elevation_m"])
    subalpine = (dem >= min_elev).astype(np.bool_)

    # Временные нулевые ML-слои для базового ESA-only артефакта v0
    p_zherep = np.zeros(EXPECTED_SHAPE, dtype=np.float32)
    unc_ens = np.zeros(EXPECTED_SHAPE, dtype=np.float32)
    clear_obs = np.zeros(EXPECTED_SHAPE, dtype=np.float32)

    impassable = compute_impassable(slope_max, cliff, lake, trail, road, cfg)
    passable = ~impassable

    # При запрете срезания углов реальная связность 8-графа строго 4-связна
    struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8)
    struct8 = np.ones((3, 3), dtype=np.int8)
    comp4, n_comp4 = label(passable, structure=struct4)
    comp8, n_comp8 = label(passable, structure=struct8)
    comp4 = comp4.astype(np.int32)

    counts4 = np.bincount(comp4.ravel())
    counts4[0] = 0
    largest_id4 = int(np.argmax(counts4))
    largest_share4 = float(counts4[largest_id4] / max(int(passable.sum()), 1))

    counts8 = np.bincount(comp8.ravel())
    counts8[0] = 0
    largest_id8 = int(np.argmax(counts8))
    largest_share8 = float(counts8[largest_id8] / max(int(passable.sum()), 1))

    cliff_on_trail = int((cliff & trail).sum())
    cliff_on_road = int((cliff & road).sum())
    slope_gt35_on_trail = int(((slope_max > 35.0) & trail).sum())

    print("=== ДИАГНОСТИКА БАЗОВЫХ СЛОЁВ v0 (ESA-only) ===")
    print(f"Сетка: {EXPECTED_SHAPE}, всего ячеек: {passable.size}, проходимых: {int(passable.sum())} ({100.0 * passable.mean():.2f}%)")
    print(f"Жёстких барьеров: cliff={int(cliff.sum())}, lake={int(lake.sum())}, slope>35_off_trail={int(((slope_max > 35.0) & ~(trail | road)).sum())}")
    print(f"Перекрытие троп/дорог обрывами (cliff & trail): {cliff_on_trail} пикс. | (cliff & road): {cliff_on_road} пикс.")
    print(f"Спасено тропами от уклона >35° (slope>35 & trail): {slope_gt35_on_trail} пикс.")
    print(f"4-связных компонент: {n_comp4} | крупнейшая #{largest_id4}: {int(counts4[largest_id4])} ячеек ({100.0 * largest_share4:.4f}% проходимых)")
    print(f"8-связных компонент: {n_comp8} | крупнейшая #{largest_id8}: {int(counts8[largest_id8])} ячеек ({100.0 * largest_share8:.4f}% проходимых)")
    print("Проверка 7 главных вершин в крупнейшей 4-связной компоненте:")
    for pname, r, c in MAIN_PEAKS:
        direct_cid = int(comp4[r, c])
        snapped = snap_in_component(r, c, comp4, largest_id4, max_radius=15)
        if direct_cid == largest_id4:
            status = f"OK (в основной компоненте, H={dem[r, c]:.1f}м, cliff={bool(cliff[r, c])}, slope_max={slope_max[r, c]:.1f}°)"
        elif snapped is not None:
            sr, sc, dist_m = snapped
            status = f"SNAP -> ({sr}, {sc}) смещение {dist_m:.1f}м (исходно cid={direct_cid}, cliff={bool(cliff[r, c])}, slope_max={slope_max[r, c]:.1f}°)"
        else:
            status = f"ISOLATED! cid={direct_cid}"
        print(f"  - {pname:32s} ({r}, {c}): {status}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_PATH,
        dem=dem,
        slope_max=slope_max,
        p_zherep=p_zherep,
        unc_ens=unc_ens,
        clear_obs=clear_obs,
        esa_frac=esa_frac,
        esa_classes=ESA_CLASSES,
        trail=trail,
        road=road,
        water=water,
        major_river=major_river,
        lake=lake,
        cliff=cliff,
        protected=protected,
        subalpine=subalpine,
        component_id=comp4,
        affine=AFFINE_30M,
        crs=CRS_STR,
    )
    size_mb = OUT_PATH.stat().st_size / (1024 * 1024)
    print(f"Сохранён артефакт: {OUT_PATH} ({size_mb:.2f} МБ)")


if __name__ == "__main__":
    main()
