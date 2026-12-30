"""Shared pytest fixtures and synthetic data factories.

[RU] Общие фикстуры и фабрики синтетических данных для pytest.
"""

from __future__ import annotations

import base64
import copy
import json
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest
from scipy.ndimage import label
from scipy.sparse import csr_matrix

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")

from router.cost_model import DIRS, compute_resistance, load_config, load_layers

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CFG_PATH = PROJECT_ROOT / "config" / "cost_config.yaml"
REAL_LAYERS_V06_PATH = PROJECT_ROOT / "data" / "artifacts" / "layers_v0_6_s2only.npz"
REAL_LAYERS_V0_ESA_PATH = PROJECT_ROOT / "data" / "artifacts" / "layers_v0_esa.npz"

ESA_CLASSES = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100], dtype=np.int32)
DEFAULT_AFFINE = np.array([30.0, 0.0, 300000.0, 0.0, -30.0, 5346000.0], dtype=np.float64)
STRUCT4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8)

# Minimal valid 1x1 RGBA PNG.
# [RU] Минимальный валидный 1x1 RGBA PNG
TINY_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


def recompute_components(layers: dict[str, np.ndarray], cfg: dict[str, Any]) -> np.ndarray:
    """Recompute 4-connected components from the current barrier mask.

    [RU] Пересчитать 4-связные компоненты связности по текущей маске барьеров.
    """
    _, impassable = compute_resistance(layers, cfg, mode="esa")
    comp4, _ = label(~impassable, structure=STRUCT4)
    comp4 = comp4.astype(np.int32)
    layers["component_id"] = comp4
    return comp4


def make_synthetic_layers(
    h: int = 16,
    w: int = 16,
    *,
    cfg: dict[str, Any] | None = None,
    dem_val: float = 1500.0,
    slope_max_val: float = 5.0,
    default_esa_class: int = 30,
    p_zherep_val: float = 0.0,
    unc_ens_val: float = 0.02,
    clear_obs_val: float = 10.0,
    cell_size_m: float = 30.0,
    x_min: float = 300000.0,
    y_max: float = 5346000.0,
) -> dict[str, np.ndarray]:
    """Create a valid 18-key raster primitive dictionary on a synthetic (H, W) grid.

    [RU] Создать валидный 18-ключевой словарь растровых примитивов на синтетической сетке (H, W).
    """
    if cfg is None:
        cfg = load_config(CFG_PATH)

    esa_frac = np.zeros((len(ESA_CLASSES), h, w), dtype=np.float32)
    cls_idx = int(np.where(ESA_CLASSES == default_esa_class)[0][0])
    esa_frac[cls_idx] = 1.0

    dem = np.full((h, w), dem_val, dtype=np.float32)
    min_sub = float(cfg["subalpine"]["min_elevation_m"])

    layers: dict[str, np.ndarray] = {
        "dem": dem,
        "slope_max": np.full((h, w), slope_max_val, dtype=np.float32),
        "p_zherep": np.full((h, w), p_zherep_val, dtype=np.float32),
        "unc_ens": np.full((h, w), unc_ens_val, dtype=np.float32),
        "clear_obs": np.full((h, w), clear_obs_val, dtype=np.float32),
        "esa_frac": esa_frac,
        "esa_classes": ESA_CLASSES.copy(),
        "trail": np.zeros((h, w), dtype=np.bool_),
        "road": np.zeros((h, w), dtype=np.bool_),
        "water": np.zeros((h, w), dtype=np.bool_),
        "major_river": np.zeros((h, w), dtype=np.bool_),
        "lake": np.zeros((h, w), dtype=np.bool_),
        "cliff": np.zeros((h, w), dtype=np.bool_),
        "protected": np.zeros((h, w), dtype=np.bool_),
        "subalpine": (dem >= min_sub).astype(np.bool_),
        "component_id": np.ones((h, w), dtype=np.int32),
        "affine": np.array([cell_size_m, 0.0, x_min, 0.0, -cell_size_m, y_max], dtype=np.float64),
        "crs": np.array("EPSG:32635"),
    }
    recompute_components(layers, cfg)
    return layers


def build_csr_graph(edge_cost: np.ndarray) -> csr_matrix:
    """Build a float64 CSR graph from edge_cost (8, H, W) for reference SciPy Dijkstra.

    [RU] Построить CSR-граф (float64) из edge_cost (8, H, W) для эталонной SciPy Dijkstra.
    """
    _, h, w = edge_cost.shape
    n_nodes = h * w
    u_list, v_list, w_list = [], [], []
    for d_idx, (dr, dc) in enumerate(DIRS):
        layer = edge_cost[d_idx]
        rr, cc = np.nonzero(np.isfinite(layer))
        if len(rr) == 0:
            continue
        u_list.append(rr.astype(np.int64) * w + cc.astype(np.int64))
        v_list.append((rr + dr).astype(np.int64) * w + (cc + dc).astype(np.int64))
        w_list.append(layer[rr, cc].astype(np.float64))
    if not u_list:
        return csr_matrix((n_nodes, n_nodes), dtype=np.float64)
    return csr_matrix(
        (np.concatenate(w_list), (np.concatenate(u_list), np.concatenate(v_list))),
        shape=(n_nodes, n_nodes),
        dtype=np.float64,
    )


@pytest.fixture(scope="session")
def _raw_cost_config() -> dict[str, Any]:
    return load_config(CFG_PATH)


@pytest.fixture
def base_cost_config(_raw_cost_config: dict[str, Any]) -> dict[str, Any]:
    """Return a fresh copy of config/cost_config.yaml for each test.

    [RU] Свежая копия config/cost_config.yaml для каждого теста.
    """
    return copy.deepcopy(_raw_cost_config)


@pytest.fixture
def layers_factory(base_cost_config: dict[str, Any]) -> Callable[..., dict[str, np.ndarray]]:
    """Factory for synthetic raster layers bound to the current base_cost_config.

    [RU] Фабрика синтетических слоёв с текущим base_cost_config.
    """
    def _factory(**kwargs: Any) -> dict[str, np.ndarray]:
        kwargs.setdefault("cfg", base_cost_config)
        return make_synthetic_layers(**kwargs)

    return _factory


@pytest.fixture
def make_synthetic_app_client(
    tmp_path: Path,
    base_cost_config: dict[str, Any],
):
    """Factory for an isolated TestClient via create_app(settings, service=...) without global monkeypatch.

    [RU] Фабрика изолированного TestClient через create_app(settings, service=...)
    без глобального monkeypatch.
    """
    from fastapi.testclient import TestClient

    from app.main import create_app
    from app.service import RoutingService
    from app.settings import AppSettings

    counter = 0

    def _create(
        layers: dict[str, np.ndarray] | None = None,
        *,
        version: str = "v0.6-test-synth",
        test_evaluated: bool = False,
        create_overlays: bool = True,
    ):
        nonlocal counter
        counter += 1
        art_dir = tmp_path / f"artifacts_{counter}"
        art_dir.mkdir(parents=True, exist_ok=True)

        if layers is None:
            layers = make_synthetic_layers(h=24, w=24, cfg=base_cost_config)
        else:
            recompute_components(layers, base_cost_config)

        npz_path = art_dir / "layers_v0_6_s2only.npz"
        np.savez_compressed(npz_path, **layers)

        manifest = {
            "version": version,
            "test_evaluated": test_evaluated,
        }
        (art_dir / "manifest_v0_6_s2only.json").write_text(
            json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
        )

        if create_overlays:
            p_png = art_dir / "p_zherep_v0_6_3857.png"
            u_png = art_dir / "unc_ens_v0_6_3857.png"
            p_png.write_bytes(TINY_PNG_BYTES)
            u_png.write_bytes(TINY_PNG_BYTES)
            bounds = {
                "version": version,
                "p_zherep": {
                    "file": p_png.name,
                    "leaflet_bounds_4326": [[48.10, 24.30], [48.20, 24.40]],
                    "size_kb": 0.1,
                },
                "unc_ens": {
                    "file": u_png.name,
                    "leaflet_bounds_4326": [[48.10, 24.30], [48.20, 24.40]],
                    "size_kb": 0.1,
                },
            }
            (art_dir / "overlays_v0_6_bounds.json").write_text(
                json.dumps(bounds, ensure_ascii=False), encoding="utf-8"
            )

        settings = AppSettings(
            artifacts_dir=art_dir,
            cost_config_path=CFG_PATH,
            layers_path=None,
            static_dir=PROJECT_ROOT / "static",
        )
        svc = RoutingService.from_settings(settings)
        test_app = create_app(settings, service=svc)
        return TestClient(test_app), svc, layers, art_dir

    return _create


@pytest.fixture(scope="session")
def real_layers_v06() -> dict[str, np.ndarray]:
    """Load the real layers_v0_6_s2only.npz artifact (skipped if missing locally).

    [RU] Реальный артефакт layers_v0_6_s2only.npz (скипается, если файл отсутствует локально).
    """
    if not REAL_LAYERS_V06_PATH.exists():
        pytest.skip(f"Real artifact not present: {REAL_LAYERS_V06_PATH}")
    return load_layers(REAL_LAYERS_V06_PATH)
