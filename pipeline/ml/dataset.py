"""Загрузка растров, извлечение обучающей выборки с балансировкой полигонов и изоляция закрытого теста.

Единственный модуль в pipeline/ml/, который имеет право обращаться к закрытому ключу страт
(BlindTestVault). Любая попытка вскрыть тест без явного confirm_one_shot=True или повторно
оценить изменившуюся модель после заморозки пресекается немедленно.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from shapely.ops import unary_union

from pipeline.core.geo import CHORNOHORA_GRID, read_fids
from pipeline.core.io import sha256_file, sha256_json, write_json_atomic
from pipeline.core.paths import DEFAULT_PATHS, ProjectPaths
from pipeline.ml.features import DIAGNOSTIC_EXTRA_COLS, FULL_ML_COLS, validate_feature_list
from pipeline.ml.metrics import build_olofsson_sample_weights

SEED: int = 42
INNER_BUFFER_M: float = -15.0
MAX_PX_PER_POLY: int = 30
SUBALPINE_MIN_M: float = CHORNOHORA_GRID.subalpine_min_m


class DataLeakageError(RuntimeError):
    """Исключение при нарушении пространственной изоляции или freeze-lock закрытого теста."""


def compute_polygon_balanced_weights(fids: np.ndarray | pd.Series) -> np.ndarray:
    """Построить веса пикселей w_i ~ 1 / n_poly(i), нормированные на среднее 1.0.

    Выравнивает вклад крупных полигонов (например, сплошные массивы жерепа на Микулеске)
    и компактных полигонов, чтобы ни один блок не доминировал по числу пикселей.
    """
    fid_arr = np.asarray(fids)
    n = len(fid_arr)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    _, inv, counts = np.unique(fid_arr, return_inverse=True, return_counts=True)
    raw = 1.0 / counts[inv].astype(np.float64)
    return raw * (n / float(raw.sum()))


def load_rasters(paths: ProjectPaths = DEFAULT_PATHS) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Загрузить согласованные растры FABDEM, Sentinel-2 и ESA WorldCover на сетку EPSG:32635."""
    validate_feature_list(FULL_ML_COLS)
    features: dict[str, np.ndarray] = {}
    with rasterio.open(paths.dem_tif) as src:
        dem = src.read(1).astype(np.float32)
        dem_profile: dict[str, Any] = dict(src.profile)
        transform = src.transform
        shape = dem.shape
        dem_crs = src.crs
    features["dem"] = dem

    with np.load(paths.fabdem_npz, allow_pickle=False) as derivs:
        for k in ("slope_deg", "aspect_sin", "aspect_cos", "cos_i"):
            arr = derivs[k].astype(np.float32)
            if arr.shape != shape or np.isnan(arr).any():
                raise ValueError(f"Bad FABDEM derivative layer {k!r}: shape={arr.shape}, expected={shape}")
            features[k] = arr

    with rasterio.open(paths.s2_tif) as src:
        if src.crs != dem_crs or src.transform != transform or src.shape != shape:
            raise ValueError("Sentinel-2 raster grid mismatch against FABDEM")
        for idx, desc in enumerate(src.descriptions, start=1):
            if desc:
                features[desc] = src.read(idx).astype(np.float32)

    features["dNDVI"] = (features["NDVI_aut_mean"] - features["NDVI_sum_mean"]).astype(np.float32)
    features["dNDMI"] = (features["NDMI_aut_mean"] - features["NDMI_sum_mean"]).astype(np.float32)

    with rasterio.open(paths.esa_tif) as src:
        if src.crs != dem_crs or src.transform != transform or src.shape != shape:
            raise ValueError("ESA WorldCover raster grid mismatch against FABDEM")
        es_desc = list(src.descriptions)
        for code in (10, 20, 30, 60):
            layer_name = f"esa_frac_{code}"
            features[layer_name] = src.read(es_desc.index(layer_name) + 1).astype(np.float32)

    required = set(FULL_ML_COLS + DIAGNOSTIC_EXTRA_COLS)
    for k in required:
        if k not in features or np.isnan(features[k]).any():
            raise ValueError(f"Missing or NaN raster layer: {k!r}")
    return features, dem_profile


def extract_train_dataset(
    polys: gpd.GeoDataFrame,
    blocks: gpd.GeoDataFrame,
    features: dict[str, np.ndarray],
    transform: rasterio.Affine,
    shape: tuple[int, int],
    *,
    inner_buffer_m: float = INNER_BUFFER_M,
    max_px_per_poly: int = MAX_PX_PER_POLY,
    subalpine_min_m: float = SUBALPINE_MIN_M,
    seed: int = SEED,
) -> tuple[pd.DataFrame, list[int]]:
    """Извлечь пиксели обучения из train-полигонов с жёстким anti-leak гардом и весами полигонов."""
    train_blocks = blocks[blocks["split"] == "train"]
    test_blocks = blocks[blocks["split"] == "test"]
    test_union = unary_union(test_blocks.geometry)

    leaking = [int(r["fid"]) for _, r in polys.iterrows() if r.geometry is not None and r.geometry.intersects(test_union)]
    assert not leaking, f"LEAKAGE DETECTED! Polygons intersect test blocks: fids={leaking}"

    block_id_raster = np.full(shape, -1, dtype=np.int32)
    for _, b in train_blocks.iterrows():
        block_id_raster[int(b.r0) : int(b.r1), int(b.c0) : int(b.c1)] = int(b["block_id"])

    valid_domain = (block_id_raster >= 0) & (features["dem"] >= subalpine_min_m)
    rng = np.random.default_rng(seed)
    extract_cols = FULL_ML_COLS + DIAGNOSTIC_EXTRA_COLS

    chunks: list[pd.DataFrame] = []
    dropped: list[int] = []
    for _, row in polys.iterrows():
        fid = int(row["fid"])
        geom = row.geometry
        if geom is None or geom.is_empty or not geom.is_valid:
            dropped.append(fid)
            continue
        g_buf = geom.buffer(inner_buffer_m)
        if g_buf.is_empty:
            dropped.append(fid)
            continue
        poly_mask = ~geometry_mask([g_buf], out_shape=shape, transform=transform, all_touched=False)
        rr, cc = np.where(poly_mask & valid_domain)
        if len(rr) == 0:
            dropped.append(fid)
            continue
        if len(rr) > max_px_per_poly:
            sel = rng.choice(len(rr), size=max_px_per_poly, replace=False)
            rr, cc = rr[sel], cc[sel]

        b_ids = block_id_raster[rr, cc]
        assert (b_ids >= 0).all()
        rec: dict[str, Any] = {
            "fid": np.full(len(rr), fid, dtype=np.int32),
            "class_id": np.full(len(rr), int(row["class_id"]), dtype=np.int32),
            "subtype": np.full(len(rr), str(row["subtype"]), dtype=object),
            "block_id": b_ids,
            "row": rr.astype(np.int32),
            "col": cc.astype(np.int32),
        }
        for col in extract_cols:
            rec[col] = features[col][rr, cc]
        chunks.append(pd.DataFrame(rec))

    if not chunks:
        raise ValueError("No valid training pixels extracted from polygons")

    df = pd.concat(chunks, ignore_index=True)
    df["sample_weight"] = compute_polygon_balanced_weights(df["fid"].to_numpy())
    return df, dropped


def load_train_polygons_and_blocks(paths: ProjectPaths = DEFAULT_PATHS) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Прочитать GeoPackage обучающих полигонов (с сохранением fid) и 2-км пространственных блоков."""
    polys = gpd.read_file(paths.train_polygons_gpkg)
    fids = read_fids(paths.train_polygons_gpkg)
    polys["fid"] = fids if len(fids) == len(polys) else np.arange(1, len(polys) + 1)
    blocks = gpd.read_file(paths.spatial_blocks_gpkg)
    return polys, blocks


@dataclass(frozen=True, slots=True)
class BlindTestBundle:
    """Контейнер однократно вскрытого Gold Standard Test для финальной оценки Эксперимента #1."""

    merged: pd.DataFrame
    rr: np.ndarray
    cc: np.ndarray
    y_test: np.ndarray
    hits_0_to_9: np.ndarray
    mixed_mask: np.ndarray
    strata: np.ndarray
    block_ids: np.ndarray
    stratum_weights: dict[str, float]
    olofsson_sample_weights: np.ndarray
    test_gpkg_sha256: str
    test_key_sha256: str
    freeze_signature: str


class BlindTestVault:
    """Изолированное хранилище закрытого теста с SHA-256 Freeze-Hash защитой от повторного тюнинга."""

    _TEST_GPKG_NAME = "test_cells_blind_150.gpkg"
    _TEST_KEY_NAME = "test_cells_strata_key.csv"
    _LOCK_NAME = ".blind_test_freeze.lock.json"

    def __init__(
        self,
        paths: ProjectPaths = DEFAULT_PATHS,
        *,
        lock_path: Path | None = None,
    ) -> None:
        self._paths = paths
        self._test_gpkg = paths.qgis_dir / self._TEST_GPKG_NAME
        self._test_key_csv = paths.qgis_dir / self._TEST_KEY_NAME
        self._lock_path = lock_path if lock_path is not None else (paths.exp1_dir / self._LOCK_NAME)

    @property
    def lock_path(self) -> Path:
        return self._lock_path

    def unseal_once(
        self,
        *,
        confirm_one_shot: bool,
        feature_set: str,
        grid_shape: tuple[int, int],
        model_config_hash: str = "",
    ) -> BlindTestBundle:
        """Вскрыть закрытый тест ровно один раз с проверкой SHA-256 Freeze-Hash."""
        if not confirm_one_shot:
            raise SystemExit(
                "REFUSED: --mode eval-test-once unseals the blind test set EXACTLY ONCE. "
                "Add --confirm-one-shot only when labeling is permanently frozen."
            )

        test_gpkg_sha = sha256_file(self._test_gpkg)
        test_key_sha = sha256_file(self._test_key_csv)
        freeze_payload = {
            "feature_set": feature_set,
            "model_config_hash": model_config_hash,
            "test_gpkg_sha256": test_gpkg_sha,
            "test_key_sha256": test_key_sha,
        }
        freeze_sig = sha256_json(freeze_payload)

        if self._lock_path.exists():
            existing = json.loads(self._lock_path.read_text(encoding="utf-8"))
            if existing.get("freeze_signature") != freeze_sig:
                raise DataLeakageError(
                    "BLIND TEST FREEZE VIOLATION: test set was already unsealed for a different "
                    f"frozen configuration (locked={existing.get('freeze_signature')}, requested={freeze_sig}). "
                    "Re-evaluating modified models/features on the blind test violates the one-shot protocol."
                )
        else:
            lock_record = {
                **freeze_payload,
                "freeze_signature": freeze_sig,
                "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            write_json_atomic(self._lock_path, lock_record)

        test_cells = gpd.read_file(self._test_gpkg)
        filled = test_cells[test_cells["zherep_hits_0_to_9"] >= 0].copy()
        key_df = pd.read_csv(self._test_key_csv)
        merged = filled.merge(key_df, on="pt_id", how="inner")
        if len(merged) != len(filled) or len(merged) == 0:
            raise ValueError(f"Test merge mismatch: filled={len(filled)}, merged={len(merged)}")

        blocks = gpd.read_file(self._paths.spatial_blocks_gpkg)
        test_blocks = blocks[blocks["split"] == "test"]
        block_raster = np.full(grid_shape, -1, dtype=np.int32)
        for _, b in test_blocks.iterrows():
            block_raster[int(b.r0) : int(b.r1), int(b.c0) : int(b.c1)] = int(b["block_id"])

        rr = merged["row"].to_numpy(dtype=int)
        cc = merged["col"].to_numpy(dtype=int)
        hits = merged["zherep_hits_0_to_9"].to_numpy(dtype=int)
        y_test = (hits >= 5).astype(int)
        mixed_mask = (hits >= 1) & (hits <= 8)
        strata = merged["stratum"].astype(str).to_numpy()
        block_ids = block_raster[rr, cc]

        if "stratum_weight" in key_df.columns:
            stratum_weights = key_df.groupby("stratum")["stratum_weight"].first().astype(float).to_dict()
        else:
            stratum_weights = {str(s): 1.0 for s in np.unique(strata)}
        olofsson_w = build_olofsson_sample_weights(strata, stratum_weights)

        return BlindTestBundle(
            merged=merged,
            rr=rr,
            cc=cc,
            y_test=y_test,
            hits_0_to_9=hits,
            mixed_mask=mixed_mask,
            strata=strata,
            block_ids=block_ids,
            stratum_weights=stratum_weights,
            olofsson_sample_weights=olofsson_w,
            test_gpkg_sha256=test_gpkg_sha,
            test_key_sha256=test_key_sha,
            freeze_signature=freeze_sig,
        )
