"""Геопространственные константы, единая сетка EPSG:32635 и безопасное чтение GPKG/GeoTIFF."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio


@dataclass(frozen=True, slots=True)
class GridSpec:
    """Единая рабочая координатная сетка массива Черногора (SPEC_v3 §3)."""

    crs: str = "EPSG:32635"
    height: int = 833
    width: int = 1133
    cell_size_m: float = 30.0
    x_min: float = 300000.0
    y_max: float = 5346000.0
    subalpine_min_m: float = 1200.0

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)

    @property
    def affine_tuple(self) -> tuple[float, float, float, float, float, float]:
        return (self.cell_size_m, 0.0, self.x_min, 0.0, -self.cell_size_m, self.y_max)


CHORNOHORA_GRID = GridSpec()
SOUTH25_GRID = GridSpec(height=1666, width=1133)

MAIN_PEAKS_RC: tuple[tuple[str, int, int], ...] = (
    ("Говерла (2061 м)", 295, 469),
    ("Петрос (2020 м)", 245, 276),
    ("Шпиці (1863 м)", 429, 632),
    ("Піп Іван Чорногірський (2028 м)", 725, 772),
    ("Бребенескул (2038 м)", 533, 660),
    ("Туркул (1933 м)", 434, 541),
    ("Ребра (2001 м)", 481, 609),
)

SOUTH25_PEAKS_RC: tuple[tuple[str, int, int], ...] = MAIN_PEAKS_RC + (
    ("Stih (1651 m)", 1001, 605),
    ("Mika-Mare / Nieneska (1815 m)", 1021, 373),
    ("Petros Marmaroskyi (1780 m)", 1013, 53),
    ("Pip Ivan Marmaroskyi (1936 m)", 1154, 7),
    ("Farcau (1957 m, RO)", 1240, 346),
    ("Mihailecu (1918 m, RO)", 1246, 295),
    ("Chyvchyn (1766 m)", 1402, 961),
    ("Pietrosu Bardau (1850 m, RO)", 1540, 736),
    ("Palenytsia (1758 m)", 1609, 1068),
)

SIGNATURE_ROUTES_RC: dict[str, tuple[tuple[int, int], tuple[int, int]]] = {
    "hoverla_petros": ((295, 469), (245, 276)),
    "hoverla_shpytsi": ((295, 469), (429, 632)),
    "hoverla_pip_ivan": ((295, 469), (725, 772)),
    "breskul_turkul": ((337, 487), (434, 541)),
    "shpytsi_hutyn": ((429, 632), (523, 560)),
}


def read_fids(gpkg_path: Path) -> list[int]:
    """Считать список fid из GeoPackage строго в режиме read-only (URI ?mode=ro)."""
    conn = sqlite3.connect(f"file:{gpkg_path}?mode=ro", uri=True)
    try:
        cur = conn.cursor()
        tbl = cur.execute(
            "SELECT table_name FROM gpkg_contents WHERE data_type='features' LIMIT 1"
        ).fetchone()[0]
        return [int(r[0]) for r in cur.execute(f'SELECT fid FROM "{tbl}" ORDER BY fid').fetchall()]
    finally:
        conn.close()


def save_geotiff(path: Path, arr: np.ndarray, base_profile: Mapping[str, Any]) -> None:
    """Сохранить одноканальный float32 GeoTIFF со сжатием DEFLATE."""
    prof = dict(base_profile)
    prof.update(count=1, dtype="float32", compress="deflate", nodata=None)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr.astype(np.float32), 1)
