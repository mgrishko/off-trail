"""Инъектируемые пути артефактов и данных офлайн-пайплайна (без глобальных переменных)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ProjectPaths:
    """Единый контейнер путей проекта.

    Намеренно НЕ содержит путь к скрытому ключу страт закрытого теста —
    доступ к нему строго изолирован внутри pipeline/ml/dataset.py (BlindTestVault).
    """

    root: Path = Path(__file__).resolve().parents[2]

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def proc_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def qgis_dir(self) -> Path:
        return self.data_dir / "qgis"

    @property
    def art_dir(self) -> Path:
        return self.data_dir / "artifacts"

    @property
    def experiments_dir(self) -> Path:
        return self.root / "experiments"

    @property
    def cost_config_path(self) -> Path:
        return self.root / "config" / "cost_config.yaml"

    @property
    def s2_tif(self) -> Path:
        return self.proc_dir / "chornohora_s2_30m.tif"

    @property
    def dem_tif(self) -> Path:
        return self.proc_dir / "chornohora_fabdem_30m.tif"

    @property
    def esa_tif(self) -> Path:
        return self.proc_dir / "chornohora_esa_frac_30m.tif"

    @property
    def fabdem_npz(self) -> Path:
        return self.proc_dir / "fabdem_derivatives.npz"

    @property
    def osm_npz(self) -> Path:
        return self.proc_dir / "osm_masks.npz"

    @property
    def base_v0_npz(self) -> Path:
        return self.art_dir / "layers_v0_esa.npz"

    @property
    def train_polygons_gpkg(self) -> Path:
        return self.qgis_dir / "train_polygons_pilot.gpkg"

    @property
    def spatial_blocks_gpkg(self) -> Path:
        return self.qgis_dir / "spatial_blocks_2km.gpkg"

    @property
    def preview_dir(self) -> Path:
        return self.experiments_dir / "step2_preview"

    @property
    def exp1_dir(self) -> Path:
        return self.experiments_dir / "exp1_ml"

    @property
    def pilot_v05_report(self) -> Path:
        return self.experiments_dir / "pilot_ml_40poly" / "cv_report.json"


DEFAULT_PATHS = ProjectPaths()
