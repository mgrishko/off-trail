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
    proc_subdir: str | None = None
    art_subdir: str | None = None
    raster_prefix: str = "chornohora"
    preview_subdir: str = "step2_preview"
    exp1_subdir: str = "exp1_ml"

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def proc_dir(self) -> Path:
        base = self.data_dir / "processed"
        return base / self.proc_subdir if self.proc_subdir else base

    @property
    def qgis_dir(self) -> Path:
        return self.data_dir / "qgis"

    @property
    def ood_qgis_dir(self) -> Path:
        return self.data_dir / "qgis" / "south25"

    @property
    def art_dir(self) -> Path:
        base = self.data_dir / "artifacts"
        return base / self.art_subdir if self.art_subdir else base

    @property
    def experiments_dir(self) -> Path:
        return self.root / "experiments"

    @property
    def cost_config_path(self) -> Path:
        return self.root / "config" / "cost_config.yaml"

    @property
    def s2_tif(self) -> Path:
        return self.proc_dir / f"{self.raster_prefix}_s2_30m.tif"

    @property
    def dem_tif(self) -> Path:
        return self.proc_dir / f"{self.raster_prefix}_fabdem_30m.tif"

    @property
    def esa_tif(self) -> Path:
        return self.proc_dir / f"{self.raster_prefix}_esa_frac_30m.tif"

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
        return self.experiments_dir / self.preview_subdir

    @property
    def exp1_dir(self) -> Path:
        return self.experiments_dir / self.exp1_subdir

    @property
    def pilot_v05_report(self) -> Path:
        return self.experiments_dir / "pilot_ml_40poly" / "cv_report.json"


DEFAULT_PATHS = ProjectPaths()
SOUTH25_PATHS = ProjectPaths(
    proc_subdir="south25",
    art_subdir="south25",
    raster_prefix="south25",
    preview_subdir="south25_step2_preview",
    exp1_subdir="south25_ood",
)
