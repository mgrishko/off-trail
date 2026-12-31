"""Общая инфраструктура офлайн GIS/ML пайплайна."""

from pipeline.core.geo import (
    CHORNOHORA_GRID,
    MAIN_PEAKS_RC,
    SIGNATURE_ROUTES_RC,
    GridSpec,
    read_fids,
    save_geotiff,
)
from pipeline.core.io import (
    configure_pipeline_logging,
    sha256_file,
    sha256_json,
    write_json_atomic,
)
from pipeline.core.paths import DEFAULT_PATHS, ProjectPaths

__all__ = [
    "ProjectPaths",
    "DEFAULT_PATHS",
    "GridSpec",
    "CHORNOHORA_GRID",
    "MAIN_PEAKS_RC",
    "SIGNATURE_ROUTES_RC",
    "read_fids",
    "save_geotiff",
    "sha256_file",
    "sha256_json",
    "write_json_atomic",
    "configure_pipeline_logging",
]
