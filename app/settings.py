"""Настройки и константы FastAPI-сервиса Off-Trail Routing System (Черногора)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "data" / "artifacts"
DEFAULT_COST_CONFIG_PATH = PROJECT_ROOT / "config" / "cost_config.yaml"
DEFAULT_STATIC_DIR = PROJECT_ROOT / "static"

PRESET_RC: list[dict[str, Any]] = [
    {"id": "shpytsi_hutyn", "label": "Шпиці → Гутин Томнатик", "start": (429, 632), "goal": (523, 560)},
    {"id": "breskul_turkul", "label": "Брескул → Туркул", "start": (337, 487), "goal": (434, 541)},
    {"id": "hoverla_petros", "label": "Говерла → Петрос", "start": (295, 469), "goal": (245, 276)},
    {"id": "hoverla_shpytsi", "label": "Говерла → Шпиці", "start": (295, 469), "goal": (429, 632)},
    {"id": "hoverla_pip_ivan", "label": "Говерла → Піп Іван", "start": (295, 469), "goal": (725, 772)},
]

DISCLAIMER_TEXT = (
    "Разрешение карты 30×30 м; Sentinel-2 (2024–2026, летне-осенние композиты), "
    "FABDEM 30 м (CC BY-NC-SA 4.0), ESA WorldCover и OSM. Модель откалибрована на "
    "летний туристический сезон (летняя межень). Не учитывает погоду, бурелом, "
    "сезонную растительность и мелкие скальные выступы; на территории КБЗ и КНПП "
    "действует заповедный режим. Не заменяет офлайн-карту, GPS и навыки горной навигации."
)


class AppSettings(BaseModel):
    """Конфигурация запуска веб-сервиса (инъектируется в create_app без глобальных синглтонов)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR
    cost_config_path: Path = DEFAULT_COST_CONFIG_PATH
    layers_path: Path | None = None
    static_dir: Path = DEFAULT_STATIC_DIR
    theta_cache_maxsize: int = Field(default=2, ge=0, le=16)
    snap_max_radius: int = Field(default=20, ge=1, le=100)

    @classmethod
    def from_env(cls) -> AppSettings:
        """Считать настройки из переменных окружения в момент старта приложения."""
        raw_layers = os.environ.get("LAYERS_PATH", "").strip()
        raw_cache = os.environ.get("THETA_CACHE_MAXSIZE", "").strip()
        return cls(
            artifacts_dir=Path(os.environ.get("ARTIFACTS_DIR", str(DEFAULT_ARTIFACTS_DIR))),
            cost_config_path=Path(os.environ.get("COST_CONFIG_PATH", str(DEFAULT_COST_CONFIG_PATH))),
            layers_path=Path(raw_layers) if raw_layers else None,
            static_dir=DEFAULT_STATIC_DIR,
            theta_cache_maxsize=int(raw_cache) if raw_cache else 2,
        )
