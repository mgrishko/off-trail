"""Configuration settings and constants for the Chornohora Off-Trail Routing FastAPI service.

[RU] Настройки и константы FastAPI-сервиса Off-Trail Routing System (Черногора).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "data" / "artifacts" / "south25"
DEFAULT_COST_CONFIG_PATH = PROJECT_ROOT / "config" / "cost_config.yaml"
DEFAULT_STATIC_DIR = PROJECT_ROOT / "static"

PRESET_RC: list[dict[str, Any]] = [
    {"id": "shpytsi_hutyn", "label": "Shpytsi → Hutyn Tomnatyk", "start": (429, 632), "goal": (523, 560)},
    {"id": "breskul_turkul", "label": "Breskul → Turkul", "start": (337, 487), "goal": (434, 541)},
    {"id": "hoverla_petros", "label": "Hoverla → Petros", "start": (295, 469), "goal": (245, 276)},
    {"id": "hoverla_shpytsi", "label": "Hoverla → Shpytsi", "start": (295, 469), "goal": (429, 632)},
    {"id": "hoverla_pip_ivan", "label": "Hoverla → Pip Ivan", "start": (295, 469), "goal": (725, 772)},
    {"id": "pip_ivan_marmarosy", "label": "Pip Ivan Chornohirskyi → Pip Ivan Marmaroskyi", "start": (725, 772), "goal": (1154, 7)},
    {"id": "stih_farcau", "label": "Stih → Farcău (1957 m)", "start": (1001, 605), "goal": (1240, 346)},
    {"id": "pip_ivan_chyvchyn", "label": "Pip Ivan Chornohirskyi → Chyvchyn", "start": (725, 772), "goal": (1402, 961)},
]

DISCLAIMER_TEXT = (
    "Map resolution 30×30 m (Chornohora + Marmarosy & Chyvchyny); Sentinel-2 (2024–2026, "
    "summer–autumn composites), FABDEM 30 m (CC BY-NC-SA 4.0), ESA WorldCover, and OSM "
    "(Ukraine + Romania). Calibrated for the summer hiking season (summer low-water conditions). "
    "Does not account for weather, windfall, seasonal vegetation, or small rock outcrops; "
    "protected-area and international border-zone regulations apply inside the Carpathian "
    "Biosphere Reserve, Carpathian National Nature Park, Maramureș Mountains Natural Park, "
    "and along the Ukraine–Romania state border. Not a substitute for offline maps, GPS, "
    "and mountain navigation skills."
)


class AppSettings(BaseModel):
    """Web service startup configuration (injected into create_app with no global singletons).

    [RU] Конфигурация запуска веб-сервиса (инъектируется в create_app без глобальных синглтонов).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR
    cost_config_path: Path = DEFAULT_COST_CONFIG_PATH
    layers_path: Path | None = None
    static_dir: Path = DEFAULT_STATIC_DIR
    theta_cache_maxsize: int = Field(default=2, ge=0, le=16)
    snap_max_radius: int = Field(default=20, ge=1, le=100)
    basic_auth_user: str | None = None
    basic_auth_password: str | None = None

    @property
    def basic_auth_enabled(self) -> bool:
        return bool(self.basic_auth_user and self.basic_auth_password)

    @classmethod
    def from_env(cls) -> AppSettings:
        """Read configuration settings from environment variables at application startup.

        [RU] Считать настройки из переменных окружения в момент старта приложения.
        """
        raw_layers = os.environ.get("LAYERS_PATH", "").strip()
        raw_cache = os.environ.get("THETA_CACHE_MAXSIZE", "").strip()
        raw_user = os.environ.get("BASIC_AUTH_USER", "").strip()
        raw_password = os.environ.get("BASIC_AUTH_PASSWORD", "")
        return cls(
            artifacts_dir=Path(os.environ.get("ARTIFACTS_DIR", str(DEFAULT_ARTIFACTS_DIR))),
            cost_config_path=Path(os.environ.get("COST_CONFIG_PATH", str(DEFAULT_COST_CONFIG_PATH))),
            layers_path=Path(raw_layers) if raw_layers else None,
            static_dir=DEFAULT_STATIC_DIR,
            theta_cache_maxsize=int(raw_cache) if raw_cache else 2,
            basic_auth_user=raw_user or None,
            basic_auth_password=raw_password or None,
        )
