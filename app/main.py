"""FastAPI-сервис маршрутизации по Черногоре (1 процесс + threadpool, прогрев Numba JIT).

Эндпоинты:
  GET  /                    -> static/index.html (Leaflet SPA)
  GET  /health              -> состояние, версия данных, размер сетки, режимы
  GET  /meta                -> bbox, оверлеи EPSG:3857, пресеты, дисклеймер
  GET  /overlays/{filename} -> PNG-оверлей (белый список *.png из data/artifacts/)
  POST /route               -> расчёт маршрута (both / ml / esa / tobler), GeoJSON, профиль, флаги
  POST /gpx                 -> stateless-экспорт GPX (gpxpy)
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gpxpy
import gpxpy.gpx
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from pyproj import Transformer

from router import (
    astar_search,
    build_graph,
    compute_route_stats,
    load_config,
    load_layers,
    smooth_route_supercover,
    snap_to_passable,
)

ART_DIR = Path(os.environ.get("ARTIFACTS_DIR", str(PROJECT_ROOT / "data" / "artifacts")))
CFG_PATH = Path(os.environ.get("COST_CONFIG_PATH", str(PROJECT_ROOT / "config" / "cost_config.yaml")))
STATIC_DIR = PROJECT_ROOT / "static"

PRESET_RC = [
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


class RouteRequest(BaseModel):
    start: tuple[float, float] = Field(..., description="[lat, lon] в WGS84")
    goal: tuple[float, float] = Field(..., description="[lat, lon] в WGS84")
    mode: Literal["both", "ml", "esa", "tobler"] = "both"
    theta_per_hour: float = Field(0.0, ge=0.0, le=20.0)

    @field_validator("start", "goal")
    @classmethod
    def _validate_latlon(cls, v: tuple[float, float]) -> tuple[float, float]:
        lat, lon = float(v[0]), float(v[1])
        if not (math.isfinite(lat) and math.isfinite(lon)):
            raise ValueError("Coordinates must be finite numbers")
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            raise ValueError("Coordinates out of WGS84 range (lat in [-90, 90], lon in [-180, 180])")
        return (lat, lon)

    @field_validator("theta_per_hour")
    @classmethod
    def _validate_theta(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("theta_per_hour must be finite")
        return v


class GpxRequest(BaseModel):
    name: str = Field("Chornohora off-trail route", max_length=120)
    coordinates: list[list[float]] = Field(..., min_length=2, description="[[lon, lat] или [lon, lat, ele], ...]")


class RouterState:
    def __init__(self) -> None:
        self.cfg: dict = {}
        self.layers: dict[str, np.ndarray] = {}
        self.graphs: dict[str, dict] = {}
        self.manifest: dict = {}
        self.overlays: dict = {}
        self.data_version: str = "unknown"
        self.test_evaluated: bool = False
        self.layers_path: Path | None = None
        self.affine: tuple[float, float, float, float, float, float] = (30.0, 0.0, 300000.0, 0.0, -30.0, 5346000.0)
        self.h: int = 0
        self.w: int = 0
        self.cell_size_m: float = 30.0
        self.main_comp: int = 1
        self.to_utm: Transformer | None = None
        self.to_wgs: Transformer | None = None
        self.bbox_4326: list[list[float]] = []
        self.presets: list[dict] = []

    def resolve_artifacts(self) -> tuple[Path, Path | None, Path | None]:
        env_layers = os.environ.get("LAYERS_PATH")
        if env_layers:
            lp = Path(env_layers)
        elif (ART_DIR / "layers_v1.npz").exists():
            lp = ART_DIR / "layers_v1.npz"
        else:
            lp = ART_DIR / "layers_v0_6_s2only.npz"

        mp = None
        if (ART_DIR / "manifest.json").exists() and lp.name == "layers_v1.npz":
            mp = ART_DIR / "manifest.json"
        elif (ART_DIR / "manifest_v0_6_s2only.json").exists():
            mp = ART_DIR / "manifest_v0_6_s2only.json"

        op = None
        if (ART_DIR / "overlays_v1_bounds.json").exists() and lp.name == "layers_v1.npz":
            op = ART_DIR / "overlays_v1_bounds.json"
        elif (ART_DIR / "overlays_v0_6_bounds.json").exists():
            op = ART_DIR / "overlays_v0_6_bounds.json"
        return lp, mp, op

    def load(self) -> None:
        t0 = time.perf_counter()
        lp, mp, op = self.resolve_artifacts()
        if not lp.exists():
            raise RuntimeError(f"Layers artifact not found: {lp}")
        self.layers_path = lp
        self.cfg = load_config(CFG_PATH)
        self.layers = load_layers(lp)

        aff = self.layers["affine"]
        self.affine = tuple(float(x) for x in aff[:6])
        self.h, self.w = self.layers["dem"].shape
        self.cell_size_m = abs(self.affine[0])

        if mp and mp.exists():
            self.manifest = json.loads(mp.read_text(encoding="utf-8"))
        self.data_version = str(self.manifest.get("version", lp.stem))
        self.test_evaluated = bool(self.manifest.get("test_evaluated", False))

        if op and op.exists():
            raw_ov = json.loads(op.read_text(encoding="utf-8"))
            self.overlays = {}
            for key in ("p_zherep", "unc_ens"):
                if key in raw_ov and (ART_DIR / raw_ov[key]["file"]).exists():
                    self.overlays[key] = {
                        "url": f"/overlays/{raw_ov[key]['file']}",
                        "file": raw_ov[key]["file"],
                        "leaflet_bounds_4326": raw_ov[key]["leaflet_bounds_4326"],
                        "size_kb": raw_ov[key].get("size_kb"),
                    }

        counts = np.bincount(self.layers["component_id"].ravel())
        counts[0] = 0
        self.main_comp = int(np.argmax(counts))

        for m in ("tobler", "esa", "ml"):
            self.graphs[m] = build_graph(self.layers, self.cfg, mode=m, theta_per_hour=0.0)

        # Прогрев Numba JIT на короткой паре внутри основной компоненты
        g_ml = self.graphs["ml"]
        s_w = (
            snap_to_passable(295, 469, self.layers["component_id"], self.main_comp, cell_size_m=self.cell_size_m)
            if (0 <= 295 < self.h and 0 <= 469 < self.w)
            else None
        )
        g_w = (
            snap_to_passable(298, 472, self.layers["component_id"], self.main_comp, cell_size_m=self.cell_size_m)
            if (0 <= 298 < self.h and 0 <= 472 < self.w)
            else None
        )
        if s_w is None or g_w is None:
            comp_cells = np.argwhere(self.layers["component_id"] == self.main_comp)
            if len(comp_cells) == 0:
                raise RuntimeError("No passable cells found in layers artifact")
            p_start = comp_cells[0]
            p_goal = comp_cells[min(len(comp_cells) - 1, 1)]
            s_w = (int(p_start[0]), int(p_start[1]), 0.0)
            g_w = (int(p_goal[0]), int(p_goal[1]), 0.0)
        astar_search(
            g_ml["edge_cost"], s_w[0], s_w[1], g_w[0], g_w[1],
            float(g_ml["cell_size_m"]), float(g_ml["eta_min"]), float(g_ml["max_speed_ms"]),
        )

        self.to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32635", always_xy=True)
        self.to_wgs = Transformer.from_crs("EPSG:32635", "EPSG:4326", always_xy=True)

        x_min = self.affine[2]
        y_max = self.affine[5]
        x_max = x_min + self.w * self.affine[0]
        y_min = y_max + self.h * self.affine[4]
        w_lon, s_lat = self.to_wgs.transform(x_min, y_min)
        e_lon, n_lat = self.to_wgs.transform(x_max, y_max)
        self.bbox_4326 = [[round(s_lat, 6), round(w_lon, 6)], [round(n_lat, 6), round(e_lon, 6)]]

        self.presets = []
        for p in PRESET_RC:
            sr_p, sc_p = p["start"]
            gr_p, gc_p = p["goal"]
            if 0 <= sr_p < self.h and 0 <= sc_p < self.w and 0 <= gr_p < self.h and 0 <= gc_p < self.w:
                s_ll = self.rc_to_latlon(sr_p, sc_p)
                g_ll = self.rc_to_latlon(gr_p, gc_p)
                self.presets.append({"id": p["id"], "label": p["label"], "start": s_ll, "goal": g_ll})

        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(f"[STARTUP OK] {self.data_version} ({lp.name}), grid=({self.h}x{self.w}), test_evaluated={self.test_evaluated}, warmup={dt_ms:.0f} ms")

    def rc_to_lonlat(self, r: int | float, c: int | float) -> tuple[float, float]:
        x = self.affine[2] + (float(c) + 0.5) * self.affine[0]
        y = self.affine[5] + (float(r) + 0.5) * self.affine[4]
        lon, lat = self.to_wgs.transform(x, y)
        return float(lon), float(lat)

    def rc_to_latlon(self, r: int | float, c: int | float) -> list[float]:
        lon, lat = self.rc_to_lonlat(r, c)
        return [round(lat, 6), round(lon, 6)]

    def latlon_to_rc(self, lat: float, lon: float) -> tuple[int, int]:
        x, y = self.to_utm.transform(float(lon), float(lat))
        c = int(math.floor((x - self.affine[2]) / self.affine[0]))
        r = int(math.floor((y - self.affine[5]) / self.affine[4]))
        return r, c


state = RouterState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state.load()
    yield


app = FastAPI(title="Chornohora Off-Trail Router", version="0.6", lifespan=lifespan)
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _sanitize_non_finite(obj: object) -> object:
    """Рекурсивно заменить NaN/Inf на строки, чтобы JSONResponse(allow_nan=False) не падал с 500."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_non_finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_non_finite(v) for v in obj]
    return obj


@app.exception_handler(RequestValidationError)
async def _validation_exception_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
    safe_detail = _sanitize_non_finite(jsonable_encoder(exc.errors()))
    return JSONResponse(status_code=422, content={"detail": safe_detail})


def _fmt_hm(time_min: float) -> str:
    hrs = int(time_min // 60)
    mins = int(round(time_min % 60))
    if mins == 60:
        hrs += 1
        mins = 0
    return f"{hrs}ч {mins:02d}м"


def _compute_single_route(
    mode: Literal["tobler", "esa", "ml"],
    sr: int,
    sc: int,
    gr: int,
    gc: int,
    s_snap_m: float,
    g_snap_m: float,
    theta_per_hour: float,
) -> dict:
    layers = state.layers
    cfg = state.cfg
    comp_id = layers["component_id"]

    # O(1) проверка связности
    if int(comp_id[sr, sc]) != int(comp_id[gr, gc]) or int(comp_id[sr, sc]) == 0:
        return {
            "mode": mode,
            "reachable": False,
            "reason": "Точки лежат в разных несвязных участках проходимой карты (разделены обрывами/озёрами/склонами > 35°).",
            "snap_start_m": round(s_snap_m, 1),
            "snap_goal_m": round(g_snap_m, 1),
            "data_version": state.data_version,
        }

    if mode == "ml" and theta_per_hour > 0.0:
        graph = build_graph(layers, cfg, mode="ml", theta_per_hour=theta_per_hour)
    else:
        graph = state.graphs[mode]

    t0 = time.perf_counter()
    raw_cost_s, r_arr, c_arr, expanded = astar_search(
        graph["edge_cost"], sr, sc, gr, gc,
        float(graph["cell_size_m"]), float(graph["eta_min"]), float(graph["max_speed_ms"]),
    )
    astar_ms = (time.perf_counter() - t0) * 1000.0
    if not np.isfinite(raw_cost_s) or len(r_arr) == 0:
        return {
            "mode": mode,
            "reachable": False,
            "reason": "Путь не найден.",
            "snap_start_m": round(s_snap_m, 1),
            "snap_goal_m": round(g_snap_m, 1),
            "data_version": state.data_version,
        }

    sm_r, sm_c, sm_cost_s = smooth_route_supercover(r_arr, c_arr, graph["edge_cost"], layers, graph, cfg)
    st = compute_route_stats(r_arr, c_arr, sm_r, sm_c, raw_cost_s, sm_cost_s, layers, state.cell_size_m)

    # Флаги и рисковые сегменты по SPEC_v3 §6
    w_cfg = cfg.get("warnings", {})
    low_obs_thr = float(w_cfg.get("low_clear_obs_threshold", 3))
    high_unc_thr = float(w_cfg.get("high_uncertainty_threshold", 0.15))
    steep_thr = float(w_cfg.get("steep_slope_warning_deg", 25.0))

    trail_road = layers["trail"].astype(np.bool_) | layers["road"].astype(np.bool_)
    subalp = layers["subalpine"].astype(np.bool_)
    p_z = layers["p_zherep"]
    unc = layers["unc_ens"]
    clear_obs = layers["clear_obs"]
    slope_max = layers["slope_max"]
    water = layers["water"].astype(np.bool_)
    major_river = layers["major_river"].astype(np.bool_)
    protected = layers["protected"].astype(np.bool_)
    dem = layers["dem"]

    eff_p = np.where(subalp & (~trail_road), p_z, 0.0)
    eff_u = np.where(subalp & (~trail_road), unc, 0.0)

    zherep_p50_m = 0.0
    high_unc_m = 0.0
    steep_gt25_m = 0.0
    seg_features = []

    raw_lonlat = [state.rc_to_lonlat(int(r), int(c)) for r, c in zip(r_arr, c_arr)]
    cur_kind = None
    cur_coords: list[list[float]] = []

    for i in range(len(r_arr) - 1):
        r0, c0 = int(r_arr[i]), int(c_arr[i])
        r1, c1 = int(r_arr[i + 1]), int(c_arr[i + 1])
        step_m = math.hypot(float(r1 - r0), float(c1 - c0)) * state.cell_size_m

        is_tr = bool(trail_road[r0, c0] or trail_road[r1, c1])
        p_mid = 0.5 * float(eff_p[r0, c0] + eff_p[r1, c1])
        u_mid = 0.5 * float(eff_u[r0, c0] + eff_u[r1, c1])
        sl_mid = max(float(slope_max[r0, c0]), float(slope_max[r1, c1]))
        is_w = bool((water[r1, c1] or water[r0, c0]) and not is_tr)

        if p_mid >= 0.5:
            zherep_p50_m += step_m
        if u_mid >= high_unc_thr:
            high_unc_m += step_m
        if sl_mid > steep_thr and not is_tr:
            steep_gt25_m += step_m

        if is_tr:
            kind = "trail"
        elif p_mid >= 0.5:
            kind = "zherep"
        elif u_mid >= high_unc_thr:
            kind = "high_unc"
        elif is_w:
            kind = "water"
        elif sl_mid > steep_thr:
            kind = "steep"
        else:
            kind = "offtrail"

        p0 = [round(raw_lonlat[i][0], 6), round(raw_lonlat[i][1], 6)]
        p1 = [round(raw_lonlat[i + 1][0], 6), round(raw_lonlat[i + 1][1], 6)]
        if kind != cur_kind:
            if cur_coords:
                seg_features.append(
                    {"type": "Feature", "properties": {"kind": cur_kind}, "geometry": {"type": "LineString", "coordinates": cur_coords}}
                )
            cur_kind = kind
            cur_coords = [p0, p1]
        else:
            cur_coords.append(p1)
    if cur_coords:
        seg_features.append(
            {"type": "Feature", "properties": {"kind": cur_kind}, "geometry": {"type": "LineString", "coordinates": cur_coords}}
        )

    smooth_coords_3d = []
    for r, c in zip(sm_r, sm_c):
        lon, lat = state.rc_to_lonlat(int(r), int(c))
        smooth_coords_3d.append([round(lon, 6), round(lat, 6), round(float(dem[int(r), int(c)]), 1)])

    # Компактный профиль высот (~100 точек)
    n_raw = len(r_arr)
    idx_prof = np.arange(n_raw) if n_raw <= 100 else np.unique(np.round(np.linspace(0, n_raw - 1, 100)).astype(int))
    profile = [
        {
            "d_km": round(float(st["dists_km_arr"][i]), 3),
            "h_m": round(float(st["elevs_m_arr"][i]), 1),
            "on_trail": bool(st["on_trail_arr"][i]),
            "p_zherep": round(float(eff_p[int(r_arr[i]), int(c_arr[i])]), 3),
            "unc_ens": round(float(eff_u[int(r_arr[i]), int(c_arr[i])]), 3),
        }
        for i in idx_prof
    ]

    t_min = float(st["smooth_time_min"])
    t_lo = t_min * 0.75
    t_hi = t_min * 1.30
    raw_clear = clear_obs[r_arr, c_arr]

    return {
        "mode": mode,
        "theta_per_hour": theta_per_hour,
        "reachable": True,
        "data_version": state.data_version,
        "distance_km": round(float(st["smooth_distance_km"]), 2),
        "time_min": round(t_min, 1),
        "time_str": _fmt_hm(t_min),
        "time_range_str": f"{_fmt_hm(t_lo)} – {_fmt_hm(t_hi)}",
        "ascent_m": round(float(st["ascent_m"])),
        "descent_m": round(float(st["descent_m"])),
        "astar_ms": round(astar_ms, 1),
        "expanded_nodes": int(expanded),
        "nodes_raw_smooth": [int(st["n_raw_points"]), int(st["n_smooth_points"])],
        "snap_start_m": round(s_snap_m, 1),
        "snap_goal_m": round(g_snap_m, 1),
        "flags": {
            "trail_pct": round(float(st["trail_pct"]), 1),
            "offtrail_pct": round(max(0.0, 100.0 - float(st["trail_pct"])), 1),
            "zherep_p50_m": round(zherep_p50_m, 0),
            "mean_p_zherep": round(float(np.mean(eff_p[r_arr, c_arr])), 4),
            "max_unc_ens": round(float(np.max(eff_u[r_arr, c_arr])), 4),
            "high_unc_m": round(high_unc_m, 0),
            "min_clear_obs": float(np.min(raw_clear)),
            "low_clear_obs_px": int((raw_clear < low_obs_thr).sum()),
            "max_slope_deg": round(float(st["max_slope_deg"]), 1),
            "steep_gt25_m": round(steep_gt25_m, 0),
            "water_crossings": int(st["water_crossings"]),
            "touches_major_river": bool(np.any(major_river[r_arr, c_arr])),
            "touches_protected": bool(np.any(protected[r_arr, c_arr])),
        },
        "geojson": {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"kind": "route_smooth", "mode": mode},
                    "geometry": {"type": "LineString", "coordinates": smooth_coords_3d},
                },
                *seg_features,
            ],
        },
        "profile": profile,
    }


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "data_version": state.data_version,
        "test_evaluated": state.test_evaluated,
        "grid": [state.h, state.w],
        "modes": ["tobler", "esa", "ml", "both"],
    }


@app.get("/meta")
def meta() -> dict:
    return {
        "data_version": state.data_version,
        "test_evaluated": state.test_evaluated,
        "layers_file": state.layers_path.name if state.layers_path else None,
        "grid": [state.h, state.w],
        "bbox_4326": state.bbox_4326,
        "overlays": state.overlays,
        "presets": state.presets,
        "warnings_config": state.cfg.get("warnings", {}),
        "disclaimer": DISCLAIMER_TEXT,
    }


@app.get("/overlays/{filename}")
def get_overlay(filename: str) -> FileResponse:
    if Path(filename).name != filename or not filename.endswith(".png"):
        raise HTTPException(status_code=400, detail="Invalid overlay filename")
    allowed = {v["file"] for v in state.overlays.values()}
    if filename not in allowed:
        raise HTTPException(status_code=404, detail="Overlay not found")
    path = ART_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Overlay file missing")
    return FileResponse(path, media_type="image/png")


@app.post("/route")
def route(req: RouteRequest) -> dict:
    sr0, sc0 = state.latlon_to_rc(req.start[0], req.start[1])
    gr0, gc0 = state.latlon_to_rc(req.goal[0], req.goal[1])
    if not (0 <= sr0 < state.h and 0 <= sc0 < state.w):
        raise HTTPException(status_code=400, detail="Точка A находится за пределами рабочей сетки Черногоры.")
    if not (0 <= gr0 < state.h and 0 <= gc0 < state.w):
        raise HTTPException(status_code=400, detail="Точка B находится за пределами рабочей сетки Черногоры.")

    comp_id = state.layers["component_id"]
    s_sn = snap_to_passable(sr0, sc0, comp_id, state.main_comp, max_radius=20, cell_size_m=state.cell_size_m)
    g_sn = snap_to_passable(gr0, gc0, comp_id, state.main_comp, max_radius=20, cell_size_m=state.cell_size_m)
    if s_sn is None or g_sn is None:
        return {
            "mode": req.mode,
            "reachable": False,
            "reason": "Точка A или B находится слишком далеко от проходимого массива (рядом обрывы, озёра или склон > 35°).",
            "data_version": state.data_version,
        }

    sr, sc, s_snap_m = s_sn
    gr, gc, g_snap_m = g_sn
    s_snap_m = float(s_snap_m)
    g_snap_m = float(g_snap_m)

    if req.mode == "both":
        esa_res = _compute_single_route("esa", sr, sc, gr, gc, s_snap_m, g_snap_m, 0.0)
        ml_res = _compute_single_route("ml", sr, sc, gr, gc, s_snap_m, g_snap_m, req.theta_per_hour)
        cmp = {}
        if esa_res.get("reachable") and ml_res.get("reachable"):
            cmp = {
                "delta_dist_km": round(ml_res["distance_km"] - esa_res["distance_km"], 2),
                "delta_time_min": round(ml_res["time_min"] - esa_res["time_min"], 1),
                "zherep_avoided_m": round(esa_res["flags"]["zherep_p50_m"] - ml_res["flags"]["zherep_p50_m"], 0),
            }
        return {
            "mode": "both",
            "reachable": bool(esa_res.get("reachable") and ml_res.get("reachable")),
            "data_version": state.data_version,
            "snapped_start": state.rc_to_latlon(sr, sc),
            "snapped_goal": state.rc_to_latlon(gr, gc),
            "esa": esa_res,
            "ml": ml_res,
            "comparison": cmp,
        }

    single = _compute_single_route(req.mode, sr, sc, gr, gc, s_snap_m, g_snap_m, req.theta_per_hour)
    single["snapped_start"] = state.rc_to_latlon(sr, sc)
    single["snapped_goal"] = state.rc_to_latlon(gr, gc)
    return single


@app.post("/gpx")
def export_gpx(req: GpxRequest) -> Response:
    gpx = gpxpy.gpx.GPX()
    gpx.name = req.name
    trk = gpxpy.gpx.GPXTrack(name=req.name)
    gpx.tracks.append(trk)
    seg = gpxpy.gpx.GPXTrackSegment()
    trk.segments.append(seg)
    for pt in req.coordinates:
        if len(pt) < 2:
            raise HTTPException(status_code=400, detail="Each coordinate must be [lon, lat] or [lon, lat, ele]")
        lon, lat = float(pt[0]), float(pt[1])
        ele = float(pt[2]) if len(pt) >= 3 else None
        if not (math.isfinite(lon) and math.isfinite(lat)) or (ele is not None and not math.isfinite(ele)):
            raise HTTPException(status_code=400, detail="GPX coordinates must be finite numbers")
        if not (-180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0):
            raise HTTPException(status_code=400, detail="GPX coordinate out of WGS84 range")
        seg.points.append(gpxpy.gpx.GPXTrackPoint(latitude=lat, longitude=lon, elevation=ele))

    xml = gpx.to_xml()
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", req.name).strip("_") or "route"
    return Response(
        content=xml,
        media_type="application/gpx+xml",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}.gpx"'},
    )
