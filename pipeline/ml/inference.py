"""Инференс субальпийской карты (0% Eval-Serving Skew) и пространственный sanity-check.

P_zherep вычисляется из полной модели CatBoost (RawFormulaVal -> OOFPlattCalibrator -> Saerens),
точно так же, как на закрытом тесте. Виртуальные ансамбли SGLD (count=10) используются строго для
оценки эпистемической неопределённости unc_ens = std(p_ens, ddof=1).
В sanity-check дополнительно включён срез освещённости (cos_i < 0.70 — тени северных каров).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from pipeline.ml.cv import TrainSuiteResult
from pipeline.ml.dataset import SUBALPINE_MIN_M
from pipeline.ml.models import VIRTUAL_ENSEMBLES_COUNT

SHADOW_COS_I_THRESHOLD: float = 0.70


def predict_subalpine_map(
    suite: TrainSuiteResult,
    *,
    pi_real: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Построить растры p_zherep, unc_ens, clear_obs и диагностику по высотам, ESA и теням (cos_i)."""
    features = suite.features
    active_cols = suite.active_cols
    shape = (int(suite.dem_profile["height"]), int(suite.dem_profile["width"]))
    subalpine = features["dem"] >= SUBALPINE_MIN_M
    n_sub = int(subalpine.sum())

    print(
        f"\nSubalpine inference ({n_sub:,} px): full-model P_zherep + "
        f"SGLD virtual ensembles (count={VIRTUAL_ENSEMBLES_COUNT}) -> unc_ens ..."
    )
    X_grid_sub = np.column_stack([features[col][subalpine] for col in active_cols]).astype(np.float32)

    # 1. Вероятность P_zherep строго от полной модели -> 0% Eval-Serving Skew
    raw_margins = suite.final_cb.predict_raw_margins(X_grid_sub)
    p_sub = suite.calibrator.predict_proba(raw_margins, pi_real=pi_real)

    # 2. Эпистемическая неопределённость unc_ens по виртуальным ансамблям SGLD
    ve_margins = suite.final_cb.predict_virtual_ensemble_margins(X_grid_sub, count=VIRTUAL_ENSEMBLES_COUNT)
    p_ens = suite.calibrator.predict_proba(ve_margins, pi_real=pi_real)
    unc_sub = p_ens.std(axis=1, ddof=1)

    p_zherep = np.zeros(shape, dtype=np.float32)
    unc_ens = np.zeros(shape, dtype=np.float32)
    p_zherep[subalpine] = p_sub.astype(np.float32)
    unc_ens[subalpine] = unc_sub.astype(np.float32)
    clear_obs = features["clear_obs"].astype(np.float32)

    if np.isnan(p_zherep).any() or np.isnan(unc_ens).any() or np.isnan(clear_obs).any():
        raise ValueError("NaN detected in predicted subalpine rasters")

    p_s = p_zherep[subalpine]
    u_s = unc_ens[subalpine]
    d_s = features["dem"][subalpine]
    t_s = features["esa_frac_10"][subalpine]
    g_s = features["esa_frac_30"][subalpine]
    b_s = features["esa_frac_60"][subalpine]
    cos_i_s = features["cos_i"][subalpine]

    map_global = {
        "subalpine_px": n_sub,
        "share_p_ge_05": round(float((p_s >= 0.5).mean()), 4),
        "share_p_ge_08": round(float((p_s >= 0.8).mean()), 4),
        "mean_p": round(float(p_s.mean()), 4),
        "mean_unc": round(float(u_s.mean()), 4),
        "unc_p50": round(float(np.percentile(u_s, 50)), 4),
        "unc_p95": round(float(np.percentile(u_s, 95)), 4),
        "unc_p99": round(float(np.percentile(u_s, 99)), 4),
        "unc_max": round(float(u_s.max()), 4),
        "share_unc_ge_015": round(float((u_s >= 0.15).mean()), 4),
        "clear_obs_min": float(clear_obs[subalpine].min()),
        "clear_obs_p50": float(np.median(clear_obs[subalpine])),
    }

    elev_rows: list[dict[str, Any]] = []
    for lbl, lo, hi in [
        ("1200-1400 m", 1200, 1400),
        ("1400-1500 m", 1400, 1500),
        ("1500-1650 m", 1500, 1650),
        ("1650-1850 m", 1650, 1850),
        (">=1850 m", 1850, 3000),
    ]:
        m = (d_s >= lo) & (d_s < hi)
        if m.any():
            elev_rows.append(
                {
                    "belt": lbl,
                    "px": int(m.sum()),
                    "mean_p": round(float(p_s[m].mean()), 4),
                    "p>=0.5": round(float((p_s[m] >= 0.5).mean()), 4),
                    "p>=0.8": round(float((p_s[m] >= 0.8).mean()), 4),
                    "mean_unc": round(float(u_s[m].mean()), 4),
                }
            )

    esa_rows: list[dict[str, Any]] = []
    for lbl, m in [
        ("ESA Tree (10) >= 0.8", t_s >= 0.8),
        ("ESA Grass (30) >= 0.8", g_s >= 0.8),
        ("ESA Bare/Scree (60) >= 0.5", b_s >= 0.5),
    ]:
        if m.any():
            esa_rows.append(
                {
                    "stratum": lbl,
                    "px": int(m.sum()),
                    "mean_p": round(float(p_s[m].mean()), 4),
                    "p>=0.5": round(float((p_s[m] >= 0.5).mean()), 4),
                    "p>=0.8": round(float((p_s[m] >= 0.8).mean()), 4),
                    "mean_unc": round(float(u_s[m].mean()), 4),
                }
            )
        else:
            esa_rows.append({"stratum": lbl, "px": 0, "mean_p": None, "p>=0.5": None, "p>=0.8": None, "mean_unc": None})

    # Срез освещённости (тени северных каров: cos_i < 0.70) — контроль поведения без ручной разметки теней
    illum_rows: list[dict[str, Any]] = []
    for lbl, m in [
        (f"Shadow / steep N-aspect (cos_i < {SHADOW_COS_I_THRESHOLD:.2f})", cos_i_s < SHADOW_COS_I_THRESHOLD),
        (f"Sunlit / normal (cos_i >= {SHADOW_COS_I_THRESHOLD:.2f})", cos_i_s >= SHADOW_COS_I_THRESHOLD),
    ]:
        if m.any():
            illum_rows.append(
                {
                    "stratum": lbl,
                    "px": int(m.sum()),
                    "mean_p": round(float(p_s[m].mean()), 4),
                    "p>=0.5": round(float((p_s[m] >= 0.5).mean()), 4),
                    "p>=0.8": round(float((p_s[m] >= 0.8).mean()), 4),
                    "mean_unc": round(float(u_s[m].mean()), 4),
                    "unc_p95": round(float(np.percentile(u_s[m], 95)), 4),
                }
            )
        else:
            illum_rows.append(
                {
                    "stratum": lbl,
                    "px": 0,
                    "mean_p": None,
                    "p>=0.5": None,
                    "p>=0.8": None,
                    "mean_unc": None,
                    "unc_p95": None,
                }
            )

    print(
        f"\n=== 7. SUBALPINE BELT SANITY CHECK ({suite.feature_set}) ===\n"
        f"p>=0.5: {map_global['share_p_ge_05']:.1%} | p>=0.8: {map_global['share_p_ge_08']:.1%} | "
        f"mean(p)={map_global['mean_p']:.3f} | unc p50/p95/p99={map_global['unc_p50']:.3f}/"
        f"{map_global['unc_p95']:.3f}/{map_global['unc_p99']:.3f} | unc>=0.15: {map_global['share_unc_ge_015']:.1%}"
    )
    print("By elevation belt:")
    print(pd.DataFrame(elev_rows).to_string(index=False))
    print("By ESA class:")
    print(pd.DataFrame(esa_rows).to_string(index=False))
    print("By illumination (shadow check):")
    print(pd.DataFrame(illum_rows).to_string(index=False))

    sanity = {
        "global": map_global,
        "by_elevation": elev_rows,
        "by_esa": esa_rows,
        "by_illumination": illum_rows,
    }
    return p_zherep, unc_ens, clear_obs, sanity
