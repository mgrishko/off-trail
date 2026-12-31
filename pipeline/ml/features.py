"""Единый реестр признаков ML (SPEC_v3 §3) и runtime-гарды против утечек и 20м stdDev.

Знаковая конвенция осенних фенологических дельт:
  dNDVI = NDVI_aut_mean - NDVI_sum_mean
  dNDMI = NDMI_aut_mean - NDMI_sum_mean
Отрицательные значения отражают осеннее увядание/сброс листвы (черничники, трава, ольха),
тогда как значения около нуля характерны для вечнозелёных хвойных (Pinus mugo, Picea abies).
"""

from __future__ import annotations

from collections.abc import Sequence

FORBIDDEN_ML_FEATURES: frozenset[str] = frozenset({"clear_obs"})
FORBIDDEN_20M_STD_PREFIXES: tuple[str, ...] = ("B5", "B6", "B7", "B8A", "B11", "B12", "NDMI")

# Строго по SPEC_v3.md (clear_obs исключён из ML-признаков!)
FABDEM_COLS: list[str] = ["dem", "slope_deg", "aspect_sin", "aspect_cos", "cos_i"]

S2_SUM_MEAN_COLS: list[str] = [
    "B2_mean",
    "B3_mean",
    "B4_mean",
    "B8_mean",
    "NDVI_sum_mean",
    "B5_mean",
    "B6_mean",
    "B7_mean",
    "B8A_mean",
    "B11_mean",
    "B12_mean",
    "NDMI_sum_mean",
]

# Текстура stdDev считается строго по 10-метровым каналам Sentinel-2
S2_STD_10M_COLS: list[str] = ["B2_std", "B3_std", "B4_std", "B8_std", "NDVI_sum_std"]

# Осенняя фенология (aut - sum)
S2_AUTUMN_COLS: list[str] = ["NDVI_aut_mean", "NDMI_aut_mean", "dNDVI", "dNDMI"]

S2_ONLY_COLS: list[str] = S2_SUM_MEAN_COLS + S2_STD_10M_COLS + S2_AUTUMN_COLS  # 21 признак
FULL_ML_COLS: list[str] = FABDEM_COLS + S2_ONLY_COLS  # 26 признаков

DIAGNOSTIC_EXTRA_COLS: list[str] = ["clear_obs", "esa_frac_10", "esa_frac_20", "esa_frac_30", "esa_frac_60"]

ABLATION_SETS: list[tuple[str, list[str]]] = [
    ("1. Только FABDEM", FABDEM_COLS),
    ("2. S2 лето (mean)", S2_SUM_MEAN_COLS),
    ("3. S2 лето (mean) + FABDEM", S2_SUM_MEAN_COLS + FABDEM_COLS),
    ("4. + 10м std", S2_SUM_MEAN_COLS + FABDEM_COLS + S2_STD_10M_COLS),
    ("5. + S2 осень (полный)", FULL_ML_COLS),
    ("6. Только S2 (без FABDEM)", S2_ONLY_COLS),
]


def validate_feature_list(cols: Sequence[str]) -> list[str]:
    """Проверить список признаков на отсутствие clear_obs и запрещённых 20-метровых stdDev."""
    out = list(cols)
    for col in out:
        if col in FORBIDDEN_ML_FEATURES:
            raise ValueError(f"Forbidden ML feature detected: {col!r}")
        if col.endswith("_std") and any(col.startswith(pref) for pref in FORBIDDEN_20M_STD_PREFIXES):
            raise ValueError(f"20m stdDev feature is forbidden by SPEC_v3: {col!r}")
    return out


def resolve_feature_cols(feature_set: str) -> list[str]:
    """Вернуть проверенный список признаков для режима 's2_only' или 'full'."""
    if feature_set == "s2_only":
        return validate_feature_list(S2_ONLY_COLS)
    if feature_set == "full":
        return validate_feature_list(FULL_ML_COLS)
    raise ValueError(f"Unsupported feature_set: {feature_set!r} (expected 's2_only' or 'full')")
