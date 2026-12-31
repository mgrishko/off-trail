"""Статистические метрики, оценка Олофссона (2014), тест Макнемара, блочный бутстреп и reliability CI."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.stats import binomtest, spearmanr
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    fbeta_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

EPS: float = 1e-6
DEFAULT_SEED: int = 42


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% доверительный интервал Уилсона для биномиальной доли k/n."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def olofsson_prevalence(
    y_true: np.ndarray,
    strata: np.ndarray,
    stratum_weights: Mapping[str, float],
) -> tuple[float, float]:
    """Оценка реальной доли класса 1 (pi_real) и SE по стратифицированным весам Olofsson et al. (2014).

    Веса перенормируются по фактически представленным стратам (актуально при n < 150).
    """
    y_arr = np.asarray(y_true, dtype=np.float64)
    s_arr = np.asarray(strata)
    present = [s for s in np.unique(s_arr) if s in stratum_weights and stratum_weights[s] > 0]
    w_sum = sum(float(stratum_weights[s]) for s in present)
    if w_sum <= 0.0:
        raise ValueError("No valid stratum weights for Olofsson prevalence")

    pi_hat = 0.0
    var_hat = 0.0
    for s in present:
        w = float(stratum_weights[s]) / w_sum
        ys = y_arr[s_arr == s]
        n_h = len(ys)
        if n_h == 0:
            continue
        p_h = float(ys.mean())
        pi_hat += w * p_h
        if n_h > 1:
            var_hat += (w * w) * (p_h * (1.0 - p_h)) / (n_h - 1)
    return float(pi_hat), float(math.sqrt(max(0.0, var_hat)))


def build_olofsson_sample_weights(
    strata: np.ndarray,
    stratum_weights: Mapping[str, float],
) -> np.ndarray:
    """Построить пообъектные design-веса страт (Olofsson et al., 2014), нормированные на среднее 1.0."""
    s_arr = np.asarray(strata)
    if len(s_arr) == 0:
        return np.empty(0, dtype=np.float64)

    raw = np.empty(len(s_arr), dtype=np.float64)
    for idx, st in enumerate(s_arr):
        key = str(st)
        w = float(stratum_weights.get(key, 0.0))
        if w <= 0.0:
            raise ValueError(f"Missing or non-positive Olofsson stratum weight for stratum {key!r}")
        raw[idx] = w
    return raw * (len(raw) / float(raw.sum()))


def mcnemar_exact_p(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, float | int]:
    """Точный тест Макнемара по несогласным парам ошибок (b = A прав / B ошибся, c = A ошибся / B прав)."""
    yt = np.asarray(y_true, dtype=int)
    a_ok = np.asarray(pred_a, dtype=int) == yt
    b_ok = np.asarray(pred_b, dtype=int) == yt
    b = int((a_ok & (~b_ok)).sum())
    c = int(((~a_ok) & b_ok).sum())
    n_disc = b + c
    pval = float(binomtest(b, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return {"b_a_only": b, "c_b_only": c, "n_discordant": n_disc, "p_exact": round(pval, 6)}


def compute_metrics(
    y: np.ndarray,
    probs: np.ndarray | None,
    preds: np.ndarray,
    *,
    is_binary_only: bool = False,
    include_proper_scoring: bool = True,
    sample_weight: np.ndarray | None = None,
) -> dict[str, float | None]:
    """Рассчитать классификационные и вероятностные метрики (с опциональными весами sample_weight)."""
    yt = np.asarray(y, dtype=int)
    yp = np.asarray(preds, dtype=int)
    sw = np.asarray(sample_weight, dtype=np.float64) if sample_weight is not None else None

    base_rate = float(np.average(yt, weights=sw)) if sw is not None else float(yt.mean())
    out: dict[str, float | None] = {
        "base_rate": round(base_rate, 4),
        "recall": round(float(recall_score(yt, yp, sample_weight=sw, zero_division=0)), 4),
        "precision": round(float(precision_score(yt, yp, sample_weight=sw, zero_division=0)), 4),
        "f2": round(float(fbeta_score(yt, yp, beta=2, sample_weight=sw, zero_division=0)), 4),
    }
    if is_binary_only or probs is None:
        out.update({"pr_auc": None, "roc_auc": None, "log_loss": None, "brier": None})
        return out

    p = np.clip(np.asarray(probs, dtype=np.float64), EPS, 1.0 - EPS)
    has_both = len(np.unique(yt)) >= 2
    out["pr_auc"] = round(float(average_precision_score(yt, p, sample_weight=sw)), 4) if has_both else None
    out["roc_auc"] = round(float(roc_auc_score(yt, p, sample_weight=sw)), 4) if has_both else None

    if include_proper_scoring:
        out["log_loss"] = round(float(log_loss(yt, p, labels=[0, 1], sample_weight=sw)), 4)
        out["brier"] = round(float(brier_score_loss(yt, p, sample_weight=sw)), 4)
    else:
        out["log_loss"] = None
        out["brier"] = None
    return out


def block_bootstrap_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    blocks: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = DEFAULT_SEED,
    threshold: float = 0.5,
    sample_weight: np.ndarray | None = None,
) -> dict[str, list[float]]:
    """Блочный бутстреп 95% CI (2.5%, 97.5%) для PR-AUC, ROC-AUC и F2 с поддержкой sample_weight."""
    yt = np.asarray(y_true, dtype=int)
    pr = np.asarray(probs, dtype=np.float64)
    bl = np.asarray(blocks)
    sw = np.asarray(sample_weight, dtype=np.float64) if sample_weight is not None else None
    uniq_b = np.unique(bl)
    idx_by_b = {b: np.where(bl == b)[0] for b in uniq_b}
    rng = np.random.default_rng(seed)

    pr_aucs: list[float] = []
    roc_aucs: list[float] = []
    f2s: list[float] = []
    for _ in range(n_boot):
        samp_b = rng.choice(uniq_b, size=len(uniq_b), replace=True)
        idx = np.concatenate([idx_by_b[b] for b in samp_b])
        yb = yt[idx]
        if len(np.unique(yb)) < 2:
            continue
        pb = pr[idx]
        sw_b = sw[idx] if sw is not None else None
        pr_aucs.append(float(average_precision_score(yb, pb, sample_weight=sw_b)))
        roc_aucs.append(float(roc_auc_score(yb, pb, sample_weight=sw_b)))
        f2s.append(float(fbeta_score(yb, (pb >= threshold).astype(int), beta=2, sample_weight=sw_b, zero_division=0)))

    def q95(vals: list[float]) -> list[float]:
        if not vals:
            return [0.0, 0.0]
        return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]

    return {
        "pr_auc_ci95": q95(pr_aucs),
        "roc_auc_ci95": q95(roc_aucs),
        "f2_ci95": q95(f2s),
        "n_valid_boot": [len(pr_aucs)],
    }


def reliability_bins(
    y: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 5,
    *,
    blocks: np.ndarray | None = None,
    sample_weight: np.ndarray | None = None,
    n_boot: int = 400,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """5-биновая reliability-таблица с 95% доверительным интервалом (блочный бутстреп / Уилсон)."""
    yt = np.asarray(y, dtype=np.float64)
    pr = np.asarray(probs, dtype=np.float64)
    bl = np.asarray(blocks) if blocks is not None else None
    sw = np.asarray(sample_weight, dtype=np.float64) if sample_weight is not None else None
    rng = np.random.default_rng(seed)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        m = ((pr >= lo) & (pr <= hi)) if i == n_bins - 1 else ((pr >= lo) & (pr < hi))
        cnt = int(m.sum())
        if cnt == 0:
            rows.append(
                {
                    "bin": f"[{lo:.1f}, {hi:.1f}{']' if i == n_bins - 1 else ')'}",
                    "n": 0,
                    "mean_pred": None,
                    "emp_rate": None,
                    "emp_rate_ci95": None,
                }
            )
            continue

        yb = yt[m]
        pb = pr[m]
        wb = sw[m] if sw is not None else None
        mean_pred = float(np.average(pb, weights=wb)) if wb is not None else float(pb.mean())
        emp_rate = float(np.average(yb, weights=wb)) if wb is not None else float(yb.mean())

        ci95: list[float]
        if bl is not None and cnt >= 5:
            bl_m = bl[m]
            uniq_b = np.unique(bl_m)
            if len(uniq_b) >= 3:
                idx_by_b = {b: np.where(bl_m == b)[0] for b in uniq_b}
                boot_rates: list[float] = []
                for _ in range(n_boot):
                    samp_b = rng.choice(uniq_b, size=len(uniq_b), replace=True)
                    idx = np.concatenate([idx_by_b[b] for b in samp_b])
                    if wb is not None:
                        boot_rates.append(float(np.average(yb[idx], weights=wb[idx])))
                    else:
                        boot_rates.append(float(yb[idx].mean()))
                ci95 = [
                    round(float(np.percentile(boot_rates, 2.5)), 4),
                    round(float(np.percentile(boot_rates, 97.5)), 4),
                ]
            else:
                w_lo, w_hi = wilson_ci(int(round(emp_rate * cnt)), cnt)
                ci95 = [round(w_lo, 4), round(w_hi, 4)]
        else:
            w_lo, w_hi = wilson_ci(int(round(emp_rate * cnt)), cnt)
            ci95 = [round(w_lo, 4), round(w_hi, 4)]

        rows.append(
            {
                "bin": f"[{lo:.1f}, {hi:.1f}{']' if i == n_bins - 1 else ')'}",
                "n": cnt,
                "mean_pred": round(mean_pred, 4),
                "emp_rate": round(emp_rate, 4),
                "emp_rate_ci95": ci95,
            }
        )
    return rows


def analyze_mixed_density_bins(hits_0_to_9: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    """Разбор согласованности откалиброванной P_zherep с фактической долей покрытия hits/9 (0..9)."""
    hits = np.asarray(hits_0_to_9, dtype=int)
    pr = np.asarray(probs, dtype=np.float64)
    cover = hits.astype(np.float64) / 9.0

    bucket_specs = [
        ("0/9_pure_neg", hits == 0),
        ("1_4/9_mixed_neg", (hits >= 1) & (hits <= 4)),
        ("5_8/9_mixed_pos", (hits >= 5) & (hits <= 8)),
        ("9/9_pure_pos", hits == 9),
    ]
    buckets: list[dict[str, Any]] = []
    for name, mask in bucket_specs:
        cnt = int(mask.sum())
        buckets.append(
            {
                "bucket": name,
                "n": cnt,
                "mean_true_cover": round(float(cover[mask].mean()), 4) if cnt else None,
                "mean_pred_prob": round(float(pr[mask].mean()), 4) if cnt else None,
                "pred_pos_rate": round(float((pr[mask] >= 0.5).mean()), 4) if cnt else None,
            }
        )

    rho: float | None = None
    pval: float | None = None
    if len(hits) >= 3 and len(np.unique(hits)) >= 2 and len(np.unique(pr)) >= 2:
        sp = spearmanr(cover, pr)
        if np.isfinite(sp.statistic):
            rho = round(float(sp.statistic), 4)
            pval = round(float(sp.pvalue), 6)

    return {
        "buckets": buckets,
        "spearman_rho": rho,
        "spearman_p": pval,
    }
