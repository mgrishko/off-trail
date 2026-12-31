"""Модели классификации жерепа (ESA Proxy, Rule-based, LogReg, RandomForest, CatBoost SGLD).

Ключевые инженерные гарантии:
  - CatBoost всегда вызывается с allow_writing_files=False (не создаёт каталог catboost_info/);
  - внутренний early-stopping в пространственной CV выбирает валидационный фолд со сдвигом по seed+fold_idx;
  - LogReg подбирает регуляризацию C на внутренней CV для устойчивости к мультиколлинеарности S2;
  - финальный CatBoost обучается с увеличенным бюджетом деревьев (lr=0.025, iterations >= 500) для
    корректной SGLD-сходимости виртуальных ансамблей, а вероятность P_zherep всегда берётся из
    полной модели (RawFormulaVal -> Platt -> Saerens) без Eval-Serving Skew.
"""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import catboost as cb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from pipeline.ml.dataset import SEED
from pipeline.ml.metrics import EPS

RULE_H_MIN: tuple[float, ...] = (1350.0, 1450.0, 1500.0, 1550.0)
RULE_H_MAX: tuple[float, ...] = (1800.0, 1850.0, 1950.0, 2065.0)
RULE_TAU_NDVI: tuple[float, ...] = (0.60, 0.65, 0.70, 0.75, 0.78, 0.80, 0.82, 0.85)
RULE_TAU_NDMI: tuple[float, ...] = (0.15, 0.25, 0.30, 0.35, 0.40, 0.43, 0.46)

LOGREG_C_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
FINAL_SGLD_LR: float = 0.025
FINAL_SGLD_MIN_ITERS: int = 500
VIRTUAL_ENSEMBLES_COUNT: int = 10


class EsaProxyModel:
    """Детерминированный базовый ориентир по долям классов ESA WorldCover (без калибровки вероятностей)."""

    @staticmethod
    def predict_shrub20(df: pd.DataFrame) -> np.ndarray:
        return df["esa_frac_20"].to_numpy(dtype=np.float64)

    @staticmethod
    def predict_tree_shrub_high(df: pd.DataFrame, *, min_dem: float = 1500.0) -> np.ndarray:
        esa20 = df["esa_frac_20"].to_numpy(dtype=np.float64)
        esa10 = df["esa_frac_10"].to_numpy(dtype=np.float64)
        dem = df["dem"].to_numpy(dtype=np.float64)
        return np.clip(np.where(dem >= min_dem, esa10 + esa20, 0.0), 0.0, 1.0)


def fit_rule_based(
    df_tr: pd.DataFrame,
    y_tr: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> tuple[float, float, float, float]:
    """Подобрать пороги Rule-based Baseline по (взвешенной) F2 на обучающем фолде."""
    h = df_tr["dem"].to_numpy(dtype=np.float64)
    ndvi = df_tr["NDVI_sum_mean"].to_numpy(dtype=np.float64)
    ndmi = df_tr["NDMI_sum_mean"].to_numpy(dtype=np.float64)
    yt = np.asarray(y_tr, dtype=int)
    w = np.ones(len(yt), dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)

    is_pos = yt == 1
    is_neg = ~is_pos

    best_f2 = -1.0
    best_params = (1500.0, 1850.0, 0.78, 0.35)
    for h_min in RULE_H_MIN:
        for h_max in RULE_H_MAX:
            if h_min >= h_max:
                continue
            hm = (h >= h_min) & (h <= h_max)
            for t_ndvi in RULE_TAU_NDVI:
                vm = hm & (ndvi >= t_ndvi)
                for t_ndmi in RULE_TAU_NDMI:
                    pred = vm & (ndmi >= t_ndmi)
                    tp = float(w[pred & is_pos].sum())
                    fp = float(w[pred & is_neg].sum())
                    fn = float(w[(~pred) & is_pos].sum())
                    denom = 5.0 * tp + 4.0 * fn + fp
                    f2 = (5.0 * tp / denom) if denom > 0.0 else 0.0
                    if f2 > best_f2:
                        best_f2 = f2
                        best_params = (h_min, h_max, t_ndvi, t_ndmi)
    return best_params


def predict_rule_based(df_va: pd.DataFrame, params: tuple[float, float, float, float]) -> np.ndarray:
    """Применить подобранные пороги Rule-based Baseline."""
    h_min, h_max, t_ndvi, t_ndmi = params
    dem = df_va["dem"].to_numpy(dtype=np.float64)
    return (
        (dem >= h_min)
        & (dem <= h_max)
        & (df_va["NDVI_sum_mean"].to_numpy(dtype=np.float64) >= t_ndvi)
        & (df_va["NDMI_sum_mean"].to_numpy(dtype=np.float64) >= t_ndmi)
    ).astype(int)


@dataclass
class RuleBasedModel:
    """Обёртка над Rule-based Baseline для единообразного использования в CV и инференсе."""

    params: tuple[float, float, float, float] = (1500.0, 1850.0, 0.78, 0.35)

    def fit(
        self,
        df_tr: pd.DataFrame,
        y_tr: np.ndarray,
        *,
        sample_weight: np.ndarray | None = None,
    ) -> RuleBasedModel:
        self.params = fit_rule_based(df_tr, y_tr, sample_weight=sample_weight)
        return self

    def predict(self, df_va: pd.DataFrame) -> np.ndarray:
        return predict_rule_based(df_va, self.params)


def _build_inner_splits(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray | None,
    *,
    spatial: bool,
    max_splits: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    valid: list[tuple[np.ndarray, np.ndarray]] = []
    if spatial and groups is not None:
        pos_b = len(np.unique(groups[y == 1]))
        neg_b = len(np.unique(groups[y == 0]))
        n_in = min(max_splits, pos_b, neg_b)
        if n_in >= 2:
            for itr, iva in StratifiedGroupKFold(n_splits=n_in).split(X, y, groups):
                if len(np.unique(y[itr])) == 2 and len(np.unique(y[iva])) == 2:
                    valid.append((itr, iva))
    else:
        n_pos = int((y == 1).sum())
        n_neg = int((y == 0).sum())
        n_in = min(max_splits, n_pos, n_neg)
        if n_in >= 2:
            for itr, iva in StratifiedKFold(n_splits=n_in, shuffle=True, random_state=seed).split(X, y):
                if len(np.unique(y[itr])) == 2 and len(np.unique(y[iva])) == 2:
                    valid.append((itr, iva))
    return valid


_LOGREG_USES_ALPHA: bool = "alpha" in inspect.signature(LogisticRegression.__init__).parameters


def _make_logistic_regression(*, c_val: float, seed: int) -> LogisticRegression:
    """Создать LogisticRegression без FutureWarning в scikit-learn 1.10+ (alpha=1/C)."""
    if _LOGREG_USES_ALPHA:
        return LogisticRegression(
            alpha=1.0 / float(c_val),
            class_weight="balanced",
            max_iter=2000,
            random_state=seed,
        )
    return LogisticRegression(
        C=float(c_val),
        class_weight="balanced",
        max_iter=2000,
        random_state=seed,
    )


@dataclass
class LogRegModel:
    """L2-логистическая регрессия со стандартизацией и внутренним подбором C по CV."""

    c_grid: tuple[float, ...] = LOGREG_C_GRID
    seed: int = SEED
    best_c: float = 1.0
    _pipeline: Pipeline | None = field(default=None, init=False, repr=False)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        groups: np.ndarray | None = None,
        sample_weight: np.ndarray | None = None,
        spatial: bool = True,
    ) -> LogRegModel:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=int)
        sw = np.asarray(sample_weight, dtype=np.float64) if sample_weight is not None else None

        inner_splits = _build_inner_splits(X_arr, y_arr, groups, spatial=spatial, max_splits=3, seed=self.seed)
        chosen_c = 1.0
        if inner_splits and len(self.c_grid) > 1:
            best_score = (-1.0, -1e9)
            for c_val in self.c_grid:
                oof_p = np.full(len(y_arr), np.nan, dtype=np.float64)
                for itr, iva in inner_splits:
                    pipe = make_pipeline(
                        StandardScaler(),
                        _make_logistic_regression(c_val=c_val, seed=self.seed),
                    )
                    fit_kw: dict[str, Any] = {}
                    if sw is not None:
                        fit_kw["logisticregression__sample_weight"] = sw[itr]
                    pipe.fit(X_arr[itr], y_arr[itr], **fit_kw)
                    oof_p[iva] = pipe.predict_proba(X_arr[iva])[:, 1]
                covered = np.isfinite(oof_p)
                if covered.any() and len(np.unique(y_arr[covered])) == 2:
                    p_cov = np.clip(oof_p[covered], EPS, 1.0 - EPS)
                    sw_cov = sw[covered] if sw is not None else None
                    score = (
                        float(average_precision_score(y_arr[covered], p_cov, sample_weight=sw_cov)),
                        -float(log_loss(y_arr[covered], p_cov, labels=[0, 1], sample_weight=sw_cov)),
                    )
                    if score > best_score:
                        best_score = score
                        chosen_c = float(c_val)

        self.best_c = chosen_c
        pipe = make_pipeline(
            StandardScaler(),
            _make_logistic_regression(c_val=self.best_c, seed=self.seed),
        )
        fit_kw = {"logisticregression__sample_weight": sw} if sw is not None else {}
        pipe.fit(X_arr, y_arr, **fit_kw)
        self._pipeline = pipe
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._pipeline is None:
            raise RuntimeError("LogRegModel is not fitted")
        return np.asarray(self._pipeline.predict_proba(np.asarray(X, dtype=np.float64))[:, 1], dtype=np.float64)


@dataclass
class RandomForestModel:
    """RandomForest baseline с поддержкой sample_weight."""

    n_estimators: int = 300
    max_depth: int = 8
    min_samples_leaf: int = 3
    seed: int = SEED
    _clf: RandomForestClassifier | None = field(default=None, init=False, repr=False)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        sample_weight: np.ndarray | None = None,
    ) -> RandomForestModel:
        clf = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            class_weight="balanced_subsample",
            random_state=self.seed,
            n_jobs=-1,
        )
        clf.fit(X, y, sample_weight=sample_weight)
        self._clf = clf
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._clf is None:
            raise RuntimeError("RandomForestModel is not fitted")
        return np.asarray(self._clf.predict_proba(X)[:, 1], dtype=np.float64)


def fit_predict_catboost_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    X_va: np.ndarray,
    *,
    depth: int,
    l2_leaf_reg: float,
    spatial: bool,
    sample_weight: np.ndarray | None = None,
    seed: int = SEED,
    fold_idx: int = 0,
) -> tuple[np.ndarray, int]:
    """Обучить один фолд CatBoost с пространственным early stopping и вернуть сырые маржины + best_iter."""
    model = cb.CatBoostClassifier(
        iterations=600,
        learning_rate=0.05,
        depth=depth,
        l2_leaf_reg=l2_leaf_reg,
        auto_class_weights="Balanced",
        eval_metric="Logloss",
        random_seed=seed,
        thread_count=-1,
        allow_writing_files=False,
        verbose=False,
    )
    sw = np.asarray(sample_weight, dtype=np.float64) if sample_weight is not None else None
    valid_inner = _build_inner_splits(
        X_tr, y_tr, g_tr, spatial=spatial, max_splits=4, seed=seed + fold_idx
    )

    if valid_inner:
        rng = np.random.default_rng(seed + fold_idx)
        itr, iva = valid_inner[int(rng.integers(len(valid_inner)))]
        tr_pool = cb.Pool(X_tr[itr], y_tr[itr], weight=sw[itr] if sw is not None else None)
        va_pool = cb.Pool(X_tr[iva], y_tr[iva], weight=sw[iva] if sw is not None else None)
        model.fit(
            tr_pool,
            eval_set=va_pool,
            early_stopping_rounds=40,
            use_best_model=True,
            verbose=False,
        )
        best_iter = int(model.get_best_iteration() or 0) + 1
    else:
        model.set_params(iterations=200)
        tr_pool = cb.Pool(X_tr, y_tr, weight=sw)
        model.fit(tr_pool, verbose=False)
        best_iter = 200

    margins = model.predict(X_va, prediction_type="RawFormulaVal")
    return np.asarray(margins, dtype=np.float64), best_iter


@dataclass
class CatBoostZherepModel:
    """Финальный CatBoost с SGLD (posterior_sampling=True) и разделением P_zherep / unc_ens."""

    depth: int
    l2_leaf_reg: float
    learning_rate: float = FINAL_SGLD_LR
    iterations: int = FINAL_SGLD_MIN_ITERS
    posterior_sampling: bool = True
    seed: int = SEED
    _model: cb.CatBoostClassifier | None = field(default=None, init=False, repr=False)

    @classmethod
    def compute_sgld_iterations(cls, median_best_iter: int) -> int:
        """Масштабировать число деревьев под сниженный lr=0.025 для сходимости SGLD."""
        return max(int(round(median_best_iter * 2)), FINAL_SGLD_MIN_ITERS)

    def fit_final(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        median_best_iter: int,
        sample_weight: np.ndarray | None = None,
    ) -> CatBoostZherepModel:
        self.iterations = self.compute_sgld_iterations(median_best_iter)
        model = cb.CatBoostClassifier(
            iterations=self.iterations,
            learning_rate=self.learning_rate,
            depth=self.depth,
            l2_leaf_reg=self.l2_leaf_reg,
            auto_class_weights="Balanced",
            posterior_sampling=self.posterior_sampling,
            random_seed=self.seed,
            thread_count=-1,
            allow_writing_files=False,
            verbose=False,
        )
        pool = cb.Pool(X, y, weight=sample_weight)
        model.fit(pool, verbose=False)
        self._model = model
        return self

    def predict_raw_margins(self, X: np.ndarray) -> np.ndarray:
        """Сырые логит-маржины полной модели (используются для P_zherep на тесте и карте)."""
        if self._model is None:
            raise RuntimeError("CatBoostZherepModel is not fitted")
        margins = self._model.predict(X, prediction_type="RawFormulaVal")
        return np.asarray(margins, dtype=np.float64)

    def predict_virtual_ensemble_margins(
        self,
        X: np.ndarray,
        *,
        count: int = VIRTUAL_ENSEMBLES_COUNT,
    ) -> np.ndarray:
        """Маржины виртуального ансамбля формы (N, count) для оценки эпистемической unc_ens."""
        if self._model is None:
            raise RuntimeError("CatBoostZherepModel is not fitted")
        ve = self._model.virtual_ensembles_predict(
            X,
            prediction_type="VirtEnsembles",
            virtual_ensembles_count=count,
        )
        ve_margins = np.squeeze(ve, axis=-1) if ve.ndim == 3 else ve
        arr = np.asarray(ve_margins, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != count:
            raise ValueError(f"Unexpected virtual ensemble shape {arr.shape}, expected ({len(X)}, {count})")
        return arr

    def feature_importances(self, feature_names: Sequence[str], *, top_k: int = 10) -> list[tuple[str, float]]:
        if self._model is None:
            raise RuntimeError("CatBoostZherepModel is not fitted")
        fi = self._model.get_feature_importance()
        pairs = [(str(c), float(v)) for c, v in zip(feature_names, fi, strict=True)]
        pairs.sort(key=lambda item: item[1], reverse=True)
        return pairs[:top_k]
