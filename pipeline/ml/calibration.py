"""OOF Platt Scaling со сглаживанием таргетов (Platt, 1999) и поправка Саеренса (2002).

Строго по SPEC_v3 §4.2:
  - используется только сигмоида (Platt Scaling); Isotonic и ECE исключены;
  - сглаживание таргетов t_+ = (N_+ + 1)/(N_+ + 2), t_- = 1/(N_- + 2) защищает от эффекта Хаука–Доннера
    на малых почти разделимых пространственных выборках;
  - cross_fit_oof() обеспечивает честную out-of-fold оценку калибровки без in-sample смещения.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from pipeline.ml.metrics import EPS


def apply_saerens_prior_shift(probs: np.ndarray, pi_train: float, pi_real: float) -> np.ndarray:
    """Аналитическая поправка логита на сдвиг априорной вероятности (Saerens et al., 2002)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), EPS, 1.0 - EPS)
    pi_tr = float(np.clip(pi_train, EPS, 1.0 - EPS))
    pi_rl = float(np.clip(pi_real, EPS, 1.0 - EPS))
    delta = np.log((pi_rl * (1.0 - pi_tr)) / (pi_tr * (1.0 - pi_rl)))
    return expit(logit(p) + delta)


@dataclass
class OOFPlattCalibrator:
    """Монотонный сигмоидальный калибратор (Platt, 1999) с поддержкой prior shift (Saerens, 2002)."""

    a: float = 1.0
    b: float = 0.0
    pi_train: float = 0.5
    use_target_smoothing: bool = True
    l2_reg: float = 1e-5

    def fit(
        self,
        margins: np.ndarray,
        y: np.ndarray,
        *,
        sample_weight: np.ndarray | None = None,
    ) -> OOFPlattCalibrator:
        z = np.asarray(margins, dtype=np.float64).ravel()
        yt = np.asarray(y, dtype=np.float64).ravel()
        if len(z) != len(yt) or len(z) == 0:
            raise ValueError("margins and y must be non-empty arrays of identical length")

        w = (
            np.ones(len(yt), dtype=np.float64)
            if sample_weight is None
            else np.asarray(sample_weight, dtype=np.float64).ravel()
        )
        w_sum = float(w.sum())
        if w_sum <= 0.0:
            raise ValueError("Sum of sample_weight must be positive")
        w_norm = w / w_sum

        self.pi_train = float(np.clip(np.sum(w_norm * yt), EPS, 1.0 - EPS))

        if self.use_target_smoothing:
            n_pos = float(np.sum(w[yt == 1.0]))
            n_neg = float(np.sum(w[yt == 0.0]))
            t_pos = (n_pos + 1.0) / (n_pos + 2.0)
            t_neg = 1.0 / (n_neg + 2.0)
            targets = np.where(yt == 1.0, t_pos, t_neg)
        else:
            targets = yt

        l2 = float(self.l2_reg)

        def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            a_val, b_val = float(params[0]), float(params[1])
            eta = a_val * z + b_val
            # Стабильная кросс-энтропия без переполнения exp
            nll = float(
                np.sum(
                    w_norm * (targets * np.logaddexp(0.0, -eta) + (1.0 - targets) * np.logaddexp(0.0, eta))
                )
            )
            reg = 0.5 * l2 * (a_val - 1.0) ** 2
            p = expit(eta)
            diff = w_norm * (p - targets)
            grad_a = float(np.sum(diff * z)) + l2 * (a_val - 1.0)
            grad_b = float(np.sum(diff))
            return nll + reg, np.array([grad_a, grad_b], dtype=np.float64)

        res = minimize(
            loss_and_grad,
            x0=np.array([1.0, 0.0], dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            bounds=[(1e-3, 50.0), (-50.0, 50.0)],
        )
        self.a = float(res.x[0])
        self.b = float(res.x[1])
        if self.a <= 0.0:
            raise ValueError(f"Unexpected non-positive Platt slope: {self.a}")
        return self

    def predict_proba(self, margins: np.ndarray, *, pi_real: float | None = None) -> np.ndarray:
        z = np.asarray(margins, dtype=np.float64)
        p = expit(self.a * z + self.b)
        if pi_real is not None and abs(float(pi_real) - self.pi_train) > 1e-9:
            p = apply_saerens_prior_shift(p, self.pi_train, float(pi_real))
        return p

    @classmethod
    def cross_fit_oof(
        cls,
        oof_margins: np.ndarray,
        y: np.ndarray,
        splits: Sequence[tuple[np.ndarray, np.ndarray]],
        *,
        sample_weight: np.ndarray | None = None,
        use_target_smoothing: bool = True,
    ) -> np.ndarray:
        """Вычислить строго out-of-fold откалиброванные вероятности по пространственным фолдам."""
        z = np.asarray(oof_margins, dtype=np.float64)
        yt = np.asarray(y, dtype=int)
        sw = np.asarray(sample_weight, dtype=np.float64) if sample_weight is not None else None
        out = np.full(len(yt), np.nan, dtype=np.float64)
        for tr, va in splits:
            fold_cal = cls(use_target_smoothing=use_target_smoothing)
            fold_cal.fit(z[tr], yt[tr], sample_weight=sw[tr] if sw is not None else None)
            out[va] = fold_cal.predict_proba(z[va])
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "a": round(self.a, 6),
            "b": round(self.b, 6),
            "pi_train": round(self.pi_train, 6),
            "use_target_smoothing": self.use_target_smoothing,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OOFPlattCalibrator:
        return cls(
            a=float(data["a"]),
            b=float(data["b"]),
            pi_train=float(data["pi_train"]),
            use_target_smoothing=bool(data.get("use_target_smoothing", True)),
        )
