"""Probability calibration for PQC-IDS.

``CalibratedClassifierCV(cv='prefit')`` was removed in sklearn 1.8.
We use isotonic regression directly: fit on val probabilities, wrap the result
in ``_IsotonicWrapper`` which preserves the ``predict_proba`` interface.
"""

from __future__ import annotations

import numpy as np
import structlog
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss

log = structlog.get_logger(__name__)

_N_BINS_ECE = 10


def _compute_ece(y_true: np.ndarray, proba: np.ndarray, n_bins: int = _N_BINS_ECE) -> float:
    """Expected Calibration Error — weighted absolute gap between
    predicted probability and empirical fraction positive per bin."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(y_true)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:], strict=False):
        mask = (proba >= lo) & (proba < hi)
        if mask.sum() == 0:
            continue
        frac_pos = float(y_true[mask].mean())
        mean_prob = float(proba[mask].mean())
        ece += (mask.sum() / n) * abs(frac_pos - mean_prob)
    return round(ece, 6)


class _IsotonicWrapper:
    """Wraps a fitted base estimator + an isotonic regression calibrator.

    Exposes ``predict_proba`` and ``predict`` so it behaves like any sklearn
    classifier.  Serialisable via joblib without any sklearn version hooks.

    Attributes
    ----------
    base_estimator:
        The original fitted model (LGBMClassifier).
    _iso:
        Fitted ``IsotonicRegression`` mapping raw P(y=1) → calibrated P(y=1).
    """

    def __init__(self, base_estimator: object, iso: IsotonicRegression) -> None:
        self.base_estimator = base_estimator
        self._iso = iso

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw: np.ndarray = self.base_estimator.predict_proba(X)[:, 1]  # type: ignore[attr-defined]
        cal = np.clip(self._iso.predict(raw), 0.0, 1.0)
        return np.column_stack([1.0 - cal, cal])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def calibrate(
    model: object,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> _IsotonicWrapper:
    """Fit isotonic calibration on *X_val* / *y_val* and return a wrapped model.

    Parameters
    ----------
    model:
        A fitted classifier with a ``predict_proba`` method.
    X_val:
        Validation feature matrix (numpy array, already preprocessed).
    y_val:
        Validation labels (binary integer array).

    Returns
    -------
    _IsotonicWrapper
        Drop-in replacement with calibrated probabilities.
    """
    proba_raw: np.ndarray = model.predict_proba(X_val)[:, 1]  # type: ignore[attr-defined]

    # ── Metrics BEFORE calibration ────────────────────────────────────────
    brier_before = round(brier_score_loss(y_val, proba_raw), 6)
    ece_before = _compute_ece(y_val, proba_raw)
    log.info(
        "calibrate.before",
        brier_score=brier_before,
        ece=ece_before,
        mean_prob=round(float(proba_raw.mean()), 4),
        std_prob=round(float(proba_raw.std()), 4),
    )

    # ── Fit isotonic regression on val probabilities ───────────────────────
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(proba_raw, y_val)

    cal_model = _IsotonicWrapper(model, iso)

    # ── Metrics AFTER calibration ─────────────────────────────────────────
    proba_cal: np.ndarray = cal_model.predict_proba(X_val)[:, 1]
    brier_after = round(brier_score_loss(y_val, proba_cal), 6)
    ece_after = _compute_ece(y_val, proba_cal)
    log.info(
        "calibrate.after",
        brier_score=brier_after,
        ece=ece_after,
        mean_prob=round(float(proba_cal.mean()), 4),
        std_prob=round(float(proba_cal.std()), 4),
        brier_delta=round(brier_before - brier_after, 6),
        ece_delta=round(ece_before - ece_after, 6),
    )

    return cal_model
