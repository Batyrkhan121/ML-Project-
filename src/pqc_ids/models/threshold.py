"""Decision-threshold optimisation for PQC-IDS.

Sweeps thresholds in [0.05, 0.95] and selects the one that maximises binary F1
on the validation set.  Saves a three-line (F1 / precision / recall) plot to
``artifacts/reports/threshold_curve.png``.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # non-interactive backend — must precede pyplot import

import matplotlib.pyplot as plt
import numpy as np
import structlog
from sklearn.metrics import f1_score, precision_score, recall_score

from pqc_ids.config import REPORTS_DIR

log = structlog.get_logger(__name__)

_THRESHOLDS = np.arange(0.05, 0.96, 0.01)
_PLOT_PATH = REPORTS_DIR / "threshold_curve.png"


def find_optimal_threshold(
    y_val: np.ndarray,
    proba: np.ndarray,
    *,
    save_plot: bool = True,
) -> float:
    """Sweep thresholds and return the one with the highest binary F1.

    Parameters
    ----------
    y_val:
        True binary labels (validation set).
    proba:
        Predicted probabilities for the positive class (validation set).
    save_plot:
        Whether to write ``artifacts/reports/threshold_curve.png``.

    Returns
    -------
    float
        Threshold in [0.05, 0.95] that maximises F1.
    """
    f1s, precisions, recalls = [], [], []

    for t in _THRESHOLDS:
        pred = (proba >= t).astype(int)
        f1s.append(f1_score(y_val, pred, pos_label=1, average="binary", zero_division=0))
        precisions.append(precision_score(y_val, pred, pos_label=1, zero_division=0))
        recalls.append(recall_score(y_val, pred, pos_label=1, zero_division=0))

    f1_arr = np.array(f1s)
    best_idx = int(np.argmax(f1_arr))
    best_t = float(_THRESHOLDS[best_idx])
    best_f1 = float(f1_arr[best_idx])

    log.info(
        "threshold.optimal",
        threshold=round(best_t, 2),
        f1=round(best_f1, 4),
        precision=round(precisions[best_idx], 4),
        recall=round(recalls[best_idx], 4),
    )

    if save_plot:
        _save_curve_plot(f1s, precisions, recalls, best_t)

    return best_t


def _save_curve_plot(
    f1s: list[float],
    precisions: list[float],
    recalls: list[float],
    best_t: float,
) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(_THRESHOLDS, f1s, label="F1", lw=2, color="#2196F3")
    ax.plot(_THRESHOLDS, precisions, label="Precision", lw=2, color="#4CAF50", linestyle="--")
    ax.plot(_THRESHOLDS, recalls, label="Recall", lw=2, color="#FF9800", linestyle=":")
    ax.axvline(best_t, color="red", linestyle="-.", lw=1.5, label=f"Best threshold = {best_t:.2f}")

    # annotate the best F1 point
    best_idx = int(np.argmax(np.array(f1s)))
    ax.annotate(
        f"F1={f1s[best_idx]:.3f}",
        xy=(best_t, f1s[best_idx]),
        xytext=(best_t + 0.04, f1s[best_idx] - 0.05),
        arrowprops=dict(arrowstyle="->", color="red"),
        fontsize=9,
        color="red",
    )

    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score")
    ax.set_title("PQC-IDS — Threshold vs F1 / Precision / Recall (validation)")
    ax.legend(loc="lower left")
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(_PLOT_PATH, dpi=120)
    plt.close(fig)
    log.info("threshold.plot_saved", path=str(_PLOT_PATH))
