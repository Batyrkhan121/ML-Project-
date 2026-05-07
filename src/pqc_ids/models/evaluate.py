"""Final evaluation on the held-out test set.

Loads ``artifacts/models/pqc_ids_v1.joblib``, evaluates on
``data/processed/test.parquet`` (one-time read), computes all metrics
with bootstrap 95 % CI, and saves four figures.

Outputs
-------
artifacts/reports/metrics.json
artifacts/reports/confusion_matrix.png
artifacts/reports/pr_curve.png
artifacts/reports/roc_curve.png

Usage::

    python -m pqc_ids.models.evaluate
    make evaluate

IMPORTANT: test.parquet is read exactly once here and never elsewhere.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import structlog
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import contextlib

from pqc_ids.config import MODEL_VERSION, MODELS_DIR, PROCESSED_DIR, REPORTS_DIR
from pqc_ids.logging_setup import configure_logging

configure_logging()
log = structlog.get_logger(__name__)

_ARTIFACT_PATH = MODELS_DIR / f"pqc_ids_{MODEL_VERSION}.joblib"
_TEST_PATH = PROCESSED_DIR / "test.parquet"
_LABEL = "label"
_N_BOOTSTRAP = 1000
_CI_ALPHA = 0.05


# ── Bootstrap CI ──────────────────────────────────────────────────────────


def _bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    n: int = _N_BOOTSTRAP,
    seed: int = 42,
    alpha: float = _CI_ALPHA,
) -> tuple[float, float, float]:
    """Return (mean, lo, hi) over *n* bootstrap resamples at *alpha* level."""
    rng = np.random.default_rng(seed)
    n_samples = len(y_true)
    scores: list[float] = []
    for _ in range(n):
        idx = rng.integers(0, n_samples, size=n_samples)
        with contextlib.suppress(ValueError):
            scores.append(metric_fn(y_true[idx], y_score[idx]))
    arr = np.array(scores)
    return (
        float(arr.mean()),
        float(np.percentile(arr, 100 * alpha / 2)),
        float(np.percentile(arr, 100 * (1 - alpha / 2))),
    )


# ── Plots ─────────────────────────────────────────────────────────────────


def _plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out: Path,
) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
    fig.colorbar(im, ax=ax)

    labels = ["Benign (0)", "Intrusion (1)"]
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted",
        ylabel="True",
        title="Confusion Matrix — Test Set",
    )
    thresh = cm.max() / 2
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                fontsize=12,
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    log.info("evaluate.plot_saved", name="confusion_matrix", path=str(out))


def _plot_roc(y_true: np.ndarray, proba: np.ndarray, roc_auc: float, out: Path) -> None:
    fpr, tpr, _ = roc_curve(y_true, proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, color="#2196F3", label=f"ROC AUC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax.set(
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        title="ROC Curve — Test Set",
        xlim=(-0.02, 1.02),
        ylim=(-0.02, 1.02),
    )
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    log.info("evaluate.plot_saved", name="roc_curve", path=str(out))


def _plot_pr(
    y_true: np.ndarray, proba: np.ndarray, pr_auc: float, threshold: float, out: Path
) -> None:
    prec, rec, thresholds = precision_recall_curve(y_true, proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(rec, prec, lw=2, color="#4CAF50", label=f"PR AUC = {pr_auc:.4f}")
    baseline = y_true.mean()
    ax.axhline(
        baseline,
        color="gray",
        linestyle="--",
        lw=1,
        label=f"Baseline (prevalence = {baseline:.3f})",
    )
    # mark operating point
    idx = np.searchsorted(thresholds, threshold, side="left")
    idx = min(idx, len(prec) - 2)
    ax.scatter(
        rec[idx],
        prec[idx],
        s=80,
        color="red",
        zorder=5,
        label=f"Operating point (t={threshold:.2f})",
    )
    ax.set(
        xlabel="Recall",
        ylabel="Precision",
        title="Precision-Recall Curve — Test Set",
        xlim=(-0.02, 1.02),
        ylim=(-0.02, 1.05),
    )
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    log.info("evaluate.plot_saved", name="pr_curve", path=str(out))


# ── Main evaluation ───────────────────────────────────────────────────────


def run_evaluation(
    artifact_path: Path | None = None,
    test_path: Path | None = None,
) -> dict[str, object]:
    """Evaluate the final artifact on the test set.  Returns metrics dict."""
    art_path = artifact_path or _ARTIFACT_PATH
    tst_path = test_path or _TEST_PATH

    if not art_path.exists():
        raise FileNotFoundError(f"Artifact not found at {art_path}. Run `make finalize` first.")
    if not tst_path.exists():
        raise FileNotFoundError(f"Test set not found at {tst_path}. Run preprocessing first.")

    # ── Load artifact ──────────────────────────────────────────────────────
    log.info("evaluate.loading_artifact", path=str(art_path))
    artifact: dict[str, object] = joblib.load(art_path)

    cal_model = artifact["calibrated_model"]
    threshold = float(artifact["threshold"])
    meta = artifact["metadata"]  # type: ignore[index]
    log.info(
        "evaluate.artifact_ready",
        model_version=meta["model_version"],
        training_date=meta["training_date"],
        threshold=threshold,
    )

    # ── Load test set (ONE-TIME READ) ──────────────────────────────────────
    log.info("evaluate.loading_test", path=str(tst_path))
    test_df = pd.read_parquet(tst_path)
    feat_cols = [c for c in test_df.columns if c != _LABEL]
    X_test = test_df[feat_cols].values
    y_test = test_df[_LABEL].values
    log.info("evaluate.test_ready", n=len(y_test), pos_rate=round(y_test.mean(), 4))

    # ── Inference ──────────────────────────────────────────────────────────
    proba: np.ndarray = cal_model.predict_proba(X_test)[:, 1]
    y_pred = (proba >= threshold).astype(int)

    # ── Point metrics ──────────────────────────────────────────────────────
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    metrics: dict[str, object] = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_binary": round(float(f1_score(y_test, y_pred, pos_label=1, average="binary")), 4),
        "f1_macro": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "pr_auc": round(float(average_precision_score(y_test, proba)), 4),
        "threshold": threshold,
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }

    # ── Bootstrap 95 % CI for F1 and ROC-AUC ─────────────────────────────
    log.info("evaluate.bootstrap_ci", n_bootstrap=_N_BOOTSTRAP)

    def _f1_fn(yt: np.ndarray, ys: np.ndarray) -> float:
        return f1_score(
            yt, (ys >= threshold).astype(int), pos_label=1, average="binary", zero_division=0
        )

    f1_mean, f1_lo, f1_hi = _bootstrap_ci(y_test, proba, _f1_fn)
    roc_mean, roc_lo, roc_hi = _bootstrap_ci(y_test, proba, roc_auc_score)

    metrics["f1_ci_95"] = {"mean": round(f1_mean, 4), "lo": round(f1_lo, 4), "hi": round(f1_hi, 4)}
    metrics["roc_auc_ci_95"] = {
        "mean": round(roc_mean, 4),
        "lo": round(roc_lo, 4),
        "hi": round(roc_hi, 4),
    }

    log.info(
        "evaluate.metrics",
        f1=metrics["f1_binary"],
        f1_ci=f"[{f1_lo:.4f}, {f1_hi:.4f}]",
        roc_auc=metrics["roc_auc"],
        roc_auc_ci=f"[{roc_lo:.4f}, {roc_hi:.4f}]",
        precision=metrics["precision"],
        recall=metrics["recall"],
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
    )

    # ── Save metrics JSON ──────────────────────────────────────────────────
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "metrics.json"
    report_path.write_text(json.dumps(metrics, indent=2))
    log.info("evaluate.report_saved", path=str(report_path))

    # ── Save plots ─────────────────────────────────────────────────────────
    _plot_confusion_matrix(y_test, y_pred, REPORTS_DIR / "confusion_matrix.png")
    _plot_roc(y_test, proba, float(metrics["roc_auc"]), REPORTS_DIR / "roc_curve.png")
    _plot_pr(y_test, proba, float(metrics["pr_auc"]), threshold, REPORTS_DIR / "pr_curve.png")

    return metrics


if __name__ == "__main__":
    run_evaluation()
