"""Model evaluation — metrics computation and report serialisation.

Can be invoked as a module::

    python -m pqc_ids.models.evaluator --artifacts-dir artifacts/
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import pandas as pd
import structlog
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from pqc_ids.config import MODEL_ARTIFACT_PATH, REPORT_PATH
from pqc_ids.logging_setup import configure_logging

log = structlog.get_logger(__name__)


def evaluate(
    pipeline: Pipeline,
    test_df: pd.DataFrame,
    *,
    label_col: str = "label",
    report_path: Path | None = None,
) -> dict[str, float]:
    """Compute classification metrics and write a JSON report."""
    X_test = test_df.drop(columns=[label_col])
    y_test = test_df[label_col]

    t0 = time.perf_counter()
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    latency_ms = (time.perf_counter() - t0) / len(X_test) * 1000

    metrics: dict[str, float] = {
        "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
        "precision": float(precision_score(y_test, y_pred, average="macro")),
        "recall": float(recall_score(y_test, y_pred, average="macro")),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "latency_ms_per_sample": round(latency_ms, 4),
    }

    dest = report_path or REPORT_PATH
    dest.write_text(json.dumps(metrics, indent=2))
    log.info("evaluator.done", report=str(dest), **metrics)
    return metrics


def run(artifacts_dir: Path | None = None) -> None:
    base = artifacts_dir or MODEL_ARTIFACT_PATH.parent.parent
    artifact = base / "models" / MODEL_ARTIFACT_PATH.name
    joblib.load(artifact)
    log.info("evaluator.loaded", artifact=str(artifact))
    # Caller is responsible for providing test data; this is a CLI stub
    log.warning("evaluator.no_test_data", hint="Pass test_df to evaluate() directly.")


def _cli() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="PQC-IDS model evaluator")
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    args = parser.parse_args()
    run(artifacts_dir=args.artifacts_dir)


if __name__ == "__main__":
    _cli()
