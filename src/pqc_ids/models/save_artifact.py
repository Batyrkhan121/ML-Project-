"""Finalize step: retrain → calibrate → find threshold → bundle artifact.

Reads best_params.json written by tune.py and produces the single deployable
artifact ``artifacts/models/pqc_ids_v1.joblib``.

Artifact dict layout
--------------------
feature_pipeline   sklearn Pipeline   Transforms raw 32-col feature rows to the
                                       29 engineered features the model expects.
                                       Fitted on train only (Phase 2).
calibrated_model   CalibratedClassifierCV
                                       LGBMClassifier wrapped with isotonic
                                       calibration fitted on val probabilities.
threshold          float               Decision boundary maximising val F1.
feature_names      list[str]           Ordered list of the 29 feature names
                                       (matches calibrated_model input).
metadata           dict                Provenance, versions, val metrics.
  model_version    str                 "v1"
  sklearn_version  str                 e.g. "1.8.0"
  lightgbm_version str                 e.g. "4.6.0"
  training_date    str                 ISO-8601 UTC timestamp
  val_metrics      dict                F1/ROC-AUC/Brier at optimal threshold
  test_metrics     None                Populated by evaluate.py

Usage::

    python -m pqc_ids.models.save_artifact
    make finalize
"""

from __future__ import annotations

import json
import sys
import warnings
from datetime import UTC, datetime
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
import structlog
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from pqc_ids.config import (
    ARTIFACTS_DIR,
    MODEL_VERSION,
    MODELS_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
)
from pqc_ids.logging_setup import configure_logging
from pqc_ids.models.calibrate import calibrate
from pqc_ids.models.threshold import find_optimal_threshold

configure_logging()
log = structlog.get_logger(__name__)

_LABEL = "label"
_PARAMS_PATH = REPORTS_DIR / "best_params.json"
_PIPELINE_PATH = ARTIFACTS_DIR / "feature_pipeline.joblib"
_FEAT_NAMES_PATH = REPORTS_DIR / "feature_names.json"
_ARTIFACT_PATH = MODELS_DIR / f"pqc_ids_{MODEL_VERSION}.joblib"


def _load_split(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    df = pd.read_parquet(path)
    feat_cols = [c for c in df.columns if c != _LABEL]
    return df[feat_cols].values, df[_LABEL].values, feat_cols


def _train_with_best_params(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_v: np.ndarray,
    y_v: np.ndarray,
    params: dict[str, object],
) -> lgb.LGBMClassifier:
    """Retrain LightGBM with best params; early stopping on val."""
    fit_params = {k: v for k, v in params.items() if k != "best_iteration"}
    model = lgb.LGBMClassifier(**fit_params)  # type: ignore[arg-type]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_v, y_v)],
            callbacks=[
                lgb.early_stopping(stopping_rounds=50, verbose=False),
                lgb.log_evaluation(period=-1),
            ],
        )

    log.info(
        "finalize.retrained",
        best_iteration=model.best_iteration_,
        n_estimators_max=params.get("n_estimators"),
    )
    return model


def save_final_artifact() -> Path:
    """Orchestrate calibration + threshold selection + artifact assembly.

    Returns
    -------
    Path
        Absolute path to the saved ``pqc_ids_v1.joblib`` artifact.
    """
    # ── Load data ─────────────────────────────────────────────────────────
    log.info("finalize.loading_data")
    X_tr, y_tr, feat_cols = _load_split(PROCESSED_DIR / "train.parquet")
    X_v, y_v, _ = _load_split(PROCESSED_DIR / "val.parquet")

    # ── Load best hyperparameters from tune step ───────────────────────────
    if not _PARAMS_PATH.exists():
        raise FileNotFoundError(
            f"best_params.json not found at {_PARAMS_PATH}. Run `make tune` first."
        )
    params: dict[str, object] = json.loads(_PARAMS_PATH.read_text())
    log.info("finalize.params_loaded", path=str(_PARAMS_PATH))

    # ── Retrain with best params ───────────────────────────────────────────
    model = _train_with_best_params(X_tr, y_tr, X_v, y_v, params)

    # ── Calibrate on val ──────────────────────────────────────────────────
    log.info("finalize.calibrating")
    cal_model = calibrate(model, X_v, y_v)

    # ── Find optimal threshold on calibrated val probabilities ────────────
    log.info("finalize.threshold_search")
    val_proba: np.ndarray = cal_model.predict_proba(X_v)[:, 1]
    threshold = find_optimal_threshold(y_v, val_proba)

    # ── Compute val metrics at optimal threshold ──────────────────────────
    val_pred = (val_proba >= threshold).astype(int)
    val_metrics: dict[str, float] = {
        "f1_binary": round(float(f1_score(y_v, val_pred, pos_label=1, average="binary")), 4),
        "roc_auc": round(float(roc_auc_score(y_v, val_proba)), 4),
        "brier": round(float(brier_score_loss(y_v, val_proba)), 6),
        "threshold": round(threshold, 4),
    }
    log.info("finalize.val_metrics", **val_metrics)

    # ── Load feature pipeline (fitted in Phase 2) ─────────────────────────
    if not _PIPELINE_PATH.exists():
        raise FileNotFoundError(
            f"feature_pipeline.joblib not found at {_PIPELINE_PATH}. "
            "Run `python -m pqc_ids.data.preprocess_and_save` first."
        )
    feature_pipeline = joblib.load(_PIPELINE_PATH)
    feature_names: list[str] = json.loads(_FEAT_NAMES_PATH.read_text())

    # ── Bundle artifact ────────────────────────────────────────────────────
    artifact: dict[str, object] = {
        "feature_pipeline": feature_pipeline,
        "calibrated_model": cal_model,
        "threshold": threshold,
        "feature_names": feature_names,
        "metadata": {
            "model_version": MODEL_VERSION,
            "sklearn_version": sklearn.__version__,
            "lightgbm_version": lgb.__version__,
            "training_date": datetime.now(tz=UTC).isoformat(),
            "val_metrics": val_metrics,
            "test_metrics": None,  # populated by evaluate.py
        },
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, _ARTIFACT_PATH, compress=3)
    size_mb = round(_ARTIFACT_PATH.stat().st_size / 1_048_576, 2)
    log.info(
        "finalize.artifact_saved",
        path=str(_ARTIFACT_PATH),
        size_mb=size_mb,
        compress=3,
    )
    return _ARTIFACT_PATH


if __name__ == "__main__":
    save_final_artifact()
