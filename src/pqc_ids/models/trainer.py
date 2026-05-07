"""Model training orchestration."""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import pandas as pd
import structlog
import yaml
from lightgbm import LGBMClassifier
from sklearn.pipeline import Pipeline

from pqc_ids.config import CONFIGS_DIR, MODEL_ARTIFACT_PATH, RANDOM_STATE
from pqc_ids.features.pipeline import build_feature_pipeline

log = structlog.get_logger(__name__)

_DEFAULT_PARAMS: dict[str, object] = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "max_depth": -1,
    "min_child_samples": 20,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "class_weight": "balanced",
    "n_jobs": -1,
    "random_state": RANDOM_STATE,
    "verbose": -1,
}


def _load_params(config_path: Path) -> dict[str, object]:
    if not config_path.exists():
        log.warning("trainer.config_not_found", path=str(config_path))
        return _DEFAULT_PARAMS
    with config_path.open() as f:
        cfg = yaml.safe_load(f)
    params = cfg.get("lightgbm", {})
    params.setdefault("random_state", RANDOM_STATE)
    return params


def train(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    label_col: str = "label",
    config_path: Path | None = None,
    output_path: Path | None = None,
) -> Pipeline:
    """Fit the full feature + model pipeline and serialize it."""
    params = _load_params(config_path or CONFIGS_DIR / "training.yaml")
    artifact_path = output_path or MODEL_ARTIFACT_PATH

    X_train = train_df.drop(columns=[label_col])
    y_train = train_df[label_col]
    X_val = val_df.drop(columns=[label_col])
    y_val = val_df[label_col]

    feature_pipe = build_feature_pipeline()
    model = LGBMClassifier(**params)  # type: ignore[arg-type]

    log.info("trainer.fitting", n_train=len(X_train), n_val=len(X_val))
    t0 = time.perf_counter()

    # Pre-transform both splits so the classifier eval_set uses engineered features.
    X_train_t = feature_pipe.fit_transform(X_train)
    X_val_t = feature_pipe.transform(X_val)

    model.fit(
        X_train_t,
        y_train,
        eval_set=[(X_val_t, y_val)],
        callbacks=[],
    )
    elapsed = time.perf_counter() - t0

    full_pipeline = Pipeline(steps=[("features", feature_pipe), ("classifier", model)])

    joblib.dump(full_pipeline, artifact_path)
    log.info("trainer.done", duration_s=round(elapsed, 2), artifact=str(artifact_path))
    return full_pipeline
