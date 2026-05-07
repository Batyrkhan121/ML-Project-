"""Prediction interface: load artifact once, expose predict()."""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import structlog
from sklearn.pipeline import Pipeline

from pqc_ids.config import MODEL_ARTIFACT_PATH, MODEL_VERSION

log = structlog.get_logger(__name__)


class Predictor:
    """Loads a serialised pipeline and exposes single + batch prediction."""

    def __init__(self, artifact_path: Path | None = None) -> None:
        path = artifact_path or MODEL_ARTIFACT_PATH
        log.info("predictor.loading", path=str(path))
        self._pipeline: Pipeline = joblib.load(path)
        self.model_version: str = MODEL_VERSION

    def predict_one(self, features: dict[str, object]) -> tuple[bool, float]:
        """Return (is_intrusion, confidence) for a single flow dict."""
        df = pd.DataFrame([features])
        t0 = time.perf_counter()
        proba: np.ndarray = self._pipeline.predict_proba(df)
        latency_ms = (time.perf_counter() - t0) * 1000
        confidence = float(proba[0, 1])
        is_intrusion = confidence >= 0.5
        log.debug(
            "predictor.predict_one",
            is_intrusion=is_intrusion,
            confidence=round(confidence, 4),
            latency_ms=round(latency_ms, 2),
        )
        return is_intrusion, confidence

    def predict_batch(self, df: pd.DataFrame) -> tuple[list[bool], list[float]]:
        """Return (is_intrusion list, confidence list) for a DataFrame."""
        t0 = time.perf_counter()
        proba: np.ndarray = self._pipeline.predict_proba(df)
        latency_ms = (time.perf_counter() - t0) * 1000
        confidences = proba[:, 1].tolist()
        flags = [c >= 0.5 for c in confidences]
        log.info(
            "predictor.predict_batch",
            n=len(df),
            intrusions=sum(flags),
            latency_ms=round(latency_ms, 2),
        )
        return flags, confidences
