"""Inference engine for PQC-IDS.

Loads the unified artifact once at startup, pre-warms the SHAP TreeExplainer,
and exposes ``predict`` / ``predict_batch`` methods.

Feature-name stripping maps pipeline output names back to human-readable originals:
  na_imputed__x              → x
  cont_rest__x               → x
  binary__x                  → x
  na_indicator__missingindicator_x → x_is_missing
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import structlog

from pqc_ids.config import MODEL_VERSION, MODELS_DIR
from pqc_ids.features.schema import BINARY, CONTINUOUS
from pqc_ids.models.explain import Explainer
from pqc_ids.serving.schemas import HandshakeFeatures, PredictionResponse

log = structlog.get_logger(__name__)

_ARTIFACT_PATH = MODELS_DIR / f"pqc_ids_{MODEL_VERSION}.joblib"
_TOP_N_FEATURES = 5
_SKLEARN_FEATURE_NAME_WARNING = "X does not have valid feature names"


class InferenceEngine:
    """Singleton inference engine.  Call ``get()`` to obtain the shared instance."""

    _instance: InferenceEngine | None = None

    def __init__(self, artifact_path: Path = _ARTIFACT_PATH) -> None:
        log.info("inference.loading_artifact", path=str(artifact_path))
        artifact: dict[str, Any] = joblib.load(artifact_path)

        self._feature_pipeline = artifact["feature_pipeline"]
        self._cal_model = artifact["calibrated_model"]
        self._threshold: float = float(artifact["threshold"])
        self._feature_names: list[str] = artifact["feature_names"]
        self._meta: dict[str, Any] = artifact["metadata"]
        self.model_version: str = str(self._meta["model_version"])

        self.explainer = Explainer(
            pipeline=self._feature_pipeline,
            model=self._cal_model,
            raw_feature_names=CONTINUOUS + BINARY,
            transformed_feature_names=self._feature_names,
        )
        log.info(
            "inference.ready",
            model_version=self.model_version,
            threshold=self._threshold,
            n_features=len(self._feature_names),
        )

    @classmethod
    def get(cls, artifact_path: Path = _ARTIFACT_PATH) -> InferenceEngine:
        if cls._instance is None:
            cls._instance = cls(artifact_path)
        return cls._instance

    def _raw_dict_to_df(self, raw: dict[str, Any]) -> pd.DataFrame:
        # Replace None → NaN so single-row DataFrames get float64 dtype on nullable
        # columns.  Without this, all-None columns get object dtype and MissingIndicator
        # fails to detect them as missing.
        clean = {k: (float("nan") if v is None else v) for k, v in raw.items()}
        return pd.DataFrame([clean])

    def _run_pipeline(self, df: pd.DataFrame) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=_SKLEARN_FEATURE_NAME_WARNING)
            X: np.ndarray = self._feature_pipeline.transform(df).values
        return X

    def predict(self, features: HandshakeFeatures) -> PredictionResponse:
        t0 = time.perf_counter()

        raw = features.to_column_dict()
        df = self._raw_dict_to_df(raw)

        X = self._run_pipeline(df)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=_SKLEARN_FEATURE_NAME_WARNING)
            proba = float(self._cal_model.predict_proba(X)[0, 1])

        top_features = self.explainer.explain(raw, top_k=_TOP_N_FEATURES)

        from typing import Literal
        label: Literal["anomaly", "normal"] = "anomaly" if proba >= self._threshold else "normal"
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        log.info(
            "inference.predict",
            label=label,
            probability=round(proba, 4),
            latency_ms=latency_ms,
        )

        return PredictionResponse(
            label=label,
            probability=round(proba, 4),
            top_features=top_features,
            model_version=self.model_version,
            latency_ms=latency_ms,
        )

    def predict_batch(self, batch: list[HandshakeFeatures]) -> list[PredictionResponse]:
        t0 = time.perf_counter()

        raws = [
            {k: (float("nan") if v is None else v) for k, v in f.to_column_dict().items()}
            for f in batch
        ]
        df = pd.DataFrame(raws)

        X = self._run_pipeline(df)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=_SKLEARN_FEATURE_NAME_WARNING)
            probas: np.ndarray = self._cal_model.predict_proba(X)[:, 1]

        batch_top_features = self.explainer.explain_batch(X, raws, top_k=_TOP_N_FEATURES)

        results: list[PredictionResponse] = []
        total_ms = round((time.perf_counter() - t0) * 1000, 2)
        per_sample_ms = round(total_ms / max(len(batch), 1), 2)

        for i, proba in enumerate(probas):
            top_features = batch_top_features[i]
            results.append(
                PredictionResponse(
                    label="anomaly" if float(proba) >= self._threshold else "normal",
                    probability=round(float(proba), 4),
                    top_features=top_features,
                    model_version=self.model_version,
                    latency_ms=per_sample_ms,
                )
            )

        log.info(
            "inference.predict_batch",
            n=len(batch),
            total_latency_ms=total_ms,
        )
        return results
