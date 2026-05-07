"""FastAPI application for PQC-IDS inference.

Endpoints
---------
GET  /health            Liveness + artifact check
GET  /version           Library versions
POST /predict           Single-sample prediction
POST /predict/batch     Batch prediction (max 1 000 samples)

Middleware
----------
RequestIDMiddleware   Injects ``X-Request-ID`` header + structlog context var.
LoggingMiddleware    Logs method, path, status, latency — never raw features.

Usage::

    uvicorn pqc_ids.serving.api:app --host 0.0.0.0 --port 8000 --reload
    make serve
"""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import lightgbm as lgb
import sklearn
import structlog
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from pqc_ids.logging_setup import configure_logging
from pqc_ids.serving.inference import InferenceEngine
from pqc_ids.serving.schemas import (
    BatchPredictionResponse,
    DriftReport,
    HandshakeFeatures,
    HealthResponse,
    PredictionResponse,
)

configure_logging()
log = structlog.get_logger(__name__)

_MAX_BATCH_SIZE = 1_000


# ── Lifespan ──────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    log.info("api.startup")
    InferenceEngine.get()
    yield
    log.info("api.shutdown")


# ── App ───────────────────────────────────────────────────────────────────

app = FastAPI(
    title="PQC-IDS Inference API",
    description="Post-Quantum TLS Intrusion Detection System",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Middleware ─────────────────────────────────────────────────────────────


class RequestIDMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response


class LoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        t0 = time.perf_counter()
        response = await call_next(request)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        extra: dict[str, Any] = {}

        # For /predict responses, extract prediction fields from body
        if request.url.path == "/predict" and response.status_code == 200:
            try:
                import json as _json

                body_bytes = b""
                async for chunk in response.body_iterator:  # type: ignore
                    body_bytes += chunk if isinstance(chunk, bytes) else chunk.encode()
                body = _json.loads(body_bytes)
                extra["label"] = body.get("label")
                extra["probability"] = body.get("probability")
                extra["model_version"] = body.get("model_version")
                # Rebuild the response since we consumed the body iterator
                response = Response(
                    content=body_bytes,
                    status_code=response.status_code,
                    headers=dict(response.headers),
                    media_type=response.media_type,
                )
            except Exception:
                pass  # never break the request path for logging

        log.info(
            "api.request",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            latency_ms=latency_ms,
            **extra,
        )
        return response


app.add_middleware(LoggingMiddleware)
app.add_middleware(RequestIDMiddleware)


# ── Global exception handler ───────────────────────────────────────────────


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    request_id = structlog.contextvars.get_contextvars().get("request_id", "unknown")
    log.exception("api.unhandled_exception", exc_type=type(exc).__name__, detail=str(exc))
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "request_id": request_id,
            "timestamp": datetime.now(tz=UTC).isoformat(),
        },
    )


# ── Endpoints ──────────────────────────────────────────────────────────────


@app.get("/health", response_model=HealthResponse, tags=["ops"])
async def health() -> HealthResponse:
    engine = InferenceEngine.get()
    return HealthResponse(
        status="ok",
        model_version=engine.model_version,
        artifacts_loaded=True,
    )


@app.get("/version", tags=["ops"])
async def version() -> dict[str, Any]:
    engine = InferenceEngine.get()
    meta = engine._meta
    return {
        "model_version": engine.model_version,
        "sklearn_version": str(meta.get("sklearn_version", sklearn.__version__)),
        "lightgbm_version": str(meta.get("lightgbm_version", lgb.__version__)),
        "training_date": str(meta.get("training_date", "")),
    }


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
async def predict(features: HandshakeFeatures) -> PredictionResponse:
    engine = InferenceEngine.get()
    return engine.predict(features)


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    tags=["inference"],
)
async def predict_batch(batch: list[HandshakeFeatures]) -> BatchPredictionResponse:
    if len(batch) == 0:
        raise HTTPException(status_code=422, detail="Batch must contain at least one sample.")
    if len(batch) > _MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=422,
            detail=f"Batch size {len(batch)} exceeds maximum of {_MAX_BATCH_SIZE}.",
        )
    t0 = time.perf_counter()
    engine = InferenceEngine.get()
    predictions = engine.predict_batch(batch)
    total_ms = round((time.perf_counter() - t0) * 1000, 2)
    return BatchPredictionResponse(
        predictions=predictions,
        count=len(predictions),
        total_latency_ms=total_ms,
    )


@app.post("/drift/check", response_model=DriftReport, tags=["monitoring"])
async def check_drift(batch: list[HandshakeFeatures]) -> DriftReport:
    if len(batch) < 10:
        raise HTTPException(status_code=422, detail="Need at least 10 samples for drift detection.")

    engine = InferenceEngine.get()

    # We must transform the data exactly like we do in predict_batch
    import pandas as pd

    raws = [
        {k: (float("nan") if v is None else v) for k, v in f.to_column_dict().items()}
        for f in batch
    ]
    df = pd.DataFrame(raws)
    X_transformed = engine._run_pipeline(df)
    df_transformed = pd.DataFrame(X_transformed, columns=engine._feature_names)

    from pqc_ids.monitoring.drift import DriftDetector

    if not hasattr(app.state, "drift_detector"):
        app.state.drift_detector = DriftDetector()

    return app.state.drift_detector.detect(df_transformed)


def main() -> None:
    import uvicorn

    uvicorn.run("pqc_ids.serving.api:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    main()
