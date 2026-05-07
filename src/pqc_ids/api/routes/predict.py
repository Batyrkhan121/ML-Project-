"""Prediction endpoints."""

from __future__ import annotations

import time

import pandas as pd
import structlog
from fastapi import APIRouter, HTTPException, Request

from pqc_ids.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    PredictionRequest,
    PredictionResponse,
)
from pqc_ids.config import MODEL_VERSION

log = structlog.get_logger(__name__)
router = APIRouter()


@router.post("/", response_model=PredictionResponse)
async def predict(body: PredictionRequest, request: Request) -> PredictionResponse:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    t0 = time.perf_counter()
    is_intrusion, confidence = predictor.predict_one(body.flow.model_dump())
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    return PredictionResponse(
        is_intrusion=is_intrusion,
        confidence=confidence,
        model_version=MODEL_VERSION,
        latency_ms=latency_ms,
    )


@router.post("/batch", response_model=BatchPredictionResponse)
async def predict_batch(body: BatchPredictionRequest, request: Request) -> BatchPredictionResponse:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    df = pd.DataFrame([f.model_dump() for f in body.flows])
    t0 = time.perf_counter()
    flags, confidences = predictor.predict_batch(df)
    total_latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    predictions = [
        PredictionResponse(
            is_intrusion=flag,
            confidence=conf,
            model_version=MODEL_VERSION,
            latency_ms=round(total_latency_ms / len(body.flows), 2),
        )
        for flag, conf in zip(flags, confidences, strict=False)
    ]
    return BatchPredictionResponse(predictions=predictions, total_latency_ms=total_latency_ms)
