"""Pydantic v2 request / response schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field


class TLSFlowFeatures(BaseModel):
    """Input features representing a single TLS network flow."""

    duration_ms: float = Field(..., ge=0.0, description="Flow duration in milliseconds")
    packet_count: int = Field(..., ge=1, description="Total packets in the flow")
    byte_count: int = Field(..., ge=0, description="Total bytes transferred")
    cipher_suite_id: int = Field(..., description="Numeric cipher suite identifier")
    tls_version: str = Field(..., description="TLS version string, e.g. 'TLSv1.3'")
    # Add additional PQC-specific fields here as the dataset evolves

    model_config = {"frozen": True}


class PredictionRequest(BaseModel):
    flow: TLSFlowFeatures


class PredictionResponse(BaseModel):
    is_intrusion: bool
    confidence: float = Field(..., ge=0.0, le=1.0)
    model_version: str
    latency_ms: float


class BatchPredictionRequest(BaseModel):
    flows: list[TLSFlowFeatures] = Field(..., min_length=1, max_length=1000)


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
    total_latency_ms: float


class HealthResponse(BaseModel):
    status: str
    version: str
