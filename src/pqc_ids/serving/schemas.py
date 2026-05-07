"""Pydantic v2 request / response schemas for PQC-IDS serving.

All 32 raw feature columns are represented.  Nine column names contain characters
that are invalid in Python identifiers (parentheses, dots) and are exposed via
``Field(alias=...)``.  Callers MUST send the original column names as JSON keys;
``model_config`` enables this with ``populate_by_name=True`` so internal code
can also use the Python-safe attribute names.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class HandshakeFeatures(BaseModel):
    """Raw 32-column TLS handshake feature vector (pre-pipeline)."""

    model_config = ConfigDict(populate_by_name=True)

    # ── Continuous features (8) ───────────────────────────────────────────────
    e2c_total_bytes: float
    e4_entropy_h: float = Field(default=0.0, ge=0.0, le=8.0)
    e5_entropy_c: float | None = Field(default=None, ge=0.0, le=8.0)
    e6_time_char: float | None = None
    e6b_flow_duration_ms: float = 0.0
    e2_client_size: float | None = None
    e2_client_record_len: float = 0.0
    e2_server_record_len: float | None = None

    # ── Boolean features (valid Python identifiers) ───────────────────────
    e3_cert_parsed: bool = False
    e1_alg_suite_mlkem1024: bool = False
    e1_alg_suite_mlkem768: bool = False
    e1_alg_suite_x25519: bool = False
    e1_alg_suite_nan: bool = False
    e9_conn_outcome_Failure: bool = False
    e9_conn_outcome_Incomplete: bool = False
    e9_conn_outcome_Success: bool = False
    e3_sig_alg_nan: bool = False
    e1b_ciphersuite_2: bool = False
    e1b_ciphersuite_54: bool = False
    e1b_ciphersuite_60: bool = False
    e2b_ciphersuite_2: bool = False
    e2b_ciphersuite_54: bool = False
    e2b_ciphersuite_60: bool = False

    # ── Boolean features requiring aliases (invalid Python identifiers) ───
    e1_alg_suite_Unknown_0x11eb: bool = Field(default=False, alias="e1_alg_suite_Unknown(0x11eb)")
    e1_alg_suite_Unknown_0x11ec: bool = Field(default=False, alias="e1_alg_suite_Unknown(0x11ec)")
    e8_proto_context_TLSv1_2_or_older: bool = Field(default=False, alias="e8_proto_context_TLSv1.2_or_older")
    e8_proto_context_TLSv1_3: bool = Field(default=False, alias="e8_proto_context_TLSv1.3")
    e3_sig_alg_Unknown_0x0028: bool = Field(default=False, alias="e3_sig_alg_Unknown(0x0028)")
    e1b_tls_version_SSL3_0: bool = Field(default=False, alias="e1b_tls_version_SSL3.0")
    e1b_tls_version_TLS1_0: bool = Field(default=False, alias="e1b_tls_version_TLS1.0")
    e2b_tls_version_SSL3_0: bool = Field(default=False, alias="e2b_tls_version_SSL3.0")
    e2b_tls_version_TLS1_0: bool = Field(default=False, alias="e2b_tls_version_TLS1.0")

    def to_column_dict(self) -> dict[str, object]:
        """Return {original_column_name: value} dict for pipeline ingestion."""
        return self.model_dump(by_alias=True)


class TopFeature(BaseModel):
    """One entry in the SHAP top-features list."""

    name: str
    value: float | None
    shap: float


class PredictionResponse(BaseModel):
    """Single-sample prediction result."""

    label: Literal["normal", "anomaly"]
    probability: float
    top_features: list[TopFeature]
    model_version: str
    latency_ms: float


class BatchPredictionResponse(BaseModel):
    """Batch prediction result wrapper."""

    predictions: list[PredictionResponse]
    count: int
    total_latency_ms: float


class HealthResponse(BaseModel):
    """Health-check response."""

    status: Literal["ok"]
    model_version: str
    artifacts_loaded: bool


class DriftFeature(BaseModel):
    name: str
    p_value: float | None = None
    psi: float | None = None


class DriftReport(BaseModel):
    drifted_features: list[DriftFeature]
    drift_score: float
    severity: Literal["low", "medium", "high"]
