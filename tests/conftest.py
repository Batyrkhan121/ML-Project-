"""Shared pytest fixtures for the PQC-IDS test suite.

Fixture scopes
--------------
module  — expensive I/O / model loading; shared across all tests in a module.
function — cheap synthetic helpers; recreated per test for isolation.

Fixture families
----------------
raw_*       Synthetic DataFrames with the original 32-column raw schema.
            Used only by test_pipeline.py; never touches data/raw/.
sample_*    100-row slices of data/processed/*.parquet.
            Used by test_train.py and as a reference for test_inference.py.
engine      Pre-loaded InferenceEngine singleton (model + SHAP explainer).
api_client  httpx.AsyncClient wired directly to the FastAPI ASGI app.
*_payload   Plain dicts that can be posted to /predict.
"""

from __future__ import annotations

import httpx
import joblib
import numpy as np
import pandas as pd
import pytest
import pytest_asyncio

from pqc_ids.config import MODEL_VERSION, MODELS_DIR, PROCESSED_DIR
from pqc_ids.features.schema import BINARY, CONTINUOUS, NA_NUMERIC

# ── Helpers ────────────────────────────────────────────────────────────────

_CONT_REST = [c for c in CONTINUOUS if c not in NA_NUMERIC]

# A normal-class TLS handshake payload (all original column names, no aliases)
NORMAL_PAYLOAD: dict = {
    "e2c_total_bytes": 7643.0,
    "e4_entropy_h": 4.9375,
    "e5_entropy_c": 5.8947,
    "e6_time_char": 1.61,
    "e6b_flow_duration_ms": 5.234003,
    "e2_client_size": 32.0,
    "e2_client_record_len": 285.0,
    "e2_server_record_len": 5330.0,
    "e3_cert_parsed": False,
    "e1_alg_suite_Unknown(0x11eb)": False,
    "e1_alg_suite_Unknown(0x11ec)": False,
    "e1_alg_suite_mlkem1024": False,
    "e1_alg_suite_mlkem768": False,
    "e1_alg_suite_x25519": True,
    "e1_alg_suite_nan": False,
    "e8_proto_context_TLSv1.2_or_older": False,
    "e8_proto_context_TLSv1.3": True,
    "e9_conn_outcome_Failure": False,
    "e9_conn_outcome_Incomplete": False,
    "e9_conn_outcome_Success": True,
    "e3_sig_alg_Unknown(0x0028)": False,
    "e3_sig_alg_nan": True,
    "e1b_tls_version_SSL3.0": False,
    "e1b_tls_version_TLS1.0": True,
    "e1b_ciphersuite_2": False,
    "e1b_ciphersuite_54": False,
    "e1b_ciphersuite_60": True,
    "e2b_tls_version_SSL3.0": False,
    "e2b_tls_version_TLS1.0": True,
    "e2b_ciphersuite_2": False,
    "e2b_ciphersuite_54": False,
    "e2b_ciphersuite_60": True,
}

# An anomaly-class payload: multiple missing features + PQC-unknown cipher suite
ANOMALY_PAYLOAD: dict = {
    "e2c_total_bytes": 312847.0,
    "e4_entropy_h": 7.9841,
    "e5_entropy_c": None,  # missing → strong anomaly signal
    "e6_time_char": None,  # missing
    "e6b_flow_duration_ms": 149.83,
    "e2_client_size": None,  # missing
    "e2_client_record_len": 512.0,
    "e2_server_record_len": None,  # missing
    "e3_cert_parsed": True,
    "e1_alg_suite_Unknown(0x11eb)": True,  # unknown PQC suite
    "e1_alg_suite_Unknown(0x11ec)": False,
    "e1_alg_suite_mlkem1024": False,
    "e1_alg_suite_mlkem768": False,
    "e1_alg_suite_x25519": False,
    "e1_alg_suite_nan": False,
    "e8_proto_context_TLSv1.2_or_older": True,
    "e8_proto_context_TLSv1.3": False,
    "e9_conn_outcome_Failure": False,
    "e9_conn_outcome_Incomplete": False,
    "e9_conn_outcome_Success": True,
    "e3_sig_alg_Unknown(0x0028)": True,
    "e3_sig_alg_nan": False,
    "e1b_tls_version_SSL3.0": False,
    "e1b_tls_version_TLS1.0": False,
    "e1b_ciphersuite_2": False,
    "e1b_ciphersuite_54": False,
    "e1b_ciphersuite_60": False,
    "e2b_tls_version_SSL3.0": False,
    "e2b_tls_version_TLS1.0": False,
    "e2b_ciphersuite_2": False,
    "e2b_ciphersuite_54": False,
    "e2b_ciphersuite_60": False,
}


def _make_raw_df(n: int, seed: int, cont_scale: float = 1.0) -> pd.DataFrame:
    """Synthetic DataFrame with the raw 32-col + meta schema.

    ``cont_scale`` multiplies the non-nullable continuous columns so that
    two DataFrames generated with different scales have clearly different
    means — used by the no-leakage pipeline test.
    """
    rng = np.random.default_rng(seed)
    data: dict = {}

    # Non-nullable continuous (scale-shifted for leakage detection)
    for col in _CONT_REST:
        data[col] = rng.uniform(100.0, 1000.0, n) * cont_scale

    # Nullable continuous (~20 % NaN)
    for col in NA_NUMERIC:
        vals = rng.uniform(0.0, 10.0, n).astype(float)
        vals[rng.random(n) < 0.20] = np.nan
        data[col] = vals

    # Boolean features
    for col in BINARY:
        data[col] = rng.choice([True, False], n)

    # Meta columns (validate_input_columns expects them)
    data["label"] = rng.integers(0, 2, n)
    data["split"] = "train"
    data["taxonomy"] = "unknown"
    data["ID"] = np.arange(n)

    return pd.DataFrame(data)


# ── Raw schema fixtures (pipeline tests only) ──────────────────────────────


@pytest.fixture(scope="module")
def raw_train_df() -> pd.DataFrame:
    """200-row synthetic raw DataFrame with unit-scale continuous features."""
    return _make_raw_df(n=200, seed=42, cont_scale=1.0)


@pytest.fixture(scope="module")
def raw_val_df() -> pd.DataFrame:
    """50-row synthetic raw DataFrame with 8× scaled continuous features.

    The scale difference ensures the leakage test detects a real statistics
    shift rather than relying on tiny floating-point differences.
    """
    return _make_raw_df(n=50, seed=99, cont_scale=8.0)


# ── Processed-parquet fixtures (train / inference / API tests) ─────────────


@pytest.fixture(scope="module")
def sample_train_df() -> pd.DataFrame:
    """200 rows sampled from data/processed/train.parquet (processed features)."""
    df = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    return df.sample(n=200, random_state=42).reset_index(drop=True)


@pytest.fixture(scope="module")
def sample_val_df() -> pd.DataFrame:
    """50 rows sampled from data/processed/val.parquet."""
    df = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    return df.sample(n=50, random_state=42).reset_index(drop=True)


@pytest.fixture(scope="module")
def sample_test_df() -> pd.DataFrame:
    """50 rows sampled from data/processed/test.parquet."""
    df = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    return df.sample(n=50, random_state=42).reset_index(drop=True)


# ── Pipeline fixture ───────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def fitted_pipeline(raw_train_df: pd.DataFrame):
    """Feature pipeline fitted on raw_train_df (feature columns only)."""
    from pqc_ids.features.pipeline import build_feature_pipeline

    feat_cols = CONTINUOUS + BINARY
    pipe = build_feature_pipeline()
    pipe.fit(raw_train_df[feat_cols])
    return pipe


# ── Artifact / engine fixtures ─────────────────────────────────────────────


@pytest.fixture(scope="module")
def loaded_artifact() -> dict:
    """Loaded pqc_ids_v1.joblib as a plain dict."""
    path = MODELS_DIR / f"pqc_ids_{MODEL_VERSION}.joblib"
    return joblib.load(path)


@pytest.fixture(scope="module")
def engine():
    """Pre-loaded InferenceEngine singleton (loads model + SHAP once)."""
    from pqc_ids.serving.inference import InferenceEngine

    return InferenceEngine.get()


# ── Payload fixtures ───────────────────────────────────────────────────────


@pytest.fixture
def sample_dataframe() -> pd.DataFrame:
    """Minimal DataFrame matching the legacy 5-col raw schema used by preprocessor / tls_features tests."""
    return pd.DataFrame(
        {
            "duration_ms": [120.5, 340.0, 0.5],
            "packet_count": [15, 30, 1],
            "byte_count": [4096, 8192, 64],
            "cipher_suite_id": [4866, 4867, 255],
            "tls_version": ["TLSv1.3", "TLSv1.3", "TLSv1.2"],
            "label": [0, 0, 1],
        }
    )


@pytest.fixture
def normal_payload() -> dict:
    return dict(NORMAL_PAYLOAD)


@pytest.fixture
def anomaly_payload() -> dict:
    return dict(ANOMALY_PAYLOAD)


# ── API client fixture ─────────────────────────────────────────────────────


@pytest_asyncio.fixture(scope="module")
async def api_client():
    """Module-scoped httpx.AsyncClient wired directly to the FastAPI ASGI app.

    The FastAPI lifespan (which loads the InferenceEngine) is triggered once
    for the whole module.  The engine singleton is reused by all tests.
    """
    from pqc_ids.serving.api import app

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client
