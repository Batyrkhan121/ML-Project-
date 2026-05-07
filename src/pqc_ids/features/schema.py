"""Column schema for ml_features_and_labels.csv.

Single source of truth for feature names. All other modules import from here;
never hardcode column names elsewhere.
"""

from __future__ import annotations

import pandas as pd

# ── Continuous features (8) ───────────────────────────────────────────────
# Ordered to match the original CSV column order.
CONTINUOUS: list[str] = [
    "e2c_total_bytes",
    "e4_entropy_h",
    "e5_entropy_c",
    "e6_time_char",
    "e6b_flow_duration_ms",
    "e2_client_size",
    "e2_client_record_len",
    "e2_server_record_len",
]

# Subset of CONTINUOUS that contain NaN (missingness is itself a signal).
NA_NUMERIC: list[str] = [
    "e5_entropy_c",
    "e6_time_char",
    "e2_client_size",
    "e2_server_record_len",
]

# ── Boolean / one-hot features (24) ──────────────────────────────────────
BINARY: list[str] = [
    "e3_cert_parsed",
    "e1_alg_suite_Unknown(0x11eb)",
    "e1_alg_suite_Unknown(0x11ec)",
    "e1_alg_suite_mlkem1024",
    "e1_alg_suite_mlkem768",
    "e1_alg_suite_x25519",
    "e1_alg_suite_nan",
    "e8_proto_context_TLSv1.2_or_older",
    "e8_proto_context_TLSv1.3",
    "e9_conn_outcome_Failure",
    "e9_conn_outcome_Incomplete",
    "e9_conn_outcome_Success",
    "e3_sig_alg_Unknown(0x0028)",
    "e3_sig_alg_nan",
    "e1b_tls_version_SSL3.0",
    "e1b_tls_version_TLS1.0",
    "e1b_ciphersuite_2",
    "e1b_ciphersuite_54",
    "e1b_ciphersuite_60",
    "e2b_tls_version_SSL3.0",
    "e2b_tls_version_TLS1.0",
    "e2b_ciphersuite_2",
    "e2b_ciphersuite_54",
    "e2b_ciphersuite_60",
]

# ── Meta / non-feature columns ────────────────────────────────────────────
META_COLS: list[str] = ["label", "split", "taxonomy", "ID"]
TARGET: str = "label"
SPLIT_COL: str = "split"

# ── Convenience sets (used internally) ───────────────────────────────────
_ALL_EXPECTED: frozenset[str] = frozenset(CONTINUOUS) | frozenset(BINARY) | frozenset(META_COLS)


def validate_input_columns(df: pd.DataFrame) -> None:
    """Raise ValueError if *df* does not have exactly the expected columns."""
    actual = set(df.columns)
    missing = _ALL_EXPECTED - actual
    extra = actual - _ALL_EXPECTED
    if missing or extra:
        parts: list[str] = []
        if missing:
            parts.append(f"missing={sorted(missing)}")
        if extra:
            parts.append(f"extra={sorted(extra)}")
        raise ValueError(f"Column mismatch — {'; '.join(parts)}")
