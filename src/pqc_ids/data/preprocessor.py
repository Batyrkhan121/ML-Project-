"""Data cleaning and type normalisation."""

from __future__ import annotations

import pandas as pd
import structlog

log = structlog.get_logger(__name__)

# Columns that must be present in the raw dataset
REQUIRED_COLUMNS: list[str] = [
    "duration_ms",
    "packet_count",
    "byte_count",
    "cipher_suite_id",
    "tls_version",
    "label",
]


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and normalise *df*. Returns a copy; never mutates input."""
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = df.copy()

    before = len(out)
    out = out.dropna(subset=REQUIRED_COLUMNS)
    dropped = before - len(out)
    if dropped:
        log.warning("data.dropped_nulls", count=dropped)

    # Ensure correct dtypes
    out["duration_ms"] = out["duration_ms"].astype(float)
    out["packet_count"] = out["packet_count"].astype(int)
    out["byte_count"] = out["byte_count"].astype(int)
    out["cipher_suite_id"] = out["cipher_suite_id"].astype(int)
    out["label"] = out["label"].astype(int)

    log.info("data.preprocessed", rows=len(out), cols=len(out.columns))
    return out
