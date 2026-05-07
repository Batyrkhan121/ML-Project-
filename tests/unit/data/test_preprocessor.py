"""Unit tests for data.preprocessor."""

from __future__ import annotations

import pandas as pd
import pytest

from pqc_ids.data.preprocessor import REQUIRED_COLUMNS, preprocess


def test_preprocess_returns_copy(sample_dataframe: pd.DataFrame) -> None:
    result = preprocess(sample_dataframe)
    assert result is not sample_dataframe


def test_preprocess_preserves_columns(sample_dataframe: pd.DataFrame) -> None:
    result = preprocess(sample_dataframe)
    for col in REQUIRED_COLUMNS:
        assert col in result.columns


def test_preprocess_raises_on_missing_column(sample_dataframe: pd.DataFrame) -> None:
    bad = sample_dataframe.drop(columns=["label"])
    with pytest.raises(ValueError, match="Missing required columns"):
        preprocess(bad)


def test_preprocess_drops_nulls() -> None:
    df = pd.DataFrame(
        {
            "duration_ms": [1.0, None],
            "packet_count": [5, 3],
            "byte_count": [100, 200],
            "cipher_suite_id": [1, 2],
            "tls_version": ["TLSv1.3", "TLSv1.3"],
            "label": [0, 1],
        }
    )
    result = preprocess(df)
    assert len(result) == 1
