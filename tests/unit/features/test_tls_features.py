"""Unit tests for features.tls_features."""

from __future__ import annotations

import pandas as pd
import pytest

from pqc_ids.features.tls_features import TLSFeatureExtractor


@pytest.fixture()
def extractor() -> TLSFeatureExtractor:
    return TLSFeatureExtractor()


def test_transform_adds_expected_columns(
    extractor: TLSFeatureExtractor, sample_dataframe: pd.DataFrame
) -> None:
    extractor.fit(sample_dataframe)
    result = extractor.transform(sample_dataframe)
    assert "bytes_per_packet" in result.columns
    assert "log_duration" in result.columns
    assert "is_pqc_suite" in result.columns


def test_transform_no_division_by_zero(
    extractor: TLSFeatureExtractor, sample_dataframe: pd.DataFrame
) -> None:
    extractor.fit(sample_dataframe)
    result = extractor.transform(sample_dataframe)
    assert result["bytes_per_packet"].isna().sum() == 0
