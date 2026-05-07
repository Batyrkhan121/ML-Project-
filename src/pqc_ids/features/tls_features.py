"""PQC-specific TLS flow feature extractors."""

from __future__ import annotations

import numpy as np
import pandas as pd
import structlog
from sklearn.base import BaseEstimator, TransformerMixin

log = structlog.get_logger(__name__)

# Known PQC cipher suite IDs (CRYSTALS-Kyber / ML-KEM variants)
PQC_CIPHER_SUITES: frozenset[int] = frozenset(
    range(0x6399, 0x63A2)  # placeholder range; update with IANA assignments
)


class TLSFeatureExtractor(BaseEstimator, TransformerMixin):
    """Derive PQC-aware features from raw TLS flow columns."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> TLSFeatureExtractor:
        log.info("features.fit", rows=len(X))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        out["bytes_per_packet"] = out["byte_count"] / out["packet_count"].clip(lower=1)
        out["log_duration"] = np.log1p(out["duration_ms"])
        out["is_pqc_suite"] = out["cipher_suite_id"].isin(PQC_CIPHER_SUITES).astype(int)
        log.debug("features.transform", rows=len(out), new_cols=3)
        return out
