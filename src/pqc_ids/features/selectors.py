"""Feature selection wrappers."""

from __future__ import annotations

import pandas as pd
import structlog
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectKBest, f_classif

log = structlog.get_logger(__name__)


class TopKSelector(BaseEstimator, TransformerMixin):
    """Select the top-K features by ANOVA F-score."""

    def __init__(self, k: int = 50) -> None:
        self.k = k
        self._selector: SelectKBest | None = None
        self._selected_cols: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> TopKSelector:
        self._selector = SelectKBest(score_func=f_classif, k=min(self.k, X.shape[1]))
        self._selector.fit(X, y)
        mask = self._selector.get_support()
        self._selected_cols = list(X.columns[mask])
        log.info("selector.fit", selected=len(self._selected_cols), total=X.shape[1])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self._selector is None:
            raise RuntimeError("TopKSelector must be fitted before transform.")
        return X[self._selected_cols]
