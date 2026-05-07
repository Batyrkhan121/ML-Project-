"""sklearn Pipeline for PQC-IDS feature engineering.

Column name contract after ColumnTransformer (step 'structure'):
  na_imputed__<col>              — imputed continuous value   → scaled
  na_indicator__missingindicator_<col> — binary missingness flag → passthrough
  cont_rest__<col>               — continuous, no NaN         → scaled
  binary__<col>                  — original boolean (as int)  → passthrough

VarianceThreshold may remove near-constant columns from any group.
_ContinuousScaler then scales only the surviving continuous columns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import structlog
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from pqc_ids.features.schema import BINARY, CONTINUOUS, NA_NUMERIC

log = structlog.get_logger(__name__)

# Columns without NaN (the four continuous cols that are always present)
_CONT_REST: list[str] = [c for c in CONTINUOUS if c not in NA_NUMERIC]

# Prefix tuples that identify continuous columns after ColumnTransformer
_CONT_PREFIXES: tuple[str, ...] = ("na_imputed__", "cont_rest__")


# ── Step 1: bool → int ────────────────────────────────────────────────────


def _bool_to_int(X: pd.DataFrame) -> pd.DataFrame:
    """Cast all bool columns to int8 in-place (copy first)."""
    bool_cols = X.select_dtypes(include="bool").columns
    if len(bool_cols) == 0:
        return X
    out = X.copy()
    out[bool_cols] = out[bool_cols].astype(np.int8)
    return out


# ── Step 4: scale continuous, passthrough binary ─────────────────────────


class _ContinuousScaler(BaseEstimator, TransformerMixin):
    """Apply StandardScaler to continuous columns; pass binary/indicator through.

    Identifies continuous columns at fit time by checking whether their name
    starts with one of ``_CONT_PREFIXES``.  This makes the scaler robust to
    VarianceThreshold removing any subset of columns before it.
    """

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> _ContinuousScaler:
        self._cont_cols: list[str] = [c for c in X.columns if c.startswith(_CONT_PREFIXES)]
        self._all_cols: list[str] = list(X.columns)
        self._scaler = StandardScaler()
        if self._cont_cols:
            self._scaler.fit(X[self._cont_cols])
        self.feature_names_out_: np.ndarray = np.array(self._all_cols, dtype=object)
        log.debug(
            "scaler.fit",
            n_continuous=len(self._cont_cols),
            n_binary=len(self._all_cols) - len(self._cont_cols),
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        if self._cont_cols:
            out[self._cont_cols] = self._scaler.transform(X[self._cont_cols])
        return out

    def get_feature_names_out(self, input_features: np.ndarray | None = None) -> np.ndarray:
        return self.feature_names_out_


# ── Public factory ────────────────────────────────────────────────────────


def build_feature_pipeline() -> Pipeline:
    """Return an unfitted sklearn Pipeline for PQC-IDS feature engineering.

    Steps
    -----
    bool_to_int
        Casts bool columns to int8 so downstream transformers receive numeric data.
    structure  (ColumnTransformer)
        * na_imputed  : SimpleImputer(median) on NA_NUMERIC  → 4 columns
        * na_indicator: MissingIndicator(all) on NA_NUMERIC  → 4 binary flag columns
        * cont_rest   : passthrough on the 4 non-NaN continuous columns
        * binary      : passthrough on 24 boolean columns
    variance_filter (VarianceThreshold)
        Removes near-constant features (threshold=0.001).
    scale (_ContinuousScaler)
        StandardScaler on continuous columns; binary/indicator columns unchanged.

    Notes
    -----
    * ``set_output(transform='pandas')`` is applied to every step so that
      column names propagate correctly through the whole chain.
    * The pipeline must be fit on training data only; call
      ``pipeline.fit(X_train)`` then ``pipeline.transform(X_*)`` for
      validation and test sets.
    * The artifact is serialisable via ``joblib.dump`` with no sklearn
      version-specific hooks required.
    """
    # Step 1
    bool_transformer = FunctionTransformer(_bool_to_int, feature_names_out="one-to-one")
    bool_transformer.set_output(transform="pandas")

    # Step 2: ColumnTransformer
    imputer = SimpleImputer(strategy="median")
    indicator = MissingIndicator(features="all")

    structure = ColumnTransformer(
        transformers=[
            ("na_imputed", imputer, NA_NUMERIC),
            ("na_indicator", indicator, NA_NUMERIC),
            ("cont_rest", "passthrough", _CONT_REST),
            ("binary", "passthrough", BINARY),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    structure.set_output(transform="pandas")

    # Step 3: VarianceThreshold
    vt = VarianceThreshold(threshold=0.001)
    vt.set_output(transform="pandas")

    # Step 4: Selective scaler
    scaler = _ContinuousScaler()

    pipeline = Pipeline(
        steps=[
            ("bool_to_int", bool_transformer),
            ("structure", structure),
            ("variance_filter", vt),
            ("scale", scaler),
        ]
    )

    log.info("pipeline.built", steps=[name for name, _ in pipeline.steps])
    return pipeline
