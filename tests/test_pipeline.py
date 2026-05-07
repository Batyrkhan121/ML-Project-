import numpy as np
import pandas as pd
import pytest

from pqc_ids.features.pipeline import build_feature_pipeline
from pqc_ids.features.schema import BINARY, CONTINUOUS


def test_pipeline_no_leakage(raw_train_df, raw_val_df):
    pipe1 = build_feature_pipeline()
    pipe1.fit(raw_train_df)
    res1 = pipe1.transform(raw_val_df)

    pipe2 = build_feature_pipeline()
    combined = pd.concat([raw_train_df, raw_val_df])
    pipe2.fit(combined)
    res2 = pipe2.transform(raw_val_df)

    # Pick a continuous column to check
    cont_cols = [
        c for c in res1.columns if c.startswith("cont_rest__") or c.startswith("na_imputed__")
    ]
    if cont_cols:
        col = cont_cols[0]
        assert not np.allclose(res1[col], res2[col])


def test_pipeline_no_nan(raw_val_df, fitted_pipeline):
    feat_cols = CONTINUOUS + BINARY
    res = fitted_pipeline.transform(raw_val_df[feat_cols])
    assert res.isna().sum().sum() == 0


def test_pipeline_deterministic_columns(raw_train_df):
    pipe1 = build_feature_pipeline()
    res1 = pipe1.fit_transform(raw_train_df)

    pipe2 = build_feature_pipeline()
    res2 = pipe2.fit_transform(raw_train_df)

    assert list(res1.columns) == list(res2.columns)


def test_pipeline_handles_missing(raw_train_df, fitted_pipeline):
    feat_cols = CONTINUOUS + BINARY
    df = raw_train_df[feat_cols].copy().iloc[:1]
    df.loc[:, "e5_entropy_c"] = np.nan
    res = fitted_pipeline.transform(df)
    assert "na_indicator__missingindicator_e5_entropy_c" in res.columns
    assert res["na_indicator__missingindicator_e5_entropy_c"].iloc[0] == 1.0


def test_pipeline_rejects_bad_schema(raw_train_df, fitted_pipeline):
    df = raw_train_df.copy()
    df = df.drop(columns=["e5_entropy_c"])
    with pytest.raises(ValueError):
        fitted_pipeline.transform(df)
