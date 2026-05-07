"""Preprocessing pipeline: read raw CSV → fit pipeline on train → save parquet + artifacts.

Usage::

    python -m pqc_ids.data.preprocess_and_save
    python -m pqc_ids.data.preprocess_and_save --input path/to/ml_features_and_labels.csv

Outputs
-------
data/processed/train.parquet
data/processed/val.parquet
data/processed/test.parquet          (feature matrix + label column)
artifacts/feature_pipeline.joblib    (fitted sklearn Pipeline)
artifacts/reports/feature_names.json (ordered list of output feature names)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import structlog

# Allow running as `python src/pqc_ids/data/preprocess_and_save.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from pqc_ids.config import ARTIFACTS_DIR, PROCESSED_DIR, RAW_DIR, REPORTS_DIR
from pqc_ids.features.pipeline import build_feature_pipeline
from pqc_ids.features.schema import (
    BINARY,
    CONTINUOUS,
    SPLIT_COL,
    TARGET,
    validate_input_columns,
)
from pqc_ids.logging_setup import configure_logging

configure_logging()
log = structlog.get_logger(__name__)

_FEATURE_COLS: list[str] = CONTINUOUS + BINARY
_PIPELINE_PATH: Path = ARTIFACTS_DIR / "feature_pipeline.joblib"
_FEATURE_NAMES_PATH: Path = REPORTS_DIR / "feature_names.json"


def _load(src: Path) -> pd.DataFrame:
    log.info("preprocess.loading", src=str(src))
    df = pd.read_csv(src)
    validate_input_columns(df)
    log.info("preprocess.loaded", rows=len(df), cols=len(df.columns))
    return df


def _split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    counts = df[SPLIT_COL].value_counts().to_dict()
    log.info("preprocess.split_counts", **counts)
    train = df[df[SPLIT_COL] == "train"].reset_index(drop=True)
    val = df[df[SPLIT_COL] == "val"].reset_index(drop=True)
    test = df[df[SPLIT_COL] == "test"].reset_index(drop=True)
    if train.empty or val.empty or test.empty:
        raise ValueError(
            f"One or more splits are empty. Found split values: {df[SPLIT_COL].unique().tolist()}"
        )
    return train, val, test


def _log_variance_removed(pipeline: object) -> list[str]:
    """Return names of columns dropped by VarianceThreshold and log them."""
    from sklearn.pipeline import Pipeline as SKPipeline  # local import for type hint

    assert isinstance(pipeline, SKPipeline)
    vt = pipeline["variance_filter"]
    structure = pipeline["structure"]

    # Names entering VarianceThreshold = names leaving ColumnTransformer
    ct_names: list[str] = list(structure.get_feature_names_out())
    support: list[bool] = vt.get_support().tolist()
    removed = [name for name, keep in zip(ct_names, support, strict=False) if not keep]
    survived = [name for name, keep in zip(ct_names, support, strict=False) if keep]

    log.info(
        "preprocess.variance_filter",
        n_before=len(ct_names),
        n_after=len(survived),
        n_removed=len(removed),
        removed=removed,
    )
    return removed


def _log_train_stats(X: pd.DataFrame) -> None:
    """Log mean and std of continuous columns after scaling (should be ≈0 and ≈1)."""
    cont_cols = [c for c in X.columns if c.startswith(("na_imputed__", "cont_rest__"))]
    means = X[cont_cols].mean().round(6).to_dict()
    stds = X[cont_cols].std().round(6).to_dict()
    log.info("preprocess.train_continuous_mean", **means)
    log.info("preprocess.train_continuous_std", **stds)


def run(input_path: Path) -> None:
    # ── Load ──────────────────────────────────────────────────────────────
    df = _load(input_path)
    train_raw, val_raw, test_raw = _split(df)

    # ── Fit pipeline on train features ONLY ───────────────────────────────
    X_train = train_raw[_FEATURE_COLS]
    y_train = train_raw[TARGET].reset_index(drop=True)

    log.info("preprocess.fitting", n_train=len(X_train), n_features=len(_FEATURE_COLS))
    pipeline = build_feature_pipeline()
    pipeline.fit(X_train)
    log.info("preprocess.fit_done")

    _log_variance_removed(pipeline)

    # ── Transform all three splits ────────────────────────────────────────
    X_train_t = pipeline.transform(X_train)
    X_val_t = pipeline.transform(val_raw[_FEATURE_COLS])
    X_test_t = pipeline.transform(test_raw[_FEATURE_COLS])

    log.info(
        "preprocess.transform_done",
        train_shape=list(X_train_t.shape),
        val_shape=list(X_val_t.shape),
        test_shape=list(X_test_t.shape),
    )

    _log_train_stats(X_train_t)

    # ── Attach labels ─────────────────────────────────────────────────────
    train_out = X_train_t.assign(**{TARGET: y_train.values})
    val_out = X_val_t.assign(**{TARGET: val_raw[TARGET].values})
    test_out = X_test_t.assign(**{TARGET: test_raw[TARGET].values})

    # ── Save parquet ──────────────────────────────────────────────────────
    train_out.to_parquet(PROCESSED_DIR / "train.parquet", index=False)
    val_out.to_parquet(PROCESSED_DIR / "val.parquet", index=False)
    test_out.to_parquet(PROCESSED_DIR / "test.parquet", index=False)
    log.info(
        "preprocess.parquet_saved",
        train=str(PROCESSED_DIR / "train.parquet"),
        val=str(PROCESSED_DIR / "val.parquet"),
        test=str(PROCESSED_DIR / "test.parquet"),
    )

    # ── Save pipeline artifact ────────────────────────────────────────────
    joblib.dump(pipeline, _PIPELINE_PATH)
    log.info("preprocess.pipeline_saved", path=str(_PIPELINE_PATH))

    # ── Save feature names report ─────────────────────────────────────────
    feature_names: list[str] = list(X_train_t.columns)
    _FEATURE_NAMES_PATH.write_text(json.dumps(feature_names, indent=2))
    log.info(
        "preprocess.feature_names_saved",
        n=len(feature_names),
        path=str(_FEATURE_NAMES_PATH),
    )


def _cli() -> None:
    parser = argparse.ArgumentParser(description="PQC-IDS feature preprocessing")
    parser.add_argument(
        "--input",
        type=Path,
        default=RAW_DIR / "ml_features_and_labels.csv",
        help="Path to raw CSV (default: data/raw/ml_features_and_labels.csv)",
    )
    args = parser.parse_args()

    if not args.input.exists():
        log.error("preprocess.input_not_found", path=str(args.input))
        sys.exit(1)

    run(args.input)


if __name__ == "__main__":
    _cli()
