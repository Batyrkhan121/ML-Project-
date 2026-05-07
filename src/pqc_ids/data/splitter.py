"""Train / validation / test split logic."""

from __future__ import annotations

import pandas as pd
import structlog
from sklearn.model_selection import train_test_split

from pqc_ids.config import RANDOM_STATE

log = structlog.get_logger(__name__)


def split(
    df: pd.DataFrame,
    *,
    label_col: str = "label",
    test_size: float = 0.2,
    val_size: float = 0.1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (train, val, test) DataFrames with stratified splits."""
    X = df.drop(columns=[label_col])
    y = df[label_col]

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )
    relative_val = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=relative_val,
        random_state=RANDOM_STATE,
        stratify=y_train_val,
    )

    train = pd.concat([X_train, y_train], axis=1)
    val = pd.concat([X_val, y_val], axis=1)
    test = pd.concat([X_test, y_test], axis=1)

    log.info(
        "data.split",
        train_rows=len(train),
        val_rows=len(val),
        test_rows=len(test),
    )
    return train, val, test
