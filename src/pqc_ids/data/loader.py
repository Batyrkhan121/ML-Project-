"""Raw dataset loading from CSV / Parquet files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import structlog

from pqc_ids.config import RAW_DIR

log = structlog.get_logger(__name__)


def load_raw(path: Path | None = None) -> pd.DataFrame:
    """Load the raw dataset from *path* (defaults to RAW_DIR).

    Raises FileNotFoundError if no CSV or Parquet files are found.
    """
    search_dir = path or RAW_DIR
    files = list(search_dir.glob("*.parquet")) + list(search_dir.glob("*.csv"))

    if not files:
        raise FileNotFoundError(f"No dataset files found in {search_dir}")

    frames: list[pd.DataFrame] = []
    for f in sorted(files):
        log.info("data.loading", filename=f.name, size_bytes=f.stat().st_size)
        if f.suffix == ".parquet":
            frames.append(pd.read_parquet(f))
        else:
            frames.append(pd.read_csv(f))

    df = pd.concat(frames, ignore_index=True)
    log.info("data.loaded", total_rows=len(df), total_cols=len(df.columns))
    return df
