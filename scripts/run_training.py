"""Training pipeline CLI wrapper.

Usage::

    python scripts/run_training.py --config configs/training.yaml
    make train
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import structlog

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pqc_ids.data.loader import load_raw
from pqc_ids.data.preprocessor import preprocess
from pqc_ids.data.splitter import split
from pqc_ids.logging_setup import configure_logging
from pqc_ids.models.trainer import train

configure_logging()
log = structlog.get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="PQC-IDS training pipeline")
    parser.add_argument("--config", type=Path, default=Path("configs/training.yaml"))
    args = parser.parse_args()

    log.info("pipeline.start", config=str(args.config))
    raw = load_raw()
    clean = preprocess(raw)
    train_df, val_df, _test_df = split(clean)
    train(train_df, val_df, config_path=args.config)
    log.info("pipeline.done")


if __name__ == "__main__":
    main()
