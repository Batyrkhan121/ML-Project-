"""Download and validate the PQC-IDS dataset.

Usage::

    python scripts/download_data.py
    make data
"""
from __future__ import annotations

import sys
from pathlib import Path

import structlog

# Ensure src/ is on the path when running as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pqc_ids.config import RAW_DIR
from pqc_ids.logging_setup import configure_logging

configure_logging()
log = structlog.get_logger(__name__)


def main() -> None:
    log.info("download.start", destination=str(RAW_DIR))
    # TODO: implement actual dataset download
    # Example:
    #   url = "https://example.com/pqc_ids_dataset.parquet"
    #   response = httpx.get(url, follow_redirects=True)
    #   (RAW_DIR / "dataset.parquet").write_bytes(response.content)
    log.warning("download.not_implemented", hint="Add dataset URL to this script.")
    log.info("download.done")


if __name__ == "__main__":
    main()
