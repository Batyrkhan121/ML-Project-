"""Package the latest model artifact with a metadata JSON sidecar.

Usage::

    python scripts/export_model.py
"""
from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import structlog

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pqc_ids.config import MODEL_ARTIFACT_PATH, MODEL_VERSION, REPORTS_DIR
from pqc_ids.logging_setup import configure_logging
from pqc_ids.models.registry import latest_artifact

configure_logging()
log = structlog.get_logger(__name__)


def main() -> None:
    artifact = latest_artifact()
    export_dir = artifact.parent / "exports" / MODEL_VERSION
    export_dir.mkdir(parents=True, exist_ok=True)

    dest = export_dir / artifact.name
    shutil.copy2(artifact, dest)

    report_src = REPORTS_DIR / f"metrics_{MODEL_VERSION}.json"
    metrics = json.loads(report_src.read_text()) if report_src.exists() else {}

    metadata = {
        "model_version": MODEL_VERSION,
        "artifact": artifact.name,
        "exported_at": datetime.now(tz=timezone.utc).isoformat(),
        "metrics": metrics,
    }
    (export_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    log.info("export.done", dest=str(dest), version=MODEL_VERSION)


if __name__ == "__main__":
    main()
