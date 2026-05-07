"""Model artifact registry helper."""

from __future__ import annotations

import json
from pathlib import Path

import structlog

from pqc_ids.config import MODELS_DIR, REPORTS_DIR

log = structlog.get_logger(__name__)


def list_versions() -> list[dict[str, object]]:
    """Return metadata for all model artifacts found in MODELS_DIR."""
    versions: list[dict[str, object]] = []
    for artifact in sorted(MODELS_DIR.glob("lgbm_ids_*.joblib")):
        version = artifact.stem.replace("lgbm_ids_", "")
        report = REPORTS_DIR / f"metrics_{version}.json"
        entry: dict[str, object] = {
            "version": version,
            "artifact": str(artifact),
            "size_bytes": artifact.stat().st_size,
            "metrics": json.loads(report.read_text()) if report.exists() else None,
        }
        versions.append(entry)

    log.info("registry.listed", count=len(versions))
    return versions


def latest_artifact() -> Path:
    """Return the path to the most recently modified model artifact."""
    artifacts = sorted(MODELS_DIR.glob("lgbm_ids_*.joblib"), key=lambda p: p.stat().st_mtime)
    if not artifacts:
        raise FileNotFoundError(f"No model artifacts found in {MODELS_DIR}")
    return artifacts[-1]
