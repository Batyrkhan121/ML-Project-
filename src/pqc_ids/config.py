"""Central configuration for PQC-IDS.

All filesystem paths resolve relative to this file so the package is portable
across environments without requiring environment variables.
"""

from __future__ import annotations

from pathlib import Path

# config.py is at src/pqc_ids/config.py
# three .parent hops reach the repository root
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent

# ── Data directories ──────────────────────────────────────────────────────
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
EXTERNAL_DIR: Path = DATA_DIR / "external"

# ── Artifact directories ──────────────────────────────────────────────────
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
MODELS_DIR: Path = ARTIFACTS_DIR / "models"
REPORTS_DIR: Path = ARTIFACTS_DIR / "reports"
FIGURES_DIR: Path = ARTIFACTS_DIR / "figures"

# ── Config directory ──────────────────────────────────────────────────────
CONFIGS_DIR: Path = PROJECT_ROOT / "configs"

# ── Reproducibility ───────────────────────────────────────────────────────
RANDOM_STATE: int = 42

# ── Model versioning ──────────────────────────────────────────────────────
MODEL_VERSION: str = "v1"
MODEL_ARTIFACT_PATH: Path = MODELS_DIR / f"pqc_ids_{MODEL_VERSION}.joblib"
REPORT_PATH: Path = REPORTS_DIR / f"metrics_{MODEL_VERSION}.json"


def _ensure_dirs() -> None:
    for directory in (
        RAW_DIR,
        PROCESSED_DIR,
        EXTERNAL_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


_ensure_dirs()
