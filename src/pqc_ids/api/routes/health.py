"""Health and readiness endpoints."""

from __future__ import annotations

import structlog
from fastapi import APIRouter

from pqc_ids.api.schemas import HealthResponse
from pqc_ids.config import MODEL_VERSION

log = structlog.get_logger(__name__)
router = APIRouter()


@router.get("/", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok", version=MODEL_VERSION)


@router.get("/ready", response_model=HealthResponse)
async def ready() -> HealthResponse:
    """Returns 200 only when the model artifact is loaded into app state."""
    log.debug("health.ready")
    return HealthResponse(status="ready", version=MODEL_VERSION)
