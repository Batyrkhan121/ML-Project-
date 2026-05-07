"""FastAPI application factory."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import structlog
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from pqc_ids.api.middleware import LoggingMiddleware, RequestIDMiddleware
from pqc_ids.api.routes.health import router as health_router
from pqc_ids.api.routes.predict import router as predict_router
from pqc_ids.logging_setup import configure_logging
from pqc_ids.models.predictor import Predictor

log = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    configure_logging()
    log.info("pqc_ids.startup", version=app.version)
    app.state.predictor = Predictor()
    yield
    log.info("pqc_ids.shutdown")
    del app.state.predictor


def create_app() -> FastAPI:
    app = FastAPI(
        title="PQC-IDS API",
        description="Post-Quantum TLS Intrusion Detection REST service",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(LoggingMiddleware)
    app.add_middleware(RequestIDMiddleware)
    app.include_router(health_router, prefix="/health", tags=["health"])
    app.include_router(predict_router, prefix="/predict", tags=["predict"])
    return app


app = create_app()


def main() -> None:
    uvicorn.run("pqc_ids.api.app:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    main()
