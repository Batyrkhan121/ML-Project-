"""Structlog configuration for PQC-IDS.

Call ``configure_logging()`` once at application startup — in api/app.py lifespan,
ui/app.py main(), and each CLI script. Never call it inside library code.

Environment variables
---------------------
LOG_LEVEL   : DEBUG | INFO | WARNING | ERROR (default: INFO)
LOG_FORMAT  : json | console            (default: console in dev, json in prod)
APP_ENV     : development | production   (default: development)

Usage in any module::

    import structlog
    log = structlog.get_logger(__name__)
    log.info("event_name", key=value)
"""

from __future__ import annotations

import logging
import os
import sys

import structlog


def configure_logging(
    *,
    level: str | None = None,
    fmt: str | None = None,
) -> None:
    """Configure structlog with shared processors.

    Parameters
    ----------
    level:
        Log level string (``"DEBUG"``, ``"INFO"``, ``"WARNING"``, ``"ERROR"``).
        Falls back to ``LOG_LEVEL`` env var, then ``"INFO"``.
    fmt:
        Renderer format — ``"json"`` or ``"console"``.
        Falls back to ``LOG_FORMAT`` env var, then infers from ``APP_ENV``:
        ``"json"`` when ``APP_ENV=production``, ``"console"`` otherwise.
    """
    resolved_level: str = (level or os.getenv("LOG_LEVEL") or "INFO").upper()
    int_level: int = getattr(logging, resolved_level, logging.INFO)

    # Determine renderer: explicit arg → env var → APP_ENV heuristic
    resolved_fmt: str = (
        fmt
        or os.getenv("LOG_FORMAT", "").lower()
        or ("json" if os.getenv("APP_ENV", "development").lower() == "production" else "console")
    )
    use_json: bool = resolved_fmt == "json"

    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True, key="ts"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.ExceptionRenderer(),
    ]

    if use_json:
        final_renderer: structlog.types.Processor = structlog.processors.JSONRenderer()
    else:
        final_renderer = structlog.dev.ConsoleRenderer(colors=True)

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        processor=final_renderer,
        foreign_pre_chain=shared_processors,
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(int_level)

    # Wrap stdlib logging so uvicorn/httpx/etc. share the same format
    for stdlib_name in (
        "uvicorn",
        "uvicorn.error",
        "uvicorn.access",
        "httpx",
        "httpcore",
        "multipart",
    ):
        lib_logger = logging.getLogger(stdlib_name)
        lib_logger.handlers.clear()
        lib_logger.propagate = True  # flow through root → shared formatter

    # Silence noisy third-party loggers in production
    if use_json:
        for noisy in ("uvicorn.access", "multipart", "httpx"):
            logging.getLogger(noisy).setLevel(logging.WARNING)
