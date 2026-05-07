# PQC-IDS API — multi-stage build
# Target image size: ≤ 250 MB (scikit-learn + lightgbm + shap, no streamlit/optuna/matplotlib)
#
# Build:   docker build -f docker/Dockerfile -t pqc-ids-api:latest .
# Run:     docker compose up api

# ── Stage 1: builder ──────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

# Inject uv binary from the official uv image (much faster than pip)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /build

ENV UV_NO_CACHE=1 \
    UV_LINK_MODE=copy \
    UV_SYSTEM_PYTHON=0

# Create isolated venv at a stable path
RUN uv venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# ── Dependency layer (cached until pyproject.toml changes) ────────────────
COPY pyproject.toml README.md ./
# Minimal stub so hatchling resolves package metadata without the full source tree
RUN mkdir -p src/pqc_ids \
 && printf '__version__ = "0.1.0"\n' > src/pqc_ids/__init__.py

# Install only core deps (no streamlit / optuna / matplotlib)
RUN uv pip install --no-cache .

# ── Slim the venv: drop test suites and Cython sources (~30–50 MB saved) ──
RUN find /opt/venv \( \
        -type d -name 'tests' \
        -o -type d -name 'test' \
        -o -type d -name '__pycache__' \
    \) -exec rm -rf {} + 2>/dev/null; \
    find /opt/venv -name '*.pyc' -delete 2>/dev/null; \
    find /opt/venv -name '*.pyx' -delete 2>/dev/null; \
    true


# ── Stage 2: runtime ──────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

# curl for HEALTHCHECK (3 MB; cheaper than a Python subprocess per check)
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl \
 && rm -rf /var/lib/apt/lists/*

ENV APP_ENV=production \
    LOG_LEVEL=INFO \
    PYTHONPATH=/app/src \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# Non-root user
RUN groupadd -r appgroup \
 && useradd -r -g appgroup -d /app -s /sbin/nologin appuser

# Copy only the venv (not the build workspace)
COPY --from=builder /opt/venv /opt/venv

# Application source and config
COPY src/ ./src/
COPY configs/ ./configs/

# Runtime directories (model artifact is mounted via volume, not baked in)
RUN mkdir -p artifacts/models artifacts/reports artifacts/figures \
             data/raw data/processed data/external \
 && chown -R appuser:appgroup /app

USER appuser

EXPOSE 8000

# start_period gives the model + SHAP explainer time to load across 2 workers
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "pqc_ids.serving.api:app", \
     "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
