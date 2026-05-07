# PQC-IDS Makefile
# NOTE: Targets marked (Unix) use bash/find and require Git Bash or WSL on Windows.
#
# Most-used targets first: install → data → train → serve/ui → test

PYTHON     := python
SRC_DIR    := src/pqc_ids
TEST_DIR   := tests

.PHONY: install data train evaluate serve ui \
        test coverage lint fmt \
        benchmark smoke \
        docker-build docker-run docker-stop \
        preprocess tune finalize clean

# ── 1. Setup ──────────────────────────────────────────────────────────────────
install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev,train,ui]"

# ── 2. Data ───────────────────────────────────────────────────────────────────
data:
	$(PYTHON) -m pqc_ids.data.preprocess_and_save

# ── 3. Training (full lifecycle) ──────────────────────────────────────────────
# Runs: baseline training → Optuna tune → finalize artifact → evaluate on test
train: preprocess tune finalize evaluate

preprocess:
	$(PYTHON) -m pqc_ids.data.preprocess_and_save

tune:
	$(PYTHON) -m pqc_ids.models.tune

finalize:
	$(PYTHON) -m pqc_ids.models.save_artifact

evaluate:
	$(PYTHON) -m pqc_ids.models.evaluate

# ── 4. Services ───────────────────────────────────────────────────────────────
serve:
	uvicorn pqc_ids.serving.api:app --host 0.0.0.0 --port 8000 --reload

ui:
	streamlit run src/pqc_ids/ui/app.py --server.port 8501

# ── 5. Quality gates ──────────────────────────────────────────────────────────
test:
	$(PYTHON) -m pytest $(TEST_DIR) -ra -q

coverage:
	$(PYTHON) -m pytest $(TEST_DIR) \
	    --cov=pqc_ids --cov-report=term-missing --cov-fail-under=70

lint:
	$(PYTHON) -m ruff check src/ tests/
	$(PYTHON) -m ruff format --check src/ tests/
	$(PYTHON) -m mypy $(SRC_DIR)

fmt:
	$(PYTHON) -m ruff format src/ tests/
	$(PYTHON) -m ruff check --fix src/ tests/

# ── 6. Benchmarks & smoke ────────────────────────────────────────────────────
benchmark:
	$(PYTHON) scripts/benchmark_latency.py

smoke:
	bash scripts/smoke_test.sh

# ── 7. Docker ─────────────────────────────────────────────────────────────────
docker-build:
	docker compose build
	@echo "" && docker images | grep pqc-ids

docker-run:
	docker compose up --build

docker-stop:
	docker compose down

# ── 8. Housekeeping (Unix/Git Bash) ───────────────────────────────────────────
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	rm -rf dist/ build/ htmlcov/ .coverage artifacts/models/ data/processed/
