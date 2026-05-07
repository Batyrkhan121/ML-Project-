#!/usr/bin/env bash
# PQC-IDS end-to-end smoke test.
#
# Usage (from project root, requires docker + docker compose + curl + jq):
#   bash scripts/smoke_test.sh
#
# Exit codes: 0 = all checks passed, 1 = one or more checks failed.

set -euo pipefail

API_URL="http://localhost:8000"
PAYLOAD_DIR="data/test_payloads"
MAX_WAIT=30   # seconds to wait for API health-check

PASS=0
FAIL=0

# ── Colour helpers ────────────────────────────────────────────────────────────
green() { printf '\033[32m%s\033[0m\n' "$*"; }
red()   { printf '\033[31m%s\033[0m\n' "$*"; }
bold()  { printf '\033[1m%s\033[0m\n'  "$*"; }

check() {
    local label="$1" val="$2" want="$3"
    if [[ "$val" == "$want" ]]; then
        PASS=$((PASS+1)); green "  ✓ ${label}: ${val}"
    else
        FAIL=$((FAIL+1)); red   "  ✗ ${label}: got '${val}', expected '${want}'"
    fi
}

check_gt() {
    # check_gt LABEL VALUE MIN  — passes if VALUE > MIN (floats via awk)
    local label="$1" val="$2" min="$3"
    if awk "BEGIN {exit !($val > $min)}"; then
        PASS=$((PASS+1)); green "  ✓ ${label}: ${val} > ${min}"
    else
        FAIL=$((FAIL+1)); red   "  ✗ ${label}: ${val} not > ${min}"
    fi
}

# ── Cleanup on exit ───────────────────────────────────────────────────────────
cleanup() {
    bold "── docker compose down ──────────────────────────────────────────────"
    docker compose down --remove-orphans 2>/dev/null || true
}
trap cleanup EXIT

# ── 1. Start services ─────────────────────────────────────────────────────────
bold "── [1/7] Starting services ──────────────────────────────────────────────"
docker compose up -d
green "  docker compose up -d: OK"

# ── 2. Wait for health ────────────────────────────────────────────────────────
bold "── [2/7] Waiting for API health (max ${MAX_WAIT}s) ─────────────────────"
elapsed=0
until curl -sf "${API_URL}/health" > /dev/null 2>&1; do
    if (( elapsed >= MAX_WAIT )); then
        red "ERROR: API not healthy after ${MAX_WAIT}s"
        docker compose logs api | tail -40
        exit 1
    fi
    printf "."
    sleep 2
    elapsed=$((elapsed+2))
done
green " ready after ${elapsed}s"

# ── 3. GET /health ────────────────────────────────────────────────────────────
bold "── [3/7] GET /health ────────────────────────────────────────────────────"
H=$(curl -sf "${API_URL}/health")
check "status"           "$(echo "$H" | jq -r '.status')"           "ok"
check "artifacts_loaded" "$(echo "$H" | jq -r '.artifacts_loaded')" "true"
MODEL_VER="$(echo "$H" | jq -r '.model_version')"
green "  model_version=${MODEL_VER}"

# ── 4a. POST /predict — normal ────────────────────────────────────────────────
bold "── [4/7] POST /predict — normal ─────────────────────────────────────────"
R=$(curl -sf -X POST "${API_URL}/predict" \
    -H "Content-Type: application/json" \
    -d @"${PAYLOAD_DIR}/normal.json")
check "normal.label"            "$(echo "$R" | jq -r '.label')"                    "normal"
check "normal.has_top_features" "$(echo "$R" | jq 'has("top_features")')"          "true"
check "normal.has_model_ver"    "$(echo "$R" | jq 'has("model_version")')"         "true"
PROB=$(echo "$R" | jq -r '.probability')
LAT=$(echo  "$R" | jq -r '.latency_ms')
green "  probability=${PROB}  latency_ms=${LAT}"

# ── 4b. POST /predict — anomaly_failed_handshake ──────────────────────────────
bold "── [5/7] POST /predict — anomaly_failed_handshake ──────────────────────"
R=$(curl -sf -X POST "${API_URL}/predict" \
    -H "Content-Type: application/json" \
    -d @"${PAYLOAD_DIR}/anomaly_failed_handshake.json")
check "failed_hs.label" "$(echo "$R" | jq -r '.label')" "anomaly"
PROB=$(echo "$R" | jq -r '.probability')
check_gt "failed_hs.probability > 0.5" "$PROB" "0.5"
green "  probability=${PROB}  latency_ms=$(echo "$R" | jq -r '.latency_ms')"

# ── 4c. POST /predict — anomaly_unknown_alg ───────────────────────────────────
bold "── [5/7] POST /predict — anomaly_unknown_alg ───────────────────────────"
R=$(curl -sf -X POST "${API_URL}/predict" \
    -H "Content-Type: application/json" \
    -d @"${PAYLOAD_DIR}/anomaly_unknown_alg.json")
check "unknown_alg.label" "$(echo "$R" | jq -r '.label')" "anomaly"
PROB=$(echo "$R" | jq -r '.probability')
check_gt "unknown_alg.probability > 0.5" "$PROB" "0.5"
green "  probability=${PROB}  latency_ms=$(echo "$R" | jq -r '.latency_ms')"

# ── 5. POST /predict/batch — 3 mixed payloads ────────────────────────────────
bold "── [6/7] POST /predict/batch (3 mixed payloads) ────────────────────────"
BATCH=$(jq -n \
    --slurpfile n  "${PAYLOAD_DIR}/normal.json" \
    --slurpfile a1 "${PAYLOAD_DIR}/anomaly_failed_handshake.json" \
    --slurpfile a2 "${PAYLOAD_DIR}/anomaly_unknown_alg.json" \
    '[$n[0], $a1[0], $a2[0]]')
R=$(curl -sf -X POST "${API_URL}/predict/batch" \
    -H "Content-Type: application/json" \
    -d "$BATCH")
check "batch.count"      "$(echo "$R" | jq -r '.count')"                       "3"
check "batch[0].label"   "$(echo "$R" | jq -r '.predictions[0].label')"       "normal"
check "batch[1].label"   "$(echo "$R" | jq -r '.predictions[1].label')"       "anomaly"
check "batch[2].label"   "$(echo "$R" | jq -r '.predictions[2].label')"       "anomaly"
B1_PROB=$(echo "$R" | jq -r '.predictions[1].probability')
check_gt "batch[1].probability > 0.5" "$B1_PROB" "0.5"
B2_PROB=$(echo "$R" | jq -r '.predictions[2].probability')
check_gt "batch[2].probability > 0.5" "$B2_PROB" "0.5"
green "  total_latency_ms=$(echo "$R" | jq -r '.total_latency_ms')"

# ── 6. Error path — empty batch → 422 ────────────────────────────────────────
bold "── [6/7] POST /predict/batch (empty → 422) ─────────────────────────────"
STATUS=$(curl -s -o /dev/null -w "%{http_code}" \
    -X POST "${API_URL}/predict/batch" \
    -H "Content-Type: application/json" \
    -d "[]")
check "empty_batch_status" "$STATUS" "422"

# ── 7. X-Request-ID round-trip ───────────────────────────────────────────────
bold "── [7/7] X-Request-ID round-trip ───────────────────────────────────────"
SENT_ID="smoke-$(date +%s)"
RECV_ID=$(curl -sf -D - "${API_URL}/health" \
    -H "X-Request-ID: ${SENT_ID}" 2>&1 \
    | grep -i "x-request-id" | tr -d '\r' | awk '{print $2}')
check "request_id_echo" "$RECV_ID" "$SENT_ID"

# ── Summary ───────────────────────────────────────────────────────────────────
echo ""
bold "═══════════════════════════════════════════════════════"
if (( FAIL == 0 )); then
    green "  ALL ${PASS} CHECKS PASSED ✓"
    bold "═══════════════════════════════════════════════════════"
    exit 0
else
    red   "  ${PASS} passed / ${FAIL} FAILED ✗"
    bold "═══════════════════════════════════════════════════════"
    exit 1
fi
