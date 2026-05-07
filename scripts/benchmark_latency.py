"""Latency benchmark for PQC-IDS /predict endpoint.

Loads 1 000 random raw payloads from data/raw, fires sequential and concurrent
requests against a running API, computes percentile stats, and saves results
to artifacts/reports/latency_bench.json.

Exit code 1 if p99 > 50 ms (CI gate).

Usage::

    # start the API first
    uvicorn pqc_ids.serving.api:app --port 8000 &

    python scripts/benchmark_latency.py
    python scripts/benchmark_latency.py --url http://api:8000 --profile
"""
from __future__ import annotations

import argparse
import asyncio
import cProfile
import json
import math
import pstats
import sys
import time
from io import StringIO
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

# ── Config ────────────────────────────────────────────────────────────────

_N_SEQUENTIAL = 1_000
_N_CONCURRENT = 100
_CONCURRENT_SEMAPHORE = 20
_P99_THRESHOLD_MS = 50.0

_RAW_CSV = Path(__file__).resolve().parent.parent / "data" / "raw" / "ml_features_and_labels.csv"
_REPORT_DIR = Path(__file__).resolve().parent.parent / "artifacts" / "reports"

# Columns the /predict endpoint expects (raw schema, no meta columns)
_FEATURE_COLS = [
    "e2c_total_bytes", "e4_entropy_h", "e5_entropy_c", "e6_time_char",
    "e6b_flow_duration_ms", "e2_client_size", "e2_client_record_len",
    "e2_server_record_len", "e3_cert_parsed",
    "e1_alg_suite_Unknown(0x11eb)", "e1_alg_suite_Unknown(0x11ec)",
    "e1_alg_suite_mlkem1024", "e1_alg_suite_mlkem768",
    "e1_alg_suite_x25519", "e1_alg_suite_nan",
    "e8_proto_context_TLSv1.2_or_older", "e8_proto_context_TLSv1.3",
    "e9_conn_outcome_Failure", "e9_conn_outcome_Incomplete",
    "e9_conn_outcome_Success",
    "e3_sig_alg_Unknown(0x0028)", "e3_sig_alg_nan",
    "e1b_tls_version_SSL3.0", "e1b_tls_version_TLS1.0",
    "e1b_ciphersuite_2", "e1b_ciphersuite_54", "e1b_ciphersuite_60",
    "e2b_tls_version_SSL3.0", "e2b_tls_version_TLS1.0",
    "e2b_ciphersuite_2", "e2b_ciphersuite_54", "e2b_ciphersuite_60",
]


# ── Helpers ───────────────────────────────────────────────────────────────

def _load_payloads(n: int = _N_SEQUENTIAL) -> list[dict]:
    """Sample *n* random rows from raw CSV, serialise as API payloads."""
    df = pd.read_csv(_RAW_CSV)
    df = df[_FEATURE_COLS].sample(n=min(n, len(df)), random_state=42).reset_index(drop=True)

    # Convert NaN → None (JSON null) for the nullable columns
    payloads: list[dict] = []
    for _, row in df.iterrows():
        d = {}
        for col in _FEATURE_COLS:
            val = row[col]
            if isinstance(val, (bool, np.bool_)):
                d[col] = bool(val)
            elif isinstance(val, float) and math.isnan(val):
                d[col] = None
            else:
                d[col] = float(val) if isinstance(val, (int, float, np.integer, np.floating)) else val
        payloads.append(d)
    return payloads


def _percentiles(latencies: list[float]) -> dict[str, float]:
    arr = np.array(latencies)
    return {
        "mean_ms": round(float(arr.mean()), 2),
        "p50_ms":  round(float(np.percentile(arr, 50)), 2),
        "p95_ms":  round(float(np.percentile(arr, 95)), 2),
        "p99_ms":  round(float(np.percentile(arr, 99)), 2),
        "max_ms":  round(float(arr.max()), 2),
        "count":   len(latencies),
    }


def _print_table(title: str, stats: dict[str, float]) -> None:
    print(f"\n{'=' * 50}")
    print(f"  {title}")
    print(f"{'=' * 50}")
    for k, v in stats.items():
        print(f"  {k:>12s} : {v}")
    print(f"{'=' * 50}")


# ── Sequential benchmark ─────────────────────────────────────────────────

def run_sequential(base_url: str, payloads: list[dict]) -> list[float]:
    latencies: list[float] = []
    url = f"{base_url}/predict"
    with httpx.Client(timeout=30.0) as client:
        # Warmup: 5 requests (discard)
        for p in payloads[:5]:
            client.post(url, json=p)

        for p in payloads:
            t0 = time.perf_counter()
            resp = client.post(url, json=p)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            if resp.status_code != 200:
                print(f"  [WARN] status={resp.status_code}", file=sys.stderr)
                continue
            latencies.append(elapsed_ms)

    return latencies


# ── Concurrent benchmark ─────────────────────────────────────────────────

async def run_concurrent(
    base_url: str,
    payloads: list[dict],
    semaphore: int = _CONCURRENT_SEMAPHORE,
) -> list[float]:
    url = f"{base_url}/predict"
    sem = asyncio.Semaphore(semaphore)
    latencies: list[float] = []

    async def _req(client: httpx.AsyncClient, payload: dict) -> float:
        async with sem:
            t0 = time.perf_counter()
            resp = await client.post(url, json=payload)
            elapsed = (time.perf_counter() - t0) * 1000
            if resp.status_code != 200:
                print(f"  [WARN] status={resp.status_code}", file=sys.stderr)
            return elapsed

    async with httpx.AsyncClient(timeout=30.0) as client:
        results = await asyncio.gather(*[_req(client, p) for p in payloads])
        latencies.extend(results)

    return latencies


# ── Main ──────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="PQC-IDS latency benchmark")
    parser.add_argument("--url", default="http://localhost:8000", help="API base URL")
    parser.add_argument("--profile", action="store_true", help="Enable cProfile on sequential run")
    args = parser.parse_args()

    base_url = args.url.rstrip("/")
    print(f"Benchmarking against {base_url}")

    # Health-check
    try:
        health = httpx.get(f"{base_url}/health", timeout=5).json()
        print(f"API healthy: {health}")
    except Exception as e:
        print(f"ERROR: API unreachable at {base_url} — {e}", file=sys.stderr)
        sys.exit(2)

    payloads = _load_payloads(_N_SEQUENTIAL)
    print(f"Loaded {len(payloads)} payloads from {_RAW_CSV.name}")

    # ── Sequential ─────────────────────────────────────────────────────
    if args.profile:
        profiler = cProfile.Profile()
        profiler.enable()

    seq_latencies = run_sequential(base_url, payloads)
    seq_stats = _percentiles(seq_latencies)
    _print_table(f"Sequential ({len(seq_latencies)} requests)", seq_stats)

    if args.profile:
        profiler.disable()
        sio = StringIO()
        ps = pstats.Stats(profiler, stream=sio).sort_stats("cumulative")
        ps.print_stats(30)
        print("\n── cProfile top-30 (sequential run) ──")
        print(sio.getvalue())

    # ── Concurrent ─────────────────────────────────────────────────────
    concurrent_payloads = payloads[:_N_CONCURRENT]
    con_latencies = asyncio.run(
        run_concurrent(base_url, concurrent_payloads, _CONCURRENT_SEMAPHORE)
    )
    con_stats = _percentiles(con_latencies)
    _print_table(f"Concurrent ({_N_CONCURRENT} reqs, sem={_CONCURRENT_SEMAPHORE})", con_stats)

    # ── Save report ────────────────────────────────────────────────────
    report = {
        "sequential": seq_stats,
        "concurrent": con_stats,
        "config": {
            "n_sequential": _N_SEQUENTIAL,
            "n_concurrent": _N_CONCURRENT,
            "semaphore": _CONCURRENT_SEMAPHORE,
            "api_url": base_url,
        },
    }
    _REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = _REPORT_DIR / "latency_bench.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nReport saved to {out_path}")

    # ── CI gate ────────────────────────────────────────────────────────
    p99 = seq_stats["p99_ms"]
    if p99 > _P99_THRESHOLD_MS:
        print(f"\nFAIL: p99 = {p99:.2f} ms > {_P99_THRESHOLD_MS} ms threshold", file=sys.stderr)
        sys.exit(1)
    else:
        print(f"\nPASS: p99 = {p99:.2f} ms <= {_P99_THRESHOLD_MS} ms threshold")


if __name__ == "__main__":
    main()
