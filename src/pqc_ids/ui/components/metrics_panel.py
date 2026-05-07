"""Metrics panel: confusion matrix and ROC curve."""

from __future__ import annotations

import json

import httpx
import streamlit as st

from pqc_ids.config import REPORT_PATH


def render_metrics_panel(*, api_url: str) -> None:
    """Display model evaluation metrics from the latest report."""
    st.subheader("Model Metrics")

    # Try loading from the local report first (avoid API round-trip)
    if REPORT_PATH.exists():
        metrics = json.loads(REPORT_PATH.read_text())
        cols = st.columns(2)
        for i, (name, val) in enumerate(metrics.items()):
            cols[i % 2].metric(label=name.replace("_", " ").title(), value=f"{val:.4f}")
    else:
        st.info("No metrics report found. Run `make evaluate` first.")

    # Health indicator from live API
    try:
        resp = httpx.get(f"{api_url}/health", timeout=2.0)
        if resp.status_code == 200:
            st.success("API online")
        else:
            st.warning(f"API returned {resp.status_code}")
    except httpx.ConnectError:
        st.error("API unreachable")
