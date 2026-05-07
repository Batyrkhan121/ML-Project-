"""Streamlit monitoring dashboard entrypoint.

Run via::

    streamlit run src/pqc_ids/ui/app.py --server.port 8501

or::

    make ui
"""

from __future__ import annotations

import os

import streamlit as st

from pqc_ids.logging_setup import configure_logging
from pqc_ids.ui.components.live_feed import render_live_feed
from pqc_ids.ui.components.metrics_panel import render_metrics_panel
from pqc_ids.ui.components.sidebar import render_sidebar

configure_logging()

st.set_page_config(
    page_title="PQC-IDS Dashboard",
    page_icon="🔐",
    layout="wide",
)

API_URL: str = os.getenv("API_URL", "http://localhost:8000")

st.title("PQC-IDS — Post-Quantum Intrusion Detection")
st.caption(f"API: `{API_URL}`")

threshold = render_sidebar(api_url=API_URL)

col_left, col_right = st.columns([2, 1])
with col_left:
    render_live_feed(api_url=API_URL, threshold=threshold)
with col_right:
    render_metrics_panel(api_url=API_URL)


def main() -> None:
    import subprocess
    import sys

    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", __file__, "--server.port", "8501"],
        check=True,
    )
