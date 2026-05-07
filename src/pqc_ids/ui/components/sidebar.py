"""Sidebar: model selector and prediction threshold slider."""

from __future__ import annotations

import streamlit as st


def render_sidebar(*, api_url: str) -> float:
    """Render sidebar controls. Returns the selected confidence threshold."""
    with st.sidebar:
        st.header("Controls")
        st.caption(f"API: `{api_url}`")
        threshold = st.slider(
            "Intrusion confidence threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.01,
            help="Predictions above this threshold are flagged as intrusions.",
        )
        st.divider()
        st.markdown("**Links**")
        st.markdown(f"- [Swagger UI]({api_url}/docs)")
        st.markdown(f"- [Redoc]({api_url}/redoc)")
    return float(threshold)
