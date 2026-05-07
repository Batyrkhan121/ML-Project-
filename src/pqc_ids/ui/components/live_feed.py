"""Live prediction feed — submit TLS handshake flows and display results."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st

from pqc_ids.config import PROJECT_ROOT

_PAYLOADS_DIR = PROJECT_ROOT / "data" / "test_payloads"

_PRESETS: dict[str, Path] = {
    "Normal handshake": _PAYLOADS_DIR / "normal.json",
    "Anomaly — failed handshake": _PAYLOADS_DIR / "anomaly_failed_handshake.json",
    "Anomaly — unknown PQC algorithm": _PAYLOADS_DIR / "anomaly_unknown_alg.json",
}

_CONN_OUTCOMES = ["Success", "Failure", "Incomplete"]
_ALG_SUITES = ["x25519", "mlkem768", "mlkem1024", "Unknown(0x11eb)", "Unknown(0x11ec)", "nan"]
_PROTO_VERSIONS = ["TLSv1.3", "TLSv1.2_or_older"]


def _build_payload(
    e2c_total_bytes: float,
    e4_entropy_h: float,
    e5_entropy_c: float | None,
    e6_time_char: float | None,
    e6b_flow_duration_ms: float,
    e2_client_size: float | None,
    e2_client_record_len: float,
    e2_server_record_len: float | None,
    e3_cert_parsed: bool,
    conn_outcome: str,
    alg_suite: str,
    proto_version: str,
) -> dict:
    payload: dict = {
        "e2c_total_bytes": e2c_total_bytes,
        "e4_entropy_h": e4_entropy_h,
        "e5_entropy_c": e5_entropy_c,
        "e6_time_char": e6_time_char,
        "e6b_flow_duration_ms": e6b_flow_duration_ms,
        "e2_client_size": e2_client_size,
        "e2_client_record_len": e2_client_record_len,
        "e2_server_record_len": e2_server_record_len,
        "e3_cert_parsed": e3_cert_parsed,
        "e1_alg_suite_Unknown(0x11eb)": alg_suite == "Unknown(0x11eb)",
        "e1_alg_suite_Unknown(0x11ec)": alg_suite == "Unknown(0x11ec)",
        "e1_alg_suite_mlkem1024": alg_suite == "mlkem1024",
        "e1_alg_suite_mlkem768": alg_suite == "mlkem768",
        "e1_alg_suite_x25519": alg_suite == "x25519",
        "e1_alg_suite_nan": alg_suite == "nan",
        "e8_proto_context_TLSv1.2_or_older": proto_version == "TLSv1.2_or_older",
        "e8_proto_context_TLSv1.3": proto_version == "TLSv1.3",
        "e9_conn_outcome_Failure": conn_outcome == "Failure",
        "e9_conn_outcome_Incomplete": conn_outcome == "Incomplete",
        "e9_conn_outcome_Success": conn_outcome == "Success",
        "e3_sig_alg_Unknown(0x0028)": False,
        "e3_sig_alg_nan": True,
        "e1b_tls_version_SSL3.0": False,
        "e1b_tls_version_TLS1.0": proto_version == "TLSv1.2_or_older",
        "e1b_ciphersuite_2": False,
        "e1b_ciphersuite_54": False,
        "e1b_ciphersuite_60": proto_version == "TLSv1.3",
        "e2b_tls_version_SSL3.0": False,
        "e2b_tls_version_TLS1.0": proto_version == "TLSv1.2_or_older",
        "e2b_ciphersuite_2": False,
        "e2b_ciphersuite_54": False,
        "e2b_ciphersuite_60": proto_version == "TLSv1.3",
    }
    return payload


def render_live_feed(*, api_url: str, threshold: float) -> None:
    """Render an interactive prediction form with a results table."""
    st.subheader("Live Prediction Feed")

    tab_preset, tab_manual = st.tabs(["Preset Examples", "Manual Input"])

    # ── Preset tab ────────────────────────────────────────────────────────
    with tab_preset:
        preset_name = st.selectbox("Select a sample payload", list(_PRESETS.keys()))
        preset_path = _PRESETS[preset_name]

        if preset_path.exists():
            payload = json.loads(preset_path.read_text())
            with st.expander("Payload JSON"):
                st.json(payload)
        else:
            st.warning(f"Payload file not found: {preset_path}")
            payload = None

        if st.button("Run Prediction", key="preset_btn") and payload is not None:
            _call_and_show(api_url, payload, threshold)

    # ── Manual tab ────────────────────────────────────────────────────────
    with tab_manual:
        with st.form("manual_form"):
            st.markdown("**Continuous features**")
            c1, c2, c3, c4 = st.columns(4)
            e2c_total_bytes = c1.number_input("Total bytes", min_value=0.0, value=7643.0)
            e4_entropy_h = c2.number_input("Entropy H", min_value=0.0, max_value=8.0, value=4.9)
            e6b_flow_duration_ms = c3.number_input("Duration (ms)", min_value=0.0, value=5.2)
            e2_client_record_len = c4.number_input("Client record len", min_value=0.0, value=285.0)

            c5, c6 = st.columns(2)
            e5_entropy_c_raw = c5.number_input("Entropy C (−1 = missing)", value=5.9, min_value=-1.0, max_value=8.0)
            e6_time_char_raw = c6.number_input("Time char (−1 = missing)", value=1.6, min_value=-1.0)

            st.markdown("**Categorical features**")
            c7, c8, c9, c10 = st.columns(4)
            conn_outcome = c7.selectbox("Connection outcome", _CONN_OUTCOMES)
            alg_suite = c8.selectbox("Algorithm suite", _ALG_SUITES)
            proto_version = c9.selectbox("Protocol version", _PROTO_VERSIONS)
            e3_cert_parsed = c10.checkbox("Cert parsed")

            submitted = st.form_submit_button("Predict")

        if submitted:
            manual_payload = _build_payload(
                e2c_total_bytes=e2c_total_bytes,
                e4_entropy_h=e4_entropy_h,
                e5_entropy_c=None if e5_entropy_c_raw < 0 else e5_entropy_c_raw,
                e6_time_char=None if e6_time_char_raw < 0 else e6_time_char_raw,
                e6b_flow_duration_ms=e6b_flow_duration_ms,
                e2_client_size=None,
                e2_client_record_len=e2_client_record_len,
                e2_server_record_len=None,
                e3_cert_parsed=e3_cert_parsed,
                conn_outcome=conn_outcome,
                alg_suite=alg_suite,
                proto_version=proto_version,
            )
            _call_and_show(api_url, manual_payload, threshold)


def _call_and_show(api_url: str, payload: dict, threshold: float) -> None:
    try:
        resp = httpx.post(f"{api_url}/predict", json=payload, timeout=10.0)
        resp.raise_for_status()
        result = resp.json()

        label = result["label"]
        prob = result["probability"]
        is_anomaly = label == "anomaly" or prob >= threshold

        if is_anomaly:
            st.error(f"INTRUSION DETECTED — confidence {prob:.1%}  |  latency {result['latency_ms']} ms")
        else:
            st.success(f"Normal traffic — confidence {1 - prob:.1%}  |  latency {result['latency_ms']} ms")

        top = result.get("top_features", [])
        if top:
            st.markdown("**Top SHAP features**")
            df = pd.DataFrame(top).rename(columns={"name": "Feature", "value": "Value", "shap": "SHAP"})
            df["SHAP"] = df["SHAP"].map("{:+.4f}".format)
            st.dataframe(df, use_container_width=True, hide_index=True)

    except httpx.HTTPStatusError as exc:
        st.error(f"API error {exc.response.status_code}: {exc.response.text}")
    except httpx.ConnectError:
        st.error("Cannot reach API. Is `make serve` running?")
