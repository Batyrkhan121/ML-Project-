"""Integration tests for the FastAPI serving application."""

from __future__ import annotations

import pytest


@pytest.mark.asyncio
async def test_health_returns_200(api_client) -> None:
    resp = await api_client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["artifacts_loaded"] is True


@pytest.mark.asyncio
async def test_predict_normal_returns_200(api_client, normal_payload) -> None:
    resp = await api_client.post("/predict", json=normal_payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "label" in data
    assert "probability" in data
    assert "top_features" in data
    assert data["label"] in ("normal", "anomaly")
    assert 0.0 <= data["probability"] <= 1.0


@pytest.mark.asyncio
async def test_predict_missing_field_returns_422(api_client, normal_payload) -> None:
    payload = dict(normal_payload)
    del payload["e2c_total_bytes"]
    resp = await api_client.post("/predict", json=payload)
    assert resp.status_code == 422
