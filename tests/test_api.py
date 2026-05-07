import asyncio

import httpx
import pytest


@pytest.mark.asyncio
async def test_health_returns_ok(api_client: httpx.AsyncClient):
    response = await api_client.get("/health")
    assert response.status_code == 200
    assert response.json().get("status") == "ok"


@pytest.mark.asyncio
async def test_predict_valid(api_client: httpx.AsyncClient, normal_payload: dict):
    response = await api_client.post("/predict", json=normal_payload)
    assert response.status_code == 200
    data = response.json()
    assert "label" in data
    assert "probability" in data
    assert "top_features" in data


@pytest.mark.asyncio
async def test_predict_invalid_422(api_client: httpx.AsyncClient, normal_payload: dict):
    payload = normal_payload.copy()
    del payload["e2c_total_bytes"]
    response = await api_client.post("/predict", json=payload)
    assert response.status_code == 422
    assert "detail" in response.json()


@pytest.mark.asyncio
async def test_predict_out_of_range(api_client: httpx.AsyncClient, normal_payload: dict):
    payload = normal_payload.copy()
    payload["e4_entropy_h"] = 15.0
    response = await api_client.post("/predict", json=payload)
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_batch_predict(api_client: httpx.AsyncClient, normal_payload: dict):
    payload = [normal_payload] * 5
    response = await api_client.post("/predict/batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "predictions" in data
    assert "count" in data
    assert data["count"] == 5
    assert len(data["predictions"]) == 5
    for item in data["predictions"]:
        assert "label" in item
        assert "probability" in item


@pytest.mark.asyncio
async def test_concurrent_requests(api_client: httpx.AsyncClient, normal_payload: dict):
    async def make_req():
        return await api_client.post("/predict", json=normal_payload)

    responses = await asyncio.gather(*(make_req() for _ in range(50)))
    for r in responses:
        assert r.status_code == 200
        assert r.json()["latency_ms"] <= 2000
