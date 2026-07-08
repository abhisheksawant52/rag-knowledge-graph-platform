"""Tests for the health and readiness endpoints."""

from fastapi.testclient import TestClient

from graph_rag.main import app

client = TestClient(app)


def test_health_returns_ok() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ready_returns_200() -> None:
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json()["status"] in {"ready", "not-ready"}
