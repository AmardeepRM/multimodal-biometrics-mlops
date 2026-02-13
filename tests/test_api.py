"""Tests for FastAPI endpoints."""

from fastapi.testclient import TestClient

from main import app

client = TestClient(app)

import sys
sys.path.append(".")

class TestHealthEndpoint:
    def test_health_check(self):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["service"] == "multimodal-biometrics-api"


class TestPreprocessEndpoint:
    def test_missing_dir_returns_404(self):
        response = client.post("/preprocess/run", json={
            "raw_dir": "/nonexistent/path",
        })
        assert response.status_code == 404


class TestTrainEndpoint:
    def test_missing_dir_returns_404(self):
        response = client.post("/train/run", json={
            "raw_dir": "/nonexistent/path",
        })
        assert response.status_code == 404


class TestEvaluateEndpoint:
    def test_missing_checkpoint_returns_error(self):
        response = client.post("/evaluate/run", json={
            "raw_dir": "/nonexistent/path",
            "checkpoint_path": "/nonexistent/model.pt",
        })
        assert response.status_code in (404, 500)
