import os
import pytest

# Enable deterministic test mode so tests don't try to download models
os.environ["FASTAPI_TEST_MODE"] = "1"

# Skip the test module entirely if FastAPI, its testclient, or httpx isn't installed
pytest.importorskip("fastapi")
pytest.importorskip("pydantic")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient
from main import app


client = TestClient(app)


def test_analyze_happy_path():
    resp = client.post("/analyze", json={"text": "You are an idiot and you must do it now."})
    assert resp.status_code == 200
    data = resp.json()
    assert "results" in data
    tox = data["results"]["toxicity"]
    assert "label" in tox and "score" in tox


def test_analyze_empty_text():
    resp = client.post("/analyze", json={"text": ""})
    assert resp.status_code == 400
