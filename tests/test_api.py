"""API: nominal case, missing modality, invalid input, journal and metrics."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.serving.api import create_app
from src.serving.predictor import Predictor
from tests.serving_fixtures import make_bundle

CV = "chef with 10 years experience skills menu food kitchen"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    folder = tmp_path_factory.mktemp("api")
    predictor = Predictor(make_bundle(folder / "bundle"))
    info = {"name": "cv-fusion", "version": 3, "tags": {"git_commit": "abc", "data_hash": "def"}}
    app = create_app(predictor=predictor, info=info, database=folder / "requests.db")
    with TestClient(app) as test_client:
        yield test_client


def test_predict_returns_the_expected_fields(client):
    body = client.post("/predict", json={"resume_text": CV}).json()
    assert body["model_version"] == "cv-fusion:3"
    assert body["modalities_used"] == ["text", "tabular"] and body["missing_modalities"] == []
    assert 0 < body["confidence"] <= 1 and body["latency_ms"] > 0 and body["request_id"]
    assert not any(key.startswith("_") for key in body)


def test_predict_with_a_missing_modality(client):
    body = client.post("/predict", json={"resume_text": CV, "derive_structured": False}).json()
    assert body["modalities_used"] == ["text"] and body["missing_modalities"] == ["tabular"]


@pytest.mark.parametrize("payload, message", [
    ({}, "at least one modality"),
    ({"resume_text": "x" * 50001}, "at most 50000"),
    ({"resume_text": 12}, "valid string"),
    ({"resume_text": CV, "name": "Jane"}, "Extra inputs"),
    ({"structured_features": {"age": 30}}, "Unknown structured features"),
    ({"structured_features": {"n_words": "many"}}, "valid number"),
])
def test_invalid_input_is_rejected_with_an_explicit_message(client, payload, message):
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert message in response.text
    assert "x" * 100 not in response.text  # the submitted text is not echoed back


def test_health_model_info_and_explain(client):
    assert client.get("/health").json() == {"status": "ok", "model": "cv-fusion:3"}
    info = client.get("/model-info").json()
    assert info["version"] == 3 and info["git_commit"] == "abc" and info["model_card"].startswith("http")
    explanation = client.post("/explain", json={"resume_text": CV}).json()
    assert set(explanation["modality_contributions"]) == {"text", "tabular"}


def test_feedback_and_prometheus_metrics(client):
    request_id = client.post("/predict", json={"resume_text": CV}).json()["request_id"]
    assert client.post("/feedback", json={"request_id": request_id, "label": "CHEF"}).status_code == 200
    assert client.post("/feedback", json={"request_id": "nope", "label": "CHEF"}).status_code == 404
    assert client.post("/feedback", json={"request_id": request_id, "label": "PILOT"}).status_code == 422
    text = client.get("/metrics").text
    for name in ("cv_requests_total", "cv_request_latency_seconds_bucket", "cv_predictions_total",
                 "cv_missing_modality_total", "cv_model_info"):
        assert name in text
