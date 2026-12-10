"""HTTP tests use TestClient with a small trained model."""

import pytest
from fastapi.testclient import TestClient

from src import api


@pytest.fixture
def client(monkeypatch, params, model_bundle):
    monkeypatch.setattr(api, "load_params", lambda: params)
    monkeypatch.setattr(api, "get_model", lambda: model_bundle)
    with TestClient(api.app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "offline"}


def test_predict_returns_class_ids(client, raw_input):
    response = client.post("/predict", json={"records": raw_input.to_dict("records")})
    assert response.status_code == 200
    assert response.json() == {
        "predictions": [2, 2],
        "model_version": "models/model.joblib",
    }


def test_api_rejects_empty_batch(client):
    assert client.post("/predict", json={"records": []}).status_code == 422


def test_api_rejects_invalid_value_before_loading_model(client, monkeypatch, raw_input):
    def missing_model():
        raise AssertionError("Invalid input must be rejected before loading the model")

    monkeypatch.setattr(api, "get_model", missing_model)
    record = dict(raw_input.iloc[0], Aspect=400)
    assert client.post("/predict", json={"records": [record]}).status_code == 422


def test_api_rejects_the_target_column(client, raw_frame):
    payload = {"records": raw_frame.to_dict("records")}
    assert client.post("/predict", json=payload).status_code == 422


def test_api_returns_503_if_model_missing(client, monkeypatch, raw_input):
    def missing_model():
        raise FileNotFoundError

    monkeypatch.setattr(api, "get_model", missing_model)
    payload = {"records": raw_input.to_dict("records")}
    assert client.post("/predict", json=payload).status_code == 503
