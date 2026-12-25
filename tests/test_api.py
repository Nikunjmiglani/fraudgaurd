import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api import main


class FakePreprocessor:
    def transform(self, features):
        return features.to_numpy()


class FakeModel:
    def predict_proba(self, features):
        return np.array([[0.25, 0.75]])


@pytest.fixture
def client(monkeypatch):
    # Replace artifact loading with deterministic test objects.
    monkeypatch.setattr(main, "load_artifacts", lambda: None)
    monkeypatch.setattr(main, "model", FakeModel())
    monkeypatch.setattr(main, "preprocessor", FakePreprocessor())
    monkeypatch.setattr(main, "threshold", 0.868451625954715)

    with TestClient(main.app) as test_client:
        yield test_client


@pytest.fixture
def sample_features():
    return {
        name: 0.0
        for name in main.RAW_FEATURES
    } | {"Amount": 100.0}


def test_root_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["project"] == "FraudGuard MLOps"


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True
    assert response.json()["preprocessor_loaded"] is True


def test_model_info(client):
    response = client.get("/model-info")

    assert response.status_code == 200

    result = response.json()

    assert result["model_name"] == "FraudGuard_LogisticRegression"
    assert result["model_version"] == "1"
    assert result["feature_count"] == 30


def test_valid_prediction(client, sample_features):
    response = client.post(
        "/predict",
        json={"features": sample_features},
    )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] in [0, 1]
    assert result["label"] in ["LEGITIMATE", "FRAUD"]
    assert 0 <= result["fraud_probability"] <= 1
    assert result["fraud_probability"] == pytest.approx(0.75)


def test_prediction_consistency(client, sample_features):
    response = client.post(
        "/predict",
        json={"features": sample_features},
    )

    result = response.json()

    expected_prediction = int(
        result["fraud_probability"]
        >= result["operating_threshold"]
    )

    assert result["prediction"] == expected_prediction


def test_missing_feature(client, sample_features):
    features = sample_features.copy()
    features.pop("V1")

    response = client.post(
        "/predict",
        json={"features": features},
    )

    assert response.status_code == 422


def test_extra_feature(client, sample_features):
    features = sample_features.copy()
    features["unexpected"] = 10

    response = client.post(
        "/predict",
        json={"features": features},
    )

    assert response.status_code == 422


def test_negative_amount(client, sample_features):
    features = sample_features.copy()
    features["Amount"] = -10

    response = client.post(
        "/predict",
        json={"features": features},
    )

    assert response.status_code == 422


def test_non_numeric_feature(client, sample_features):
    features = sample_features.copy()
    features["V1"] = "invalid"

    response = client.post(
        "/predict",
        json={"features": features},
    )

    assert response.status_code == 422


def test_infinite_feature(client, sample_features):
    features = sample_features.copy()
    features["V1"] = "inf"

    response = client.post(
        "/predict",
        json={"features": features},
    )

    assert response.status_code == 422