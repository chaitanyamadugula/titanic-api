from fastapi.testclient import TestClient
from app.main import app


def test_health_returns_200():
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}


def test_predict_returns_probability_in_unit_interval():
    payload = {"pclass": 1, "age": 29, "fare": 100.0, "sex": "female"}
    with TestClient(app) as client:
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert 0.0 <= body["probability"] <= 1.0
        assert body["survived"] in (0, 1)


def test_predict_rejects_negative_age_with_422():
    payload = {"pclass": 2, "age": -5, "fare": 15.0, "sex": "male"}
    with TestClient(app) as client:
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 422