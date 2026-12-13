from fastapi.testclient import TestClient

from src.domain import load_data, train_model
from src.serving.main import create_app


def client():
    X_train, _, y_train, _ = load_data()
    return TestClient(create_app(model=train_model(X_train, y_train)))


def test_health_and_predict():
    c = client()
    assert c.get("/health").json()["model_loaded"] is True
    response = c.post("/predict", json={"rows": [[5.1, 3.5, 1.4, 0.2],
                                                  [6.3, 3.3, 6.0, 2.5]]})
    assert response.status_code == 200
    labels = [p["label"] for p in response.json()["predictions"]]
    assert labels == ["setosa", "virginica"]
    assert response.headers["X-Request-ID"]


def test_bad_row_width_422():
    assert client().post("/predict", json={"rows": [[1.0, 2.0]]}).status_code == 422


def test_no_model_503():
    c = TestClient(create_app(model=None))
    # create_app(model=None) loads from registry; force empty state.
    c.app.state.model = None
    assert c.post("/predict", json={"rows": [[5.1, 3.5, 1.4, 0.2]]}).status_code == 503


def test_auth_and_rate_limit(monkeypatch):
    monkeypatch.setenv("API_KEYS", "secret-key")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "1")
    X_train, _, y_train, _ = load_data()
    c = TestClient(create_app(model=train_model(X_train, y_train)))
    body = {"rows": [[5.1, 3.5, 1.4, 0.2]]}
    assert c.get("/health").status_code == 200
    assert c.post("/predict", json=body).status_code == 401
    headers = {"X-API-Key": "secret-key"}
    assert c.post("/predict", json=body, headers=headers).status_code == 200
    assert c.post("/predict", json=body, headers=headers).status_code == 429


def test_metrics_exposed():
    c = client()
    c.post("/predict", json={"rows": [[5.1, 3.5, 1.4, 0.2]]})
    text = c.get("/metrics").text
    assert "ml_requests_total" in text
    assert "ml_predictions_total" in text
