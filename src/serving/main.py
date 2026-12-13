"""Model-serving API.

Loads the registered model from MLflow (``MODEL_URI``, default
``models:/iris-random-forest/latest``) and serves predictions with
the same production surface as the other flagship services:
API-key auth, per-client rate limiting, structured logging with
request IDs, Prometheus metrics, optional OpenTelemetry tracing.

Run: uvicorn src.serving.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import os
import time
import uuid

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from src.core.logging import configure_logging, get_logger
from src.core.security import install_security
from src.core.tracing import install_tracing
from src.domain.evaluation import CLASS_NAMES

logger = get_logger(__name__)

FEATURES = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]

REQUESTS = Counter(
    "ml_requests_total", "Prediction requests", ["status"]
)
LATENCY = Histogram(
    "ml_prediction_latency_seconds", "Prediction latency"
)
PREDICTIONS = Counter(
    "ml_predictions_total", "Predictions by class", ["label"]
)


class PredictRequest(BaseModel):
    rows: list[list[float]] = Field(
        ..., min_length=1, max_length=1000,
        examples=[[[5.1, 3.5, 1.4, 0.2]]],
    )


def load_model():
    """Load the registered model; None when the registry is empty."""
    import mlflow.sklearn

    uri = os.environ.get("MODEL_URI", "models:/iris-random-forest/latest")
    try:
        model = mlflow.sklearn.load_model(uri)
        logger.info("model loaded uri=%s", uri)
        return model
    except Exception:  # noqa: BLE001 - registry errors vary by backend
        logger.warning("model not loaded uri=%s (train first: make train)", uri)
        return None


def create_app(model=None) -> FastAPI:
    configure_logging(os.environ.get("LOG_LEVEL", "INFO"))
    app = FastAPI(title="MLOps Starter Kit — model serving")
    app.state.model = model if model is not None else load_model()

    install_security(app)
    install_tracing(app, "ml-service")

    @app.middleware("http")
    async def request_id(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        request.state.request_id = rid
        response = await call_next(request)
        response.headers["X-Request-ID"] = rid
        return response

    @app.get("/")
    def root():
        return {"service": "ml-service", "docs": "/docs"}

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "model_loaded": app.state.model is not None,
        }

    @app.get("/metrics")
    def metrics():
        return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/predict")
    def predict(payload: PredictRequest):
        if app.state.model is None:
            REQUESTS.labels(status="error").inc()
            return JSONResponse(
                status_code=503,
                content={"error": {"code": "model_not_loaded",
                                   "message": "No model in the registry yet"}},
            )
        bad = [r for r in payload.rows if len(r) != len(FEATURES)]
        if bad:
            REQUESTS.labels(status="error").inc()
            return JSONResponse(
                status_code=422,
                content={"error": {"code": "bad_features",
                                   "message": f"Each row needs {len(FEATURES)} features: {FEATURES}"}},
            )
        started = time.perf_counter()
        frame = pd.DataFrame(payload.rows, columns=FEATURES)
        classes = app.state.model.predict(frame)
        probabilities = None
        if hasattr(app.state.model, "predict_proba"):
            probabilities = app.state.model.predict_proba(frame).tolist()
        LATENCY.observe(time.perf_counter() - started)
        REQUESTS.labels(status="success").inc()
        results = []
        for i, cls in enumerate(classes):
            label = CLASS_NAMES[int(cls)]
            PREDICTIONS.labels(label=label).inc()
            results.append(
                {
                    "label": label,
                    "probabilities": (
                        dict(zip(CLASS_NAMES, probabilities[i]))
                        if probabilities else None
                    ),
                }
            )
        return {"predictions": results}

    return app


app = create_app()
