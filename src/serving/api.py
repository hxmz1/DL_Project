"""REST API of the champion model.

Run with ``uvicorn src.serving.api:app``; the model comes from the MLflow registry
(``MLFLOW_TRACKING_URI``), never from a path given by hand.
"""

from __future__ import annotations

import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import mlflow
import torch
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    PlatformCollector,
    ProcessCollector,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, Field

from src.common.config import PROJECT_ROOT, load_config
from src.monitoring import drift
from src.monitoring.store import RequestStore

MODEL_CARD = "https://github.com/hxmz1/DL_Project/blob/main/reports/MODEL_CARD.md"
MAX_BODY_BYTES = 256_000


class Modalities(BaseModel):
    """Either modality may be absent, but not both."""

    model_config = ConfigDict(extra="forbid", strict=True)
    resume_text: str | None = Field(None, max_length=50_000, description="CV in English, plain text")
    structured_features: dict[str, float] | None = Field(None, max_length=64)
    derive_structured: bool = Field(True, description="Derive the structured features from the text if absent")


class Feedback(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(max_length=64)
    label: str = Field(max_length=64)


class Metrics:
    def __init__(self, info: dict):
        self.registry = CollectorRegistry()
        ProcessCollector(registry=self.registry)
        PlatformCollector(registry=self.registry)
        common = {"registry": self.registry}
        self.requests = Counter("cv_requests_total", "Requests", ["endpoint", "status"], **common)
        self.latency = Histogram("cv_request_latency_seconds", "Latency", ["endpoint"],
                                 buckets=(.025, .05, .1, .2, .3, .5, .75, 1, 2, 5), **common)
        self.predictions = Counter("cv_predictions_total", "Predicted classes", ["label"], **common)
        self.confidence = Histogram("cv_prediction_confidence", "Confidence of predictions",
                                    buckets=tuple(i / 10 for i in range(1, 11)), **common)
        self.missing = Counter("cv_missing_modality_total", "Absent modalities", ["modality"], **common)
        Gauge("cv_model_info", "Loaded model", ["name", "version", "git_commit"], **common).labels(
            info["name"], info["version"], info["tags"].get("git_commit", "unknown")).set(1)
        for name in ("text", "tabular"):
            self.missing.labels(name)


def load_champion():
    from src.serving import registry

    if "MLFLOW_TRACKING_URI" not in os.environ:
        mlflow.set_tracking_uri(load_config()["mlflow"]["tracking_uri"])
    model, info = registry.load(os.environ.get("MODEL_ALIAS", registry.ALIAS))
    return model.predictor, info


def create_app(predictor=None, info: dict | None = None, database: Path | None = None) -> FastAPI:
    state: dict = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))
        loaded = (predictor, info) if predictor else load_champion()
        state["predictor"], state["info"] = loaded
        state["version"] = f"{loaded[1]['name']}:{loaded[1]['version']}"
        state["metrics"] = Metrics(loaded[1])
        path = database or Path(os.environ.get("REQUESTS_DB", PROJECT_ROOT / "data" / "monitoring" / "requests.db"))
        state["store"] = RequestStore(path, float(os.environ.get("RETENTION_DAYS", "30")))
        state["store"].purge()
        path = state["predictor"].folder / "reference.pt"
        state["reference"] = drift.load(path) if path.is_file() else None
        yield

    app = FastAPI(title="CV category classifier", version="1.0",
                  description="Proposes one of 24 job categories for a CV. Not a hiring decision tool.",
                  lifespan=lifespan)

    @app.middleware("http")
    async def observe(request: Request, call_next):
        start = time.perf_counter()
        if int(request.headers.get("content-length") or 0) > MAX_BODY_BYTES:
            response: Response = JSONResponse({"detail": "Request body larger than 256 kB."}, 413)
        else:
            response = await call_next(request)
        endpoint = request.url.path if request.url.path in {
            "/predict", "/explain", "/feedback", "/health", "/model-info"} else "other"
        if request.url.path != "/metrics":
            state["metrics"].requests.labels(endpoint, response.status_code).inc()
            state["metrics"].latency.labels(endpoint).observe(time.perf_counter() - start)
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, error: RequestValidationError):
        # Drop the submitted values: an error message must not echo a CV back.
        return JSONResponse({"detail": [{"field": ".".join(str(p) for p in e["loc"]), "message": e["msg"]}
                                        for e in error.errors()]}, 422)

    def reference_values(result: dict, text: str | None) -> dict:
        reference = state["reference"]
        embedding = result["_embedding"]
        if reference is None or embedding is None:
            projection, unseen = [], 0.0
        else:
            projection = drift.project(reference, embedding).tolist()
            unseen = drift.unseen_rate(reference, text)
        return {"projection": projection, "unseen_rate": unseen}

    @app.post("/predict")
    def predict(payload: Modalities):
        start = time.perf_counter()
        model = state["predictor"]
        try:
            result = model.predict(payload.resume_text, payload.structured_features, payload.derive_structured)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        request_id = uuid.uuid4().hex
        features = result["_features"]
        state["store"].add({
            "request_id": request_id,
            "features": [features[n] for n in model.feature_names] if features else [],
            "prediction": model.labels.index(result["prediction"]), "confidence": result["confidence"],
            "missing_text": "text" in result["missing_modalities"],
            "missing_tabular": "tabular" in result["missing_modalities"],
            **reference_values(result, payload.resume_text)})
        metrics = state["metrics"]
        metrics.predictions.labels(result["prediction"]).inc()
        metrics.confidence.observe(result["confidence"])
        for name in result["missing_modalities"]:
            metrics.missing.labels(name).inc()
        body = {k: v for k, v in result.items() if not k.startswith("_")}
        return {**body, "model_version": state["version"], "request_id": request_id,
                "latency_ms": round(1000 * (time.perf_counter() - start), 1)}

    @app.post("/explain")
    def explain(payload: Modalities):
        try:
            report = state["predictor"].explain(payload.resume_text, payload.structured_features,
                                                payload.derive_structured)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        return {**report, "model_version": state["version"]}

    @app.post("/feedback")
    def feedback(payload: Feedback):
        labels = state["predictor"].labels
        if payload.label not in labels:
            raise HTTPException(422, f"Unknown label. Expected one of: {', '.join(labels)}")
        if not state["store"].label(payload.request_id, labels.index(payload.label)):
            raise HTTPException(404, "Unknown request_id (it may have been purged).")
        return {"status": "recorded"}

    @app.get("/health")
    def health():
        return {"status": "ok", "model": state["version"]}

    @app.get("/model-info")
    def model_info():
        model, loaded = state["predictor"], state["info"]
        return {"name": loaded["name"], "version": loaded["version"], "trained_at": model.manifest["trained_at"],
                "git_commit": loaded["tags"].get("git_commit"), "data_hash": loaded["tags"].get("data_hash"),
                "reference_metrics": model.manifest.get("metrics", {}), "labels": model.labels,
                "structured_feature_names": model.feature_names, "model_card": MODEL_CARD}

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(state["metrics"].registry), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
