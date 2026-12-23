"""Model monitoring service: evaluates the last window of the journal and exposes it to Prometheus.

    python -m src.monitoring.service
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import mlflow
from prometheus_client import Gauge, start_http_server

from src.common.config import PROJECT_ROOT, load_config
from src.monitoring import drift
from src.monitoring.store import RequestStore

METRIC = Gauge("cv_drift_value", "Drift statistic on the last window", ["signal"])
THRESHOLD = Gauge("cv_drift_threshold", "Alert threshold", ["signal"])
ALERT = Gauge("cv_drift_alert", "1 when the statistic is above its threshold", ["signal"])
QUALITY = Gauge("cv_quality", "Measured on requests that received a label", ["measure"])
WINDOW = Gauge("cv_drift_window_requests", "Requests in the evaluated window")


def load_reference() -> dict:
    """The reference travels with the champion model in the registry."""
    if "MLFLOW_TRACKING_URI" not in os.environ:
        mlflow.set_tracking_uri(load_config()["mlflow"]["tracking_uri"])
    folder = mlflow.artifacts.download_artifacts("models:/cv-fusion@champion")
    return drift.load(next(Path(folder).rglob("reference.pt")))


def publish(report: dict) -> None:
    values = report["metrics"]
    WINDOW.set(values["requests"])
    for signal, limit in report["thresholds"].items():
        THRESHOLD.labels(signal).set(limit)
        if signal in values:
            METRIC.labels(signal).set(values[signal])
        ALERT.labels(signal).set(int(signal in report["alerts"]))
    for measure in ("accuracy", "macro_f1", "labelled", "mean_confidence"):
        if measure in values:
            QUALITY.labels(measure).set(values[measure])


def main() -> None:
    config = load_config()["task6"]["monitoring"]
    store = RequestStore(os.environ.get("REQUESTS_DB", PROJECT_ROOT / "data" / "monitoring" / "requests.db"),
                         float(os.environ.get("RETENTION_DAYS", config["retention_days"])))
    reference = load_reference()
    start_http_server(int(os.environ.get("MONITOR_PORT", "8001")))
    window = int(os.environ.get("MONITOR_WINDOW", config["window"]))
    interval = float(os.environ.get("MONITOR_INTERVAL", "15"))
    while True:
        store.purge()
        rows = store.recent(window)
        if len(rows) >= window // 2:
            report = drift.evaluate(reference, rows, reference["thresholds"])
            publish(report)
            print(json.dumps({"window": len(rows), "alerts": report["alerts"]}), flush=True)
        time.sleep(interval)


if __name__ == "__main__":
    main()
