"""Drift detection and the request journal."""

from __future__ import annotations

import time

import numpy as np
import pytest

from src.monitoring import drift
from src.monitoring.store import RequestStore

RNG = np.random.default_rng(0)


@pytest.fixture(scope="module")
def reference():
    size, rng = 600, np.random.default_rng(1)
    train_text = [f"{'audit ledger tax' if i % 2 else 'kitchen menu chef'} experience summary" for i in range(size)]
    return drift.build_reference(
        features=rng.normal(size=(size, 5)), feature_names=list("abcde"),
        embeddings=rng.normal(size=(size, 40)), predictions=rng.integers(0, 3, size),
        confidences=rng.beta(5, 2, size), texts=train_text, n_labels=3)


def window(reference, n=100, shift=0.0, seed=2, missing=0.0, labels=None):
    rng = np.random.default_rng(seed)
    rows = []
    for index in range(n):
        embedding = rng.normal(size=40) + shift
        rows.append({"features": (rng.normal(size=5) + shift).tolist(),
                     "projection": drift.project(reference, embedding).tolist(),
                     "prediction": int(rng.integers(0, 3)), "confidence": float(rng.beta(5, 2)),
                     "missing_text": bool(rng.random() < missing), "missing_tabular": False,
                     "unseen_rate": 0.0, "label": None if labels is None else labels[index]})
    return rows


@pytest.fixture(scope="module")
def thresholds(reference):
    pool = window(reference, n=600, seed=5)
    return drift.calibrate(reference, pool, window_size=100, draws=40)


def test_same_distribution_raises_no_alert(reference, thresholds):
    report = drift.evaluate(reference, window(reference), thresholds)
    assert report["alerts"] == []


def test_shifted_inputs_raise_alerts_on_the_affected_signals(reference, thresholds):
    report = drift.evaluate(reference, window(reference, shift=1.0), thresholds)
    assert {"tabular_drift_share", "text_domain_auc"} <= set(report["alerts"])


def test_missing_modality_rate_is_reported_and_alerted(reference, thresholds):
    report = drift.evaluate(reference, window(reference, missing=0.6), thresholds)
    assert report["metrics"]["missing_text_rate"] > 0.4
    assert "missing_text_rate" in report["alerts"]


def test_performance_is_computed_only_from_labelled_requests(reference, thresholds):
    assert drift.evaluate(reference, window(reference), thresholds)["metrics"]["labelled"] == 0
    rows = window(reference, n=50)
    for row in rows:
        row["label"] = row["prediction"]
    assert drift.evaluate(reference, rows, thresholds)["metrics"]["accuracy"] == 1.0


def test_new_vocabulary_is_measured(reference):
    assert drift.unseen_rate(reference, "audit ledger tax") == 0.0
    assert drift.unseen_rate(reference, "kubernetes terraform tax audit") == 0.5


def test_journal_keeps_no_raw_text_and_purges_old_rows(tmp_path):
    store = RequestStore(tmp_path / "requests.db", retention_days=30)
    store.add({"request_id": "a", "features": [1.0], "projection": [0.5], "prediction": 1, "confidence": 0.9,
               "missing_text": False, "missing_tabular": False, "unseen_rate": 0.0})
    with pytest.raises(ValueError, match="not allowed"):
        store.add({"request_id": "b", "resume_text": "Jane Doe"})
    assert store.label("a", 2) and not store.label("unknown", 2)
    assert store.recent(10)[0]["label"] == 2
    assert store.purge(now=time.time() + 31 * 86400) == 1
    assert store.recent(10) == []
