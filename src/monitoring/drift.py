"""Drift of each modality and of the predictions, against a reference built from the project data.

Alert thresholds are not chosen by hand: they are the 99th percentile of each statistic over
windows drawn from data the model has never been trained on and that has not drifted, so a
normal window raises a false alarm about once in a hundred evaluations per signal.
"""

from __future__ import annotations

import re

import numpy as np
from scipy.stats import ks_2samp
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

SIGNALS = ("tabular_drift_share", "text_domain_auc", "unseen_word_rate", "prediction_psi",
           "confidence_ks", "missing_text_rate", "missing_tabular_rate")
MISSING_FLOOR = 0.10  # a missing-rate alert also needs at least this share of requests


def load(path) -> dict:
    """Reference saved inside the model bundle."""
    import torch

    data = torch.load(path, weights_only=True)
    return {key: value.numpy() if hasattr(value, "numpy") else value for key, value in data.items()}


def words(text: str) -> list[str]:
    return re.findall(r"[a-z]{3,}", str(text).lower())


def build_reference(*, features, feature_names, embeddings, predictions, confidences, texts,
                    n_labels: int, components: int = 16, min_documents: int = 3) -> dict:
    """``features``/``texts`` come from the training set; ``embeddings`` and the model outputs
    come from validation, because the fine-tuned encoder behaves differently on its training data."""
    projector = PCA(n_components=components, random_state=0).fit(embeddings)
    counts: dict[str, int] = {}
    for text in texts:
        for word in set(words(text)):
            counts[word] = counts.get(word, 0) + 1
    return {"features": np.asarray(features, dtype=float), "feature_names": list(feature_names),
            "projection": projector.transform(embeddings), "mean": projector.mean_,
            "components": projector.components_, "predictions": np.asarray(predictions),
            "confidences": np.asarray(confidences, dtype=float), "n_labels": int(n_labels),
            "vocabulary": sorted(w for w, n in counts.items() if n >= min_documents)}


def project(reference: dict, embedding) -> np.ndarray:
    return (np.asarray(embedding, dtype=float) - reference["mean"]) @ reference["components"].T


def unseen_rate(reference: dict, text: str) -> float:
    tokens = words(text)
    if not tokens:
        return 0.0
    known = reference.get("_known")
    if known is None:
        known = reference["_known"] = set(reference["vocabulary"])
    return sum(token not in known for token in tokens) / len(tokens)


def _psi(expected: np.ndarray, actual: np.ndarray, n_labels: int) -> float:
    first = (np.bincount(expected, minlength=n_labels) + 0.5) / (len(expected) + 0.5 * n_labels)
    second = (np.bincount(actual, minlength=n_labels) + 0.5) / (len(actual) + 0.5 * n_labels)
    return float(np.sum((second - first) * np.log(second / first)))


def _domain_auc(reference: np.ndarray, current: np.ndarray) -> float:
    """How well a classifier tells production from reference: 0.5 means indistinguishable."""
    data = np.vstack([reference, current])
    origin = np.r_[np.zeros(len(reference)), np.ones(len(current))]
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    scores = cross_val_predict(LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced"),
                               data, origin, cv=folds, method="predict_proba")[:, 1]
    return float(roc_auc_score(origin, scores))


def metrics(reference: dict, rows: list[dict]) -> dict:
    result = {"requests": len(rows),
              "missing_text_rate": float(np.mean([r["missing_text"] for r in rows])),
              "missing_tabular_rate": float(np.mean([r["missing_tabular"] for r in rows]))}
    features = np.array([r["features"] for r in rows if not r["missing_tabular"]], dtype=float)
    if len(features) >= 20:
        level = 0.05 / features.shape[1]  # Bonferroni over the features
        drifted = [name for i, name in enumerate(reference["feature_names"])
                   if ks_2samp(reference["features"][:, i], features[:, i]).pvalue < level]
        result["tabular_drift_share"] = len(drifted) / features.shape[1]
        result["drifted_features"] = drifted
    present = [r for r in rows if not r["missing_text"]]
    if len(present) >= 20:
        result["text_domain_auc"] = _domain_auc(reference["projection"],
                                                np.array([r["projection"] for r in present]))
        result["unseen_word_rate"] = float(np.mean([r["unseen_rate"] for r in present]))
    predictions = np.array([r["prediction"] for r in rows])
    result["prediction_psi"] = _psi(reference["predictions"], predictions, reference["n_labels"])
    confidences = np.array([r["confidence"] for r in rows])
    result["confidence_ks"] = float(ks_2samp(reference["confidences"], confidences).statistic)
    result["mean_confidence"] = float(confidences.mean())
    labelled = [r for r in rows if r.get("label") is not None]
    result["labelled"] = len(labelled)
    if labelled:
        truth, guess = [r["label"] for r in labelled], [r["prediction"] for r in labelled]
        result["accuracy"] = float(np.mean(np.array(truth) == np.array(guess)))
        result["macro_f1"] = float(f1_score(truth, guess, average="macro", zero_division=0))
    return result


def calibrate(reference: dict, pool: list[dict], window_size: int, draws: int = 200,
              quantile: float = 0.99, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    samples = [metrics(reference, [pool[i] for i in rng.choice(len(pool), window_size, replace=True)])
               for _ in range(draws)]
    limits = {name: float(np.quantile([s[name] for s in samples if name in s], quantile))
              for name in SIGNALS if any(name in s for s in samples)}
    for name in ("missing_text_rate", "missing_tabular_rate"):
        limits[name] = max(limits.get(name, 0.0), MISSING_FLOOR)
    return limits


def evaluate(reference: dict, rows: list[dict], thresholds: dict) -> dict:
    values = metrics(reference, rows)
    alerts = [name for name, limit in thresholds.items() if values.get(name, 0.0) > limit]
    return {"metrics": values, "alerts": alerts, "thresholds": thresholds}
