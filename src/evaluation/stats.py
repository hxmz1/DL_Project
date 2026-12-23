"""Uncertainty, paired tests, calibration and modality attribution for the evaluation."""

from __future__ import annotations

import itertools

import numpy as np
from scipy.stats import binomtest, wilcoxon
from sklearn.metrics import f1_score


def macro_f1(labels, predictions, num_classes: int) -> float:
    return float(f1_score(labels, predictions, labels=range(num_classes), average="macro", zero_division=0))


def bootstrap_ci(labels, predictions, num_classes: int, samples: int = 2000, seed: int = 0,
                 level: float = 0.95) -> dict[str, float]:
    """Percentile interval of the macro-F1 over test examples resampled with replacement.

    ``predictions`` may be 2-D (seeds, examples): the score is then averaged over seeds.
    """
    labels, predictions = np.asarray(labels), np.atleast_2d(predictions)
    rng = np.random.default_rng(seed)

    def score(index) -> float:
        return float(np.mean([macro_f1(labels[index], row[index], num_classes) for row in predictions]))

    scores = [score(rng.integers(0, len(labels), len(labels))) for _ in range(samples)]
    tail = (1 - level) / 2
    return {"estimate": score(np.arange(len(labels))),
            "low": float(np.quantile(scores, tail)), "high": float(np.quantile(scores, 1 - tail))}


def mcnemar_exact(labels, first, second) -> dict[str, float]:
    """Exact McNemar test on the examples that only one of the two models gets right."""
    labels, first, second = map(np.asarray, (labels, first, second))
    only_first = int(((first == labels) & (second != labels)).sum())
    only_second = int(((first != labels) & (second == labels)).sum())
    total = only_first + only_second
    p_value = float(binomtest(only_first, total, 0.5).pvalue) if total else 1.0
    return {"first_only": only_first, "second_only": only_second, "p_value": p_value}


def wilcoxon_seeds(first: list[float], second: list[float]) -> dict[str, float]:
    """Paired signed-rank test on per-seed scores."""
    difference = np.asarray(first) - np.asarray(second)
    p_value = float(wilcoxon(difference).pvalue) if np.any(difference) else 1.0
    return {"mean_difference": float(difference.mean()), "p_value": p_value}


def expected_calibration_error(probabilities, labels, bins: int = 10) -> dict:
    probabilities, labels = np.asarray(probabilities), np.asarray(labels)
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == labels
    edges = np.linspace(0, 1, bins + 1)
    rows, error = [], 0.0
    for low, high in itertools.pairwise(edges):
        inside = (confidence > low) & (confidence <= high)
        if inside.any():
            row = {"low": float(low), "high": float(high), "count": int(inside.sum()),
                   "confidence": float(confidence[inside].mean()), "accuracy": float(correct[inside].mean())}
            error += inside.mean() * abs(row["accuracy"] - row["confidence"])
            rows.append(row)
    return {"ece": float(error), "bins": rows}


def shapley_two(empty, first, second, both):
    """Exact Shapley values of two modalities from the values of the four coalitions."""
    return (0.5 * ((first - empty) + (both - second)), 0.5 * ((second - empty) + (both - first)))


def emap_projection(outputs: np.ndarray) -> np.ndarray:
    """EMAP (Hessel & Lee, 2020): best additive approximation on the diagonal.

    ``outputs[i, j]`` is the model output for the text of example i and the table of example j.
    """
    diagonal = np.arange(len(outputs))
    return outputs.mean(axis=1) + outputs.mean(axis=0)[diagonal] - outputs.mean(axis=(0, 1))
