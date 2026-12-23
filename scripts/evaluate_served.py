"""Test-set analysis of the deployed model: per class, calibration and degraded inputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from simulate_drift import test_cvs
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from src.common.config import load_config
from src.serving.predictor import Predictor


def typos(text: str, rate: float, rng) -> str:
    words = text.split()
    for i in np.flatnonzero(rng.random(len(words)) < rate):
        w = words[i]
        if len(w) > 3:
            j = int(rng.integers(1, len(w) - 2))
            words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    return " ".join(words)


def main() -> None:
    config = load_config()["task6"]
    predictor = Predictor(ROOT / config["bundle_dir"])
    texts, categories = test_cvs()
    labels = predictor.labels
    truth = np.array([labels.index(c) for c in categories])
    rng = np.random.default_rng(3)

    def run(items, derive=True, features=None):
        outputs = []
        for i, text in enumerate(items):
            given = None if features is None else features[i]
            result = predictor.probabilities(text, given) if not (text and derive and given is None) else \
                predictor.probabilities(text, predictor.derive_features(text))
            outputs.append(result)
        return np.stack(outputs)

    derived = [predictor.derive_features(t) for t in texts]
    full = run(texts, features=derived)
    guess = full.argmax(axis=1)
    score = lambda p: float(f1_score(truth, p.argmax(axis=1), average="macro", zero_division=0))
    conditions = {"complet": score(full),
                  "structurée absente": score(run(texts, derive=False)),
                  "texte absent": score(run([None] * len(texts), features=derived))}
    for rate in (0.05, 0.1, 0.2):
        conditions[f"fautes de frappe {int(rate * 100)} %"] = score(run([typos(t, rate, rng) for t in texts]))
    for kept in (0.5, 0.25, 0.1):
        cut = [" ".join(t.split()[: max(1, int(len(t.split()) * kept))]) for t in texts]
        conditions[f"texte réduit à {int(kept * 100)} %"] = score(run(cut))
    print(conditions, flush=True)

    precision, recall, f1, support = precision_recall_fscore_support(truth, guess, labels=range(len(labels)),
                                                                     zero_division=0)
    confidence, correct = full.max(axis=1), guess == truth
    bins = np.minimum((confidence * 10).astype(int), 9)
    ece = sum(abs(correct[bins == b].mean() - confidence[bins == b].mean()) * (bins == b).mean()
              for b in range(10) if (bins == b).any())
    selective = []
    for limit in (0.0, 0.5, 0.7, 0.9):
        keep = confidence >= limit
        selective.append({"min_confidence": limit, "coverage": float(keep.mean()),
                          "accuracy": float(correct[keep].mean())})
    report = {"conditions": conditions, "ece": float(ece), "selective": selective,
              "per_class": {n: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
                                "support": int(support[i])} for i, n in enumerate(labels)}}
    out = ROOT / config["output_dir"]
    (out / "served_model.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    figure, axis = plt.subplots(figsize=(9, 8))
    matrix = confusion_matrix(truth, guess, labels=range(len(labels)))
    axis.imshow(matrix / matrix.sum(axis=1, keepdims=True).clip(1), cmap="Blues")
    for i in range(len(labels)):
        for j in range(len(labels)):
            if matrix[i, j]:
                axis.text(j, i, matrix[i, j], ha="center", va="center", fontsize=6,
                          color="white" if i == j else "black")
    axis.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    axis.set_yticks(range(len(labels)), labels, fontsize=7)
    axis.set(xlabel="prédit", ylabel="vrai")
    figure.tight_layout()
    figure.savefig(out / "served_confusion.png", dpi=130)
    print(json.dumps({k: report[k] for k in ("ece", "selective")}))


if __name__ == "__main__":
    main()
