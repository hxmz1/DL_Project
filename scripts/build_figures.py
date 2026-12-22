"""Draw the pipeline and model architecture figures used by the reports."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import torch
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import confusion_matrix

from src.common.config import load_config
from src.data import load_splits
from src.models import MultimodalModel
from src.training import runner
from src.training.engine import classification_metrics

OUTPUT = ROOT / "reports" / "figures"


def _draw(boxes: dict, arrows: list, size: tuple, name: str) -> None:
    figure, axis = plt.subplots(figsize=size)
    for x, y, label, color in boxes.values():
        axis.add_patch(FancyBboxPatch((x - 1.05, y - 0.38), 2.1, 0.76, boxstyle="round,pad=0.04",
                                      facecolor=color, edgecolor="#334155"))
        axis.text(x, y, label, ha="center", va="center", fontsize=8.5)
    for start, end in arrows:
        (x0, y0), (x1, y1) = boxes[start][:2], boxes[end][:2]
        if abs(y1 - y0) < 0.1:
            tail, head = (x0 + 1.1, y0), (x1 - 1.1, y1)
        else:
            step = 0.43 if y1 < y0 else -0.43
            tail, head = (x0, y0 - step), (x1, y1 + step)
        axis.annotate("", xy=head, xytext=tail, arrowprops={"arrowstyle": "->", "color": "#334155"})
    xs, ys = [b[0] for b in boxes.values()], [b[1] for b in boxes.values()]
    axis.set_xlim(min(xs) - 1.3, max(xs) + 1.3)
    axis.set_ylim(min(ys) - 0.6, max(ys) + 0.6)
    axis.axis("off")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT / name, dpi=170, bbox_inches="tight")
    plt.close(figure)


def pipeline() -> None:
    raw, step, out, model = "#fde8c8", "#dbeafe", "#dcfce7", "#f3e8ff"
    boxes = {
        "kaggle": (0, 6, "CV Kaggle\nResume.csv (DVC)", raw), "onet": (5, 6, "O*NET, 4 CSV\n(DVC)", raw),
        "kin": (0, 5, "kaggle_ingestion", step), "oin": (5, 5, "onet_ingestion\nvalidation, préparation", step),
        "val": (2.5, 4, "validation\n(contrôles qualité)", step), "pre": (0, 3, "preprocessing", step),
        "split": (0, 2, "candidate_split\n70/15/15", step), "tab": (2.5, 1, "tabular_features", step),
        "align": (5, 2, "alignment\n(exploratoire)", out), "feat": (0, 1, "features\ncache DistilBERT", step),
        "train": (0, 0, "train", model), "eval": (2.5, 0, "evaluate\n(test, une fois)", model),
        "base": (5, 0, "baselines\n5 modèles x 3 graines", model),
    }
    arrows = [("kaggle", "kin"), ("onet", "oin"), ("kin", "val"), ("oin", "val"), ("kin", "pre"), ("pre", "split"),
              ("oin", "align"), ("split", "tab"), ("split", "feat"), ("feat", "train"), ("tab", "train"),
              ("train", "eval"), ("tab", "base")]
    _draw(boxes, arrows, (9, 7.5), "pipeline.png")


def architecture() -> None:
    text, tabular, fusion = "#dbeafe", "#dcfce7", "#f3e8ff"
    boxes = {
        "cv": (0, 5, "Texte du CV", text), "num": (5, 5, "33 variables numériques\nprofil + similarités O*NET", tabular),
        "bert": (0, 4, "DistilBERT (gelé)\n3 fenêtres, moyenne", text),
        "std": (5, 4, "standardisation\n(statistiques train)", tabular),
        "pt": (0, 3, "Linéaire 768->256\nLayerNorm, ReLU", text), "pn": (5, 3, "MLP 33->128->256", tabular),
        "gate": (2.5, 2, "porte g = sigmoid(W[zt;zs]+b)\nz = g*zt + (1-g)*zs", fusion),
        "head": (2.5, 1, "tête 256->128->24", fusion), "out": (2.5, 0, "catégorie (24)", fusion),
    }
    arrows = [("cv", "bert"), ("bert", "pt"), ("pt", "gate"), ("num", "std"), ("std", "pn"), ("pn", "gate"),
              ("gate", "head"), ("head", "out")]
    _draw(boxes, arrows, (8, 6.5), "architecture.png")


def results() -> None:
    """French versions of the result charts, drawn from the tracked runs of seed 42."""
    report = json.loads((ROOT / "reports" / "baseline_comparison.json").read_text(encoding="utf-8"))
    names = list(report["models"])
    scores = [report["models"][name]["test"]["macro_f1"] for name in names]
    figure, axis = plt.subplots(figsize=(9, 4))
    axis.barh(names, [score["mean"] for score in scores], xerr=[score["std"] for score in scores])
    axis.set_xlabel("macro-F1 de test (moyenne et écart type sur les graines)")
    _save(figure, "comparaison_macro_f1.png")

    config = load_config("configs/params.yaml")
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    client = mlflow.MlflowClient()
    experiment = client.get_experiment_by_name(config["mlflow"]["experiment_name"])
    for variant in ("fusion-retenue", "unimodal-texte"):
        run = client.search_runs(
            [experiment.experiment_id], f"attributes.run_name = '{variant}-seed42'",
            order_by=["attributes.start_time DESC"], max_results=1)[0]
        figure, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for axis, keys, title in ((axes[0], ("train_loss", "val_loss"), "perte"),
                                  (axes[1], ("train_macro_f1", "val_macro_f1"), "macro-F1")):
            for key, label in zip(keys, ("entraînement", "validation")):
                history = sorted(client.get_metric_history(run.info.run_id, key), key=lambda m: m.step)
                axis.plot([m.step for m in history], [m.value for m in history], label=label)
            axis.set_xlabel("époque")
            axis.set_title(f"{variant} - {title}")
            axis.legend()
        _save(figure, f"courbes_{variant}.png")

        if variant == "fusion-retenue":
            with tempfile.TemporaryDirectory() as folder:
                checkpoint = torch.load(client.download_artifacts(run.info.run_id, "model.pt", folder),
                                        weights_only=True)
            settings = {**config, "model": checkpoint["config"]["model"]}
            records, labels, _ = load_splits(settings, settings["model"]["modalities"])
            model = MultimodalModel(settings, checkpoint["input_dims"], len(labels))
            model.load_state_dict(checkpoint["model_state_dict"])
            output = runner.predict(model, records["test"], settings, runner.pick_device("cpu"))
            score = classification_metrics(output["labels"], output["predictions"], len(labels))["macro_f1"]
            print(f"macro-F1 {score:.4f}")
            matrix = confusion_matrix(output["labels"], output["predictions"], labels=range(len(labels)))
            figure, axis = plt.subplots(figsize=(10, 9))
            axis.imshow(matrix, cmap="Blues")
            axis.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
            axis.set_yticks(range(len(labels)), labels, fontsize=7)
            for row, column in zip(*matrix.nonzero()):
                axis.text(column, row, matrix[row, column], ha="center", va="center", fontsize=6,
                          color="white" if matrix[row, column] > matrix.max() / 2 else "black")
            axis.set_xlabel("classe prédite")
            axis.set_ylabel("classe réelle")
            axis.set_title("fusion-retenue - test")
            _save(figure, "matrice_confusion.png")


def _save(figure, name: str) -> None:
    figure.tight_layout()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT / name, dpi=130)
    plt.close(figure)


if __name__ == "__main__":
    pipeline()
    architecture()
    results()
