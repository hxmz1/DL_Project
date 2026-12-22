"""Draw the pipeline and model architecture figures used by the reports."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUTPUT = Path(__file__).resolve().parents[1] / "reports" / "figures"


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
        "kaggle": (0, 6, "Kaggle Resume.csv\n(DVC)", raw), "onet": (5, 6, "O*NET, 4 CSV\n(DVC)", raw),
        "kin": (0, 5, "kaggle_ingestion", step), "oin": (5, 5, "onet_ingestion\nvalidation, preparation", step),
        "val": (2.5, 4, "validation\n(quality gates)", step), "pre": (0, 3, "preprocessing", step),
        "split": (0, 2, "candidate_split\n70/15/15", step), "tab": (2.5, 1, "tabular_features", step),
        "align": (5, 2, "alignment\n(exploratory)", out), "feat": (0, 1, "features\nDistilBERT cache", step),
        "train": (0, 0, "train", model), "eval": (2.5, 0, "evaluate\n(test, once)", model),
        "base": (5, 0, "baselines\n5 models x 3 seeds", model),
    }
    arrows = [("kaggle", "kin"), ("onet", "oin"), ("kin", "val"), ("oin", "val"), ("kin", "pre"), ("pre", "split"),
              ("oin", "align"), ("split", "tab"), ("split", "feat"), ("feat", "train"), ("tab", "train"),
              ("train", "eval"), ("tab", "base")]
    _draw(boxes, arrows, (9, 7.5), "pipeline.png")


def architecture() -> None:
    text, tabular, fusion = "#dbeafe", "#dcfce7", "#f3e8ff"
    boxes = {
        "cv": (0, 5, "CV text", text), "num": (5, 5, "33 numeric features\nprofile + O*NET similarity", tabular),
        "bert": (0, 4, "DistilBERT (frozen)\n3 windows, mean pooling", text),
        "std": (5, 4, "standardisation\n(train statistics)", tabular),
        "pt": (0, 3, "Linear 768->256\nLayerNorm, ReLU", text), "pn": (5, 3, "MLP 33->128->256", tabular),
        "gate": (2.5, 2, "gate g = sigmoid(W[zt;zs]+b)\nz = g*zt + (1-g)*zs", fusion),
        "head": (2.5, 1, "head 256->128->24", fusion), "out": (2.5, 0, "category (24)", fusion),
    }
    arrows = [("cv", "bert"), ("bert", "pt"), ("pt", "gate"), ("num", "std"), ("std", "pn"), ("pn", "gate"),
              ("gate", "head"), ("head", "out")]
    _draw(boxes, arrows, (8, 6.5), "architecture.png")


if __name__ == "__main__":
    pipeline()
    architecture()
