"""Figure of the complete system for the final report."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
BOXES = {
    "sources": (0.3, 8.6, "Collecte\nKaggle CV, O*NET"),
    "data": (3.5, 8.6, "DataOps (DVC)\ningestion, qualité,\ndécoupage"),
    "train": (6.7, 8.6, "Entraînement\nOptuna, évaluation,\nMLflow"),
    "package": (9.9, 8.6, "Empaquetage\ntest de\nnon-régression"),
    "registry": (9.9, 6.0, "Registre MLflow\nalias champion"),
    "api": (6.7, 6.0, "API FastAPI\n/predict /explain"),
    "ui": (0.3, 6.0, "Interface\nStreamlit"),
    "journal": (6.7, 3.4, "Journal SQLite\nvaleurs dérivées\n30 jours"),
    "monitor": (9.9, 3.4, "Moniteur de dérive"),
    "prometheus": (9.9, 0.8, "Prometheus\nalertes, Grafana"),
    "retrain": (3.5, 0.8, "Réentraînement\nchampion contre\nchallenger"),
}
ARROWS = (("sources", "data"), ("data", "train"), ("train", "package"), ("package", "registry"),
          ("registry", "api"), ("ui", "api"), ("api", "journal"), ("journal", "monitor"),
          ("monitor", "prometheus"), ("registry", "monitor"), ("prometheus", "retrain"), ("retrain", "data"))


def main() -> None:
    figure, axis = plt.subplots(figsize=(10, 7.4))
    axis.set_xlim(0, 12.6)
    axis.set_ylim(0.3, 10.4)
    axis.axis("off")
    centres = {}
    for key, (x, y, label) in BOXES.items():
        axis.add_patch(FancyBboxPatch((x, y), 2.3, 1.5, boxstyle="round,pad=0.08", facecolor="#e8f0fa",
                                      edgecolor="#003e94"))
        axis.text(x + 1.15, y + 0.75, label, ha="center", va="center", fontsize=8.5)
        centres[key] = (x + 1.15, y + 0.75)
    for first, second in ARROWS:
        (x1, y1), (x2, y2) = centres[first], centres[second]
        axis.annotate("", xy=(x2, y2), xytext=(x1, y1),
                      arrowprops={"arrowstyle": "->", "color": "#555555", "shrinkA": 45, "shrinkB": 45})
    figure.tight_layout()
    figure.savefig(ROOT / "reports" / "figures" / "system.png", dpi=150)


if __name__ == "__main__":
    main()
