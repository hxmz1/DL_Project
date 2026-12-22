"""Compare unimodal models, simple fusions and the retained fusion on the same splits.

Every variant is trained with each seed, selected on validation and tested once.
"""

from __future__ import annotations

import argparse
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
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.common.config import load_config
from src.data import load_split, load_splits
from src.training import runner
from src.training.engine import classification_metrics

KEPT = ("accuracy", "macro_f1", "macro_precision", "macro_recall", "weighted_f1")


def mask_category_words(frame) -> list[str]:
    """Remove the words of its own category from each CV (probe of the job-title shortcut)."""
    texts = []
    for text, category in zip(frame["Resume_str"].fillna(""), frame["Category"]):
        words = {word for word in category.lower().replace("-", " ").split() if len(word) > 1}
        texts.append(" ".join(w for w in text.split() if w.lower().strip(".,:;()") not in words))
    return texts


def tfidf_baseline(config: dict) -> tuple[dict, dict]:
    frames = {name: load_split(config, name) for name in ("train", "validation", "test")}
    results, probe = {}, {}
    for masked in (False, True):
        texts = {name: mask_category_words(frame) if masked else frame["Resume_str"].fillna("").tolist()
                 for name, frame in frames.items()}
        vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")
        classifier = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
        classifier.fit(vectorizer.fit_transform(texts["train"]), frames["train"]["Category"])
        labels = sorted(frames["train"]["Category"].unique())
        for split in ("validation", "test"):
            predicted = classifier.predict(vectorizer.transform(texts[split]))
            truth = frames[split]["Category"]
            metrics = classification_metrics([labels.index(v) for v in truth],
                                             [labels.index(v) for v in predicted], len(labels))
            (probe if masked else results)[split] = {key: metrics[key] for key in KEPT}
    return results, probe


def summarise(runs: list[dict], split: str) -> dict[str, dict[str, float]]:
    return {key: {"mean": float(np.mean([run[split][key] for run in runs])),
                  "std": float(np.std([run[split][key] for run in runs]))} for key in runs[0][split]}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/params.yaml")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args(argv)
    config = load_config(args.config)
    outputs = config["paths"]["outputs"]
    device = runner.pick_device(args.device)
    plots = ROOT / outputs["comparison_plots"]
    plots.mkdir(parents=True, exist_ok=True)
    report: dict = {"seeds": config["experiments"]["seeds"], "models": {}}

    tfidf, probe = tfidf_baseline(config)
    runner.start_mlflow(config, "tfidf-logistic-regression", "unimodal-texte-tfidf", config["project"]["random_seed"])
    with mlflow.active_run():
        mlflow.log_metrics({f"test_{k}": v for k, v in tfidf["test"].items()})
        mlflow.log_metrics({f"val_{k}": v for k, v in tfidf["validation"].items()})
    report["models"]["tfidf-logreg"] = {"modalities": ["text"], "validation": summarise([tfidf], "validation"),
                                        "test": summarise([tfidf], "test"), "seeds_run": 1}
    report["title_shortcut_probe_tfidf"] = {"original": tfidf["test"], "category_words_removed": probe["test"]}

    for variant, overrides in config["experiments"]["variants"].items():
        variant_config = runner.with_overrides(config, overrides)
        modalities = variant_config["model"]["modalities"]
        records, labels, scaling = load_splits(variant_config, modalities)
        runs = []
        for seed in config["experiments"]["seeds"]:
            runner.start_mlflow(variant_config, f"{variant}-seed{seed}", variant, seed)
            with mlflow.active_run():
                model, history, best_epoch = runner.fit(
                    variant_config, records, len(labels), seed, device,
                    log=lambda metrics, step: mlflow.log_metrics(metrics, step=step))
                counts = runner.parameter_counts(model, variant_config)
                prediction = runner.predict(model, records["test"], variant_config, device)
                test = classification_metrics(prediction["labels"], prediction["predictions"], len(labels))
                validation = history[best_epoch - 1]
                run = {"seed": seed, "best_epoch": best_epoch, "epochs_run": len(history),
                       "validation": {k: validation[f"val_{k}"] for k in KEPT},
                       "test": {k: test[k] for k in KEPT},
                       "epoch_seconds": float(np.mean([row["epoch_seconds"] for row in history])), **counts}
                if len(modalities) > 1:
                    for name in modalities:
                        hidden = runner.evaluate(model, records["test"], variant_config, device, len(labels), name)
                        run[f"without_{name}"] = {k: hidden[k] for k in KEPT}
                    if "mean_text_gate" in prediction:
                        run["mean_text_gate"] = prediction["mean_text_gate"]
                mlflow.log_params(counts)
                mlflow.log_metrics({f"test_{k}": v for k, v in test.items()})
                mlflow.log_metric("best_epoch", best_epoch)
                with tempfile.TemporaryDirectory() as folder:
                    folder = Path(folder)
                    runner.save_checkpoint(folder / "model.pt", model, variant_config, labels, scaling,
                                           records, seed, best_epoch)
                    runner.plot_history(history, folder / "learning_curves.png", variant)
                    runner.plot_confusion(prediction["labels"], prediction["predictions"], labels,
                                          folder / "confusion_matrix.png", f"{variant} - test")
                    (folder / "per_class.json").write_text(json.dumps(
                        runner.per_class(prediction["labels"], prediction["predictions"], labels)), encoding="utf-8")
                    mlflow.log_artifacts(str(folder))
                    if seed == config["experiments"]["seeds"][0]:
                        for name in ("learning_curves", "confusion_matrix"):
                            (plots / f"{variant}_{name}.png").write_bytes((folder / f"{name}.png").read_bytes())
                runner.log_config_artifact(variant_config)
            runs.append(run)
            print(f"{variant} seed {seed}: test acc {test['accuracy']:.4f} macro-F1 {test['macro_f1']:.4f}", flush=True)
        entry = {"modalities": modalities, "seeds_run": len(runs), "runs": runs,
                 "validation": summarise(runs, "validation"), "test": summarise(runs, "test"),
                 "trainable_params": runs[0]["trainable_params"], "total_params": runs[0]["total_params"],
                 "epoch_seconds": float(np.mean([r["epoch_seconds"] for r in runs]))}
        for key in ("without_text", "without_tabular"):
            if key in runs[0]:
                entry[key] = summarise(runs, key)
        if "mean_text_gate" in runs[0]:
            entry["mean_text_gate"] = float(np.mean([r["mean_text_gate"] for r in runs]))
        report["models"][variant] = entry

    path = ROOT / outputs["comparison"]
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_table(report, path.with_suffix(".md"))
    names = list(report["models"])
    figure, axis = plt.subplots(figsize=(9, 4))
    axis.barh(names, [report["models"][n]["test"]["macro_f1"]["mean"] for n in names],
              xerr=[report["models"][n]["test"]["macro_f1"]["std"] for n in names])
    axis.set_xlabel("test macro-F1 (mean and std over seeds)")
    figure.tight_layout()
    figure.savefig(plots / "macro_f1_comparison.png", dpi=130)
    plt.close(figure)
    print(path.with_suffix(".md").read_text(encoding="utf-8"))


def write_table(report: dict, path: Path) -> None:
    lines = ["| Model | Modalities | Test macro-F1 | Test accuracy | Val macro-F1 | Trainable params | s/epoch |",
             "|---|---|---|---|---|---|---|"]
    for name, entry in report["models"].items():
        def cell(split, key, entry=entry):
            value = entry[split][key]
            return f"{value['mean']:.3f} ± {value['std']:.3f}"
        lines.append(f"| {name} | {' + '.join(entry['modalities'])} | {cell('test', 'macro_f1')} | "
                     f"{cell('test', 'accuracy')} | {cell('validation', 'macro_f1')} | "
                     f"{entry.get('trainable_params', '-')} | "
                     f"{format(entry['epoch_seconds'], '.1f') if 'epoch_seconds' in entry else '-'} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
