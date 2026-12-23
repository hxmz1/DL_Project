"""Parts A and C: tuned models over 10 seeds, confidence intervals, paired tests and ablations."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.data import load_split
from src.evaluation import common, stats
from src.training import runner

# One component removed or replaced at a time, starting from the tuned retained fusion.
ABLATIONS = {
    "sans-texte": {"model.modalities": ["tabular"]},
    "sans-structuree": {"model.modalities": ["text"]},
    "concatenation": {"model.fusion.name": "concat"},
    "fusion-tardive": {"model.fusion.name": "late"},
    "attention-croisee": {"model.fusion.name": "cross_attention"},
    "sans-modality-dropout": {"model.modality_dropout": 0.0},
    "sans-pertes-auxiliaires": {"model.auxiliary_loss_weight": 0.0},
    "sans-poids-de-classes": {"model.class_weights": False},
    "sans-augmentation": {"augmentations.enabled": False},
}


def train_seeds(config, settings, records, labels, seeds, keep: str | None = None):
    """Test and validation probabilities of one configuration for every seed."""
    test, validation = [], []
    models_dir = ROOT / config["task5"]["models_dir"]
    for seed in seeds:
        model, _, epoch = runner.fit(settings, records, len(labels), seed, runner.pick_device("cpu"))
        test.append(common.softmax(common.logits(model, records["test"], settings)))
        validation.append(common.softmax(common.logits(model, records["validation"], settings)))
        if keep and seed == seeds[0]:
            runner.save_checkpoint(models_dir / f"{keep}-seed{seed}.pt", model, settings, labels, {}, records,
                                   seed, epoch)
    return np.stack(test), np.stack(validation)


def per_seed(truth, probabilities, count) -> list[float]:
    return [stats.macro_f1(truth, row.argmax(axis=1), count) for row in probabilities]


def describe(config, truth, probabilities, validation_truth, validation, count) -> dict:
    predictions = probabilities.argmax(axis=2)
    scores = per_seed(truth, probabilities, count)
    onehot = np.eye(count)[truth]
    interval = stats.bootstrap_ci(truth, predictions, count, samples=config["task5"]["bootstrap_samples"])
    return {
        "seeds": len(scores),
        "test_macro_f1": {"mean": float(np.mean(scores)), "std": float(np.std(scores)), "values": scores,
                          "ci95": [interval["low"], interval["high"]]},
        "test_accuracy": float(np.mean(predictions == truth)),
        "validation_macro_f1": float(np.mean(per_seed(validation_truth, validation, count))),
        "roc_auc_macro": float(np.mean([roc_auc_score(onehot, row, average="macro") for row in probabilities])),
        "pr_auc_macro": float(np.mean([average_precision_score(onehot, row, average="macro")
                                       for row in probabilities])),
        "ece": float(np.mean([stats.expected_calibration_error(row, truth)["ece"] for row in probabilities])),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/params.yaml")
    args = parser.parse_args(argv)
    config = common.load_config(args.config)
    out = common.output_dir(config)
    seeds = config["task5"]["seeds"]
    params = common.best_params(config)
    records, labels, _ = common.records_for(config)
    count = len(labels)
    truth, validation_truth = common.labels_of(records["test"]), common.labels_of(records["validation"])

    probabilities, results = {}, {}
    for variant in common.NEURAL:
        settings = common.variant_config(config, variant, params[variant])
        probabilities[variant], validation = train_seeds(config, settings, records, labels, seeds, keep=variant)
        results[variant] = describe(config, truth, probabilities[variant], validation_truth, validation, count)
        print(variant, round(results[variant]["test_macro_f1"]["mean"], 4), flush=True)

    tfidf = common.fit_tfidf(config, params[common.TFIDF])
    probabilities[common.TFIDF] = tfidf.predict_proba(common.texts_of(config, "test"))[None]
    results[common.TFIDF] = describe(config, truth, probabilities[common.TFIDF], validation_truth,
                                     tfidf.predict_proba(common.texts_of(config, "validation"))[None], count)
    np.savez_compressed(out / "test_probabilities.npz", truth=truth, **probabilities)

    # Paired tests of the retained fusion against the reference models.
    tests = {}
    unimodal = max(("unimodal-texte", "unimodal-tabulaire"), key=lambda n: results[n]["validation_macro_f1"])
    for other in (unimodal, "fusion-simple-concat", "fusion-simple-late", common.TFIDF):
        reference = probabilities[other]
        pairs = [stats.mcnemar_exact(truth, probabilities[common.FINAL][i].argmax(axis=1),
                                     reference[min(i, len(reference) - 1)].argmax(axis=1))
                 for i in range(len(seeds))]
        entry = {"mcnemar_first_seed": pairs[0],
                 "mcnemar_median_p": float(np.median([p["p_value"] for p in pairs])),
                 "mcnemar_seeds_significant": sum(p["p_value"] < 0.05 for p in pairs)}
        if other != common.TFIDF:
            entry["wilcoxon"] = stats.wilcoxon_seeds(results[common.FINAL]["test_macro_f1"]["values"],
                                                     results[other]["test_macro_f1"]["values"])
        tests[f"{common.FINAL} vs {other}"] = entry

    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment("task5_evaluation")
    ablations = {"modele-complet": results[common.FINAL]}
    for name, extra in ABLATIONS.items():
        settings = common.variant_config(config, common.FINAL, params[common.FINAL], extra)
        test, validation = train_seeds(config, settings, records, labels, seeds)
        ablations[name] = describe(config, truth, test, validation_truth, validation, count)
        ablations[name]["wilcoxon_vs_complete"] = stats.wilcoxon_seeds(
            ablations[name]["test_macro_f1"]["values"], results[common.FINAL]["test_macro_f1"]["values"])
        print("ablation", name, round(ablations[name]["test_macro_f1"]["mean"], 4), flush=True)
    for name, entry in {**results, **{f"ablation-{k}": v for k, v in ablations.items()}}.items():
        with mlflow.start_run(run_name=name):
            mlflow.set_tags({"model_type": name, "task": "task5", "author": config["mlflow"]["author"],
                             **runner.data_version(config)})
            mlflow.log_metrics({"test_macro_f1": entry["test_macro_f1"]["mean"],
                                "val_macro_f1": entry["validation_macro_f1"], "ece": entry["ece"]})

    common.write_json(out / "evaluation.json", {"models": results, "tests": tests, "best_unimodal": unimodal})
    common.write_json(out / "ablations.json", ablations)
    analyse(config, records, labels, truth, probabilities)


def analyse(config, records, labels, truth, probabilities) -> None:
    """Per-class results, curves, calibration and error analysis (first seed of each model)."""
    out = common.output_dir(config)
    count = len(labels)
    predicted = {name: value[0].argmax(axis=1) for name, value in probabilities.items()}
    common.write_json(out / "per_class.json", {
        name: classification_report(truth, value, labels=range(count), target_names=labels, output_dict=True,
                                    zero_division=0) for name, value in predicted.items()})

    onehot = np.eye(count)[truth]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, value in probabilities.items():
        false, true, _ = roc_curve(onehot.ravel(), value[0].ravel())
        precision, recall, _ = precision_recall_curve(onehot.ravel(), value[0].ravel())
        axes[0].plot(false, true, label=name)
        axes[1].plot(recall, precision, label=name)
    axes[0].set(title="Courbes ROC (micro-moyenne)", xlabel="taux de faux positifs", ylabel="taux de vrais positifs")
    axes[1].set(title="Courbes précision-rappel (micro-moyenne)", xlabel="rappel", ylabel="précision")
    axes[0].legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(out / "roc_pr.png", dpi=130)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(5.5, 4.5))
    axis.plot([0, 1], [0, 1], "k--", linewidth=1, label="calibration parfaite")
    for name in (common.FINAL, "unimodal-texte", common.TFIDF):
        calibration = stats.expected_calibration_error(probabilities[name][0], truth)
        axis.plot([b["confidence"] for b in calibration["bins"]], [b["accuracy"] for b in calibration["bins"]],
                  marker="o", label=f"{name} (ECE {calibration['ece']:.2f})")
    axis.set(xlabel="confiance moyenne", ylabel="exactitude", title="Diagramme de fiabilité (test)")
    axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(out / "reliability.png", dpi=130)
    plt.close(figure)

    matrix = confusion_matrix(truth, predicted[common.FINAL], labels=range(count))
    figure, axis = plt.subplots(figsize=(10, 9))
    axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(count), labels, rotation=90, fontsize=7)
    axis.set_yticks(range(count), labels, fontsize=7)
    for row, column in zip(*matrix.nonzero()):
        axis.text(column, row, matrix[row, column], ha="center", va="center", fontsize=6,
                  color="white" if matrix[row, column] > matrix.max() / 2 else "black")
    axis.set(xlabel="classe prédite", ylabel="classe réelle", title="Fusion retenue optimisée - test")
    figure.tight_layout()
    figure.savefig(out / "confusion_matrix.png", dpi=130)
    plt.close(figure)

    frame = load_split(config, "test")
    words = frame["Resume_str"].fillna("").str.split().str.len().to_numpy()
    correct = predicted[common.FINAL] == truth
    quartile = np.searchsorted(np.quantile(words, [0.25, 0.5, 0.75]), words)
    text_ok = predicted["unimodal-texte"] == truth
    table_ok = predicted["unimodal-tabulaire"] == truth
    agree = predicted["unimodal-texte"] == predicted["unimodal-tabulaire"]
    wrong = np.flatnonzero(~correct)
    confidence = probabilities[common.FINAL][0].max(axis=1)
    examples = [{"id": str(frame["ID"].iloc[i]), "true": labels[truth[i]],
                 "predicted": labels[predicted[common.FINAL][i]], "confidence": float(confidence[i]),
                 "words": int(words[i]), "start": common.redact(" ".join(str(frame["Resume_str"].iloc[i]).split()))[:70]}
                for i in wrong[np.argsort(-confidence[wrong])][:8]]
    common.write_json(out / "errors.json", {
        "errors": len(wrong),
        "accuracy_by_length_quartile": [{"quartile": q + 1, "n": int((quartile == q).sum()),
                                         "max_words": int(words[quartile == q].max()),
                                         "accuracy": float(correct[quartile == q].mean())} for q in range(4)],
        "accuracy_when_unimodal_models_agree": {"n": int(agree.sum()), "accuracy": float(correct[agree].mean())},
        "accuracy_when_unimodal_models_disagree": {"n": int((~agree).sum()),
                                                   "accuracy": float(correct[~agree].mean())},
        "errors_where_no_unimodal_model_is_right": int((~correct & ~text_ok & ~table_ok).sum()),
        "errors_where_a_unimodal_model_is_right": int((~correct & (text_ok | table_ok)).sum()),
        "most_confident_errors": examples,
    })


if __name__ == "__main__":
    main()
