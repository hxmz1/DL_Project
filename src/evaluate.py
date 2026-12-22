"""Evaluate the final model once on the test set (DVC stage ``evaluate``)."""

from __future__ import annotations

import argparse
import json

import mlflow
import torch

from src.common.config import PROJECT_ROOT, load_config
from src.data import load_splits
from src.models import MultimodalModel
from src.training import runner
from src.training.engine import classification_metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/params.yaml")
    parser.add_argument("--model", default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args(argv)
    config = load_config(args.config)
    outputs = config["paths"]["outputs"]
    device = runner.pick_device(args.device)

    checkpoint = torch.load(PROJECT_ROOT / (args.model or outputs["model"]), map_location=device, weights_only=True)
    config["model"] = checkpoint["config"]["model"]
    records, labels, _ = load_splits(config, config["model"]["modalities"])
    if labels != checkpoint["labels"]:
        raise ValueError("The label list differs from the one used for training.")
    model = MultimodalModel(config, checkpoint["input_dims"], len(labels)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    prediction = runner.predict(model, records["test"], config, device)
    metrics = classification_metrics(prediction["labels"], prediction["predictions"], len(labels))
    metrics["loss"] = prediction["loss"]
    if "mean_text_gate" in prediction:
        metrics["mean_text_gate"] = prediction["mean_text_gate"]
    if len(config["model"]["modalities"]) > 1:
        for name in config["model"]["modalities"]:
            without = runner.evaluate(model, records["test"], config, device, len(labels), masked=name)
            metrics[f"without_{name}_accuracy"] = without["accuracy"]
            metrics[f"without_{name}_macro_f1"] = without["macro_f1"]

    metrics_path = PROJECT_ROOT / outputs["metrics"]
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    plots = PROJECT_ROOT / outputs["eval_plots"]
    runner.plot_confusion(prediction["labels"], prediction["predictions"], labels,
                          plots / "confusion_matrix.png", "Retained model - test set")
    (plots / "per_class.json").write_text(
        json.dumps(runner.per_class(prediction["labels"], prediction["predictions"], labels), indent=2),
        encoding="utf-8")

    runner.start_mlflow(config, f"evaluate-retained-seed{checkpoint['seed']}", "fusion-retenue", checkpoint["seed"])
    with mlflow.active_run():
        mlflow.log_metrics({f"test_{key}": value for key, value in metrics.items()})
        mlflow.log_artifacts(str(plots), artifact_path="evaluation")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
