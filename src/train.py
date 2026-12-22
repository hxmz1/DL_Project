"""Train the retained model (DVC stage ``train``). The test set is never read here."""

from __future__ import annotations

import argparse
import json

import mlflow

from src.common.config import PROJECT_ROOT, load_config
from src.data import load_splits
from src.training import runner


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/params.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_config(args.config)
    if args.epochs:
        config["training"]["epochs"] = args.epochs
    seed = config["project"]["random_seed"] if args.seed is None else args.seed
    records, labels, scaling = load_splits(config, config["model"]["modalities"])
    device = runner.pick_device(args.device)

    runner.start_mlflow(config, f"train-retained-seed{seed}", "fusion-retenue", seed)
    with mlflow.active_run():
        model, history, best_epoch = runner.fit(
            config, records, len(labels), seed, device,
            log=lambda metrics, step: mlflow.log_metrics(metrics, step=step))
        mlflow.log_params(runner.parameter_counts(model, config))
        mlflow.log_metric("best_epoch", best_epoch)

        outputs = config["paths"]["outputs"]
        checkpoint = PROJECT_ROOT / outputs["model"]
        runner.save_checkpoint(checkpoint, model, config, labels, scaling, records, seed, best_epoch)
        history_path = PROJECT_ROOT / outputs["history"]
        history_path.parent.mkdir(parents=True, exist_ok=True)
        history_path.write_text(json.dumps({"best_epoch": best_epoch, "history": history}, indent=2), encoding="utf-8")
        curves = PROJECT_ROOT / outputs["train_plots"] / "learning_curves.png"
        runner.plot_history(history, curves, "gated fusion")
        for path in (checkpoint, history_path, curves):
            mlflow.log_artifact(str(path))
        runner.log_config_artifact(config)
    best = history[best_epoch - 1]
    print(f"Best epoch {best_epoch}/{len(history)}: val macro-F1 {best['val_macro_f1']:.4f}")


if __name__ == "__main__":
    main()
