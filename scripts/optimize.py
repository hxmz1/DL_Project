"""Bayesian hyperparameter search (TPE with median pruning), same budget for every model.

Only the validation set is read for the objective. Every trial is a nested MLflow run.
"""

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
import optuna

from src.evaluation import common, stats
from src.training import runner


def suggest_neural(trial: optuna.Trial, variant: str) -> dict:
    params = {
        "encoder_lr": trial.suggest_float("encoder_lr", 1e-4, 1e-2, log=True),
        "head_lr": trial.suggest_float("head_lr", 1e-4, 1e-2, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-4, 0.1, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64]),
        "dim": trial.suggest_categorical("dim", [128, 256, 384]),
        "encoder_dropout": trial.suggest_float("encoder_dropout", 0.0, 0.5),
        "head_dropout": trial.suggest_float("head_dropout", 0.0, 0.5),
        "head_hidden": trial.suggest_categorical("head_hidden", [64, 128, 256]),
    }
    if variant.startswith("fusion"):
        params["modality_dropout"] = trial.suggest_float("modality_dropout", 0.0, 0.5)
        params["aux_weight"] = trial.suggest_float("aux_weight", 0.0, 0.6)
        if variant != "fusion-simple-late":
            params["fusion_lr"] = trial.suggest_float("fusion_lr", 1e-4, 1e-2, log=True)
    return params


def suggest_tfidf(trial: optuna.Trial) -> dict:
    return {
        "max_features": trial.suggest_categorical("max_features", [2000, 5000, 10000, 20000]),
        "ngram_max": trial.suggest_int("ngram_max", 1, 2),
        "min_df": trial.suggest_int("min_df", 1, 5),
        "sublinear_tf": trial.suggest_categorical("sublinear_tf", [True, False]),
        "C": trial.suggest_float("C", 0.03, 30.0, log=True),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/params.yaml")
    parser.add_argument("--trials", type=int, default=None)
    args = parser.parse_args(argv)
    config = common.load_config(args.config)
    settings = config["task5"]["optimization"]
    budget = args.trials or settings["trials_per_model"]
    seed = settings["training_seed"]
    out = common.output_dir(config)
    records, labels, _ = common.records_for(config)
    validation = common.labels_of(records["validation"])
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(settings["experiment"])
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    best, summary = {}, {}

    for variant in (*common.NEURAL, common.TFIDF):
        def objective(trial, variant=variant):
            with mlflow.start_run(run_name=f"{variant}-trial{trial.number}", nested=True):
                if variant == common.TFIDF:
                    params = suggest_tfidf(trial)
                    predicted = common.fit_tfidf(config, params).predict(common.texts_of(config, "validation"))
                    score = stats.macro_f1(validation, predicted, len(labels))
                else:
                    params = suggest_neural(trial, variant)
                    candidate = common.variant_config(config, variant, params)

                    def report(metrics, step):
                        trial.report(metrics["val_macro_f1"], step)
                        if trial.should_prune():
                            raise optuna.TrialPruned()

                    _, history, epoch = runner.fit(candidate, records, len(labels), seed,
                                                   runner.pick_device("cpu"), log=report)
                    score = history[epoch - 1]["val_macro_f1"]
                mlflow.log_params(params)
                mlflow.log_metric("val_macro_f1", score)
                mlflow.set_tag("model_type", variant)
                return score

        study = optuna.create_study(
            study_name=variant, direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=settings["sampler_seed"]),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=8))
        if variant != common.TFIDF:  # the Task 4 configuration is always one of the trials
            start = {"encoder_lr": 1e-3, "head_lr": 1e-3, "weight_decay": 0.01, "batch_size": 32, "dim": 256,
                     "encoder_dropout": 0.2, "head_dropout": 0.3, "head_hidden": 128}
            if variant.startswith("fusion"):
                start.update(modality_dropout=0.1, aux_weight=0.3, fusion_lr=1e-3)
        else:
            start = {"max_features": 5000, "ngram_max": 2, "min_df": 1, "sublinear_tf": False, "C": 1.0}
        study.enqueue_trial(start, skip_if_exists=True)
        with mlflow.start_run(run_name=f"study-{variant}"):
            mlflow.set_tags({"model_type": variant, "task": "task5", "author": config["mlflow"]["author"]})
            study.optimize(objective, n_trials=budget)
            mlflow.log_metric("best_val_macro_f1", study.best_value)
            mlflow.log_params(study.best_params)

        best[variant] = study.best_params
        table = study.trials_dataframe()
        table.to_csv(out / f"trials_{variant}.csv", index=False)
        importance = optuna.importance.get_param_importances(
            study, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=settings["sampler_seed"]))
        summary[variant] = {
            "trials": len(study.trials),
            "pruned": sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials),
            "first_trial_val_macro_f1": study.trials[0].value,
            "best_val_macro_f1": study.best_value,
            "best_trial": study.best_trial.number,
            "importance": {name: float(value) for name, value in importance.items()},
        }
        print(f"{variant}: {study.trials[0].value:.4f} -> {study.best_value:.4f}", flush=True)
        common.write_json(out / "best_params.json", best)
        common.write_json(out / "optimization.json", summary)
    plot(config, summary)


def plot(config: dict, summary: dict) -> None:
    import pandas as pd

    out = common.output_dir(config)
    figure, axes = plt.subplots(2, 3, figsize=(11, 6))
    for axis, variant in zip(axes.flat, summary):
        table = pd.read_csv(out / f"trials_{variant}.csv")
        done = table[table["state"] == "COMPLETE"]
        axis.scatter(done["number"], done["value"], s=12, label="essai terminé")
        axis.plot(done["number"], done["value"].cummax(), color="tab:red", label="meilleur")
        axis.set_title(variant, fontsize=9)
        axis.set_xlabel("essai")
        axis.set_ylabel("macro-F1 val.")
    axes.flat[0].legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(out / "optimization_history.png", dpi=130)
    plt.close(figure)

    figure, axes = plt.subplots(2, 3, figsize=(11, 6))
    for axis, (variant, entry) in zip(axes.flat, summary.items()):
        items = list(entry["importance"].items())[:5]
        axis.barh([name for name, _ in items][::-1], [value for _, value in items][::-1])
        axis.set_title(variant, fontsize=9)
        axis.tick_params(labelsize=7)
    figure.suptitle("Importance des hyperparamètres (fANOVA)")
    figure.tight_layout()
    figure.savefig(out / "hyperparameter_importance.png", dpi=130)
    plt.close(figure)


if __name__ == "__main__":
    main()
