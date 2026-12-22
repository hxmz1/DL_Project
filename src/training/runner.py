"""Train and evaluate one experiment (one configuration, one seed), tracked in MLflow."""

from __future__ import annotations

import copy
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import psutil
import torch
import yaml
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from src.common.config import PROJECT_ROOT
from src.data import MultimodalDataset, collate_batch
from src.models import MultimodalModel
from src.training.engine import (
    EarlyStopping,
    class_weights,
    classification_metrics,
    file_hash,
    git_commit,
    set_seed,
)


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def with_overrides(config: dict[str, Any], overrides: dict[str, Any] | None) -> dict[str, Any]:
    result = copy.deepcopy(config)
    for key, value in (overrides or {}).items():
        target = result
        *parents, leaf = key.split(".")
        for parent in parents:
            target = target[parent]
        target[leaf] = value
    return result


def input_dims(records: dict[str, list], modalities: list[str]) -> dict[str, int]:
    first = records["train"][0]
    return {name: first[name].shape[-1] for name in modalities}


def make_loader(records, config, train: bool, seed: int = 0, batch_size: int | None = None) -> DataLoader:
    training = config["training"]
    dataset = MultimodalDataset(records, augment=train and config["augmentations"]["enabled"],
                                tabular_noise=config["augmentations"].get("tabular_noise", 0.0))
    return DataLoader(dataset, batch_size=batch_size or training["batch_size"], shuffle=train,
                      collate_fn=collate_batch, num_workers=training.get("num_workers", 0),
                      generator=torch.Generator().manual_seed(seed))


def _to(batch: dict, device: torch.device) -> tuple[dict, dict, torch.Tensor]:
    inputs = {name: ({key: item.to(device) for key, item in value.items()} if isinstance(value, dict)
                     else value.to(device)) for name, value in batch["inputs"].items()}
    masks = {name: value.to(device) for name, value in batch["mask"].items()}
    return inputs, masks, batch["y"].to(device)


@torch.no_grad()
def predict(model, records, config, device, masked: str | None = None) -> dict[str, Any]:
    """Loss and predictions; ``masked`` hides one modality to measure the dependence on it."""
    model.eval()
    logits, labels, gates = [], [], []
    for batch in make_loader(records, config, train=False, batch_size=64):
        inputs, masks, target = _to(batch, device)
        if masked:
            masks[masked] = torch.zeros_like(masks[masked])
        logits.append(model(inputs, masks).cpu())
        labels.append(target.cpu())
        if getattr(model, "fusion_name", "") == "gated":
            gates.append(model.fusion.last_gate.mean(dim=1).cpu())
    logits, labels = torch.cat(logits), torch.cat(labels)
    result = {"labels": labels.numpy(), "predictions": logits.argmax(dim=1).numpy(),
              "loss": float(torch.nn.functional.cross_entropy(logits, labels))}
    if gates:
        result["mean_text_gate"] = float(torch.cat(gates).mean())
    return result


def evaluate(model, records, config, device, num_classes, masked: str | None = None) -> dict[str, float]:
    output = predict(model, records, config, device, masked)
    metrics = classification_metrics(output["labels"], output["predictions"], num_classes)
    metrics["loss"] = output["loss"]
    if "mean_text_gate" in output:
        metrics["mean_text_gate"] = output["mean_text_gate"]
    return metrics


def fit(config: dict, records: dict, num_classes: int, seed: int, device: torch.device, log=None):
    """Train with early stopping on the validation set; return the best model and its history."""
    set_seed(seed)
    training = config["training"]
    model = MultimodalModel(config, input_dims(records, config["model"]["modalities"]), num_classes).to(device)

    backbone, encoders, fusion, head = [], [], [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if ".backbone." in name:
            backbone.append(parameter)
        elif name.startswith("encoders."):
            encoders.append(parameter)
        elif name.startswith("fusion."):
            fusion.append(parameter)
        else:
            head.append(parameter)
    groups = [{"params": params, "lr": float(training[key])} for params, key in
              ((backbone, "backbone_lr"), (encoders, "encoder_lr"), (fusion, "fusion_lr"), (head, "head_lr")) if params]
    optimizer = torch.optim.AdamW(groups, weight_decay=float(training["weight_decay"]))

    loader = make_loader(records["train"], config, train=True, seed=seed)
    steps = len(loader) * int(training["epochs"])
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(steps * training["warmup_ratio"]), steps)
    weights = None
    if config["model"].get("class_weights"):
        labels = torch.tensor([record["label"] for record in records["train"]])
        weights = class_weights(labels, num_classes).to(device)
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    aux_weight = float(config["model"].get("auxiliary_loss_weight", 0.0))
    use_amp = bool(training.get("mixed_precision")) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    stopper = EarlyStopping(training["early_stopping_metric"], training["early_stopping_mode"],
                            int(training["early_stopping_patience"]))
    history, best_state = [], None
    process = psutil.Process()
    for epoch in range(int(training["epochs"])):
        started = time.time()
        model.train()
        total, predictions, targets = 0.0, [], []
        for batch in loader:
            inputs, masks, target = _to(batch, device)
            with torch.autocast(device.type, enabled=use_amp):
                logits, auxiliary = model(inputs, masks, return_auxiliary=True)
                loss = criterion(logits, target)
                if aux_weight and auxiliary:
                    loss = loss + aux_weight * sum(criterion(item, target) for item in auxiliary.values()) / len(auxiliary)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(training["max_grad_norm"]))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item() * len(target)
            predictions += logits.argmax(dim=1).tolist()
            targets += target.tolist()
        seconds = time.time() - started
        validation = evaluate(model, records["validation"], config, device, num_classes)
        train_metrics = classification_metrics(targets, predictions, num_classes)
        row = {"epoch": epoch + 1, "train_loss": total / len(targets), "train_macro_f1": train_metrics["macro_f1"],
               "epoch_seconds": seconds, "memory_mb": process.memory_info().rss / 2**20,
               **{f"val_{key}": value for key, value in validation.items()}}
        history.append(row)
        if log:
            log({key: value for key, value in row.items() if key != "epoch"}, epoch + 1)
        if stopper.update(validation, epoch):
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if stopper.should_stop:
            break
    model.load_state_dict(best_state)
    return model, history, stopper.best_epoch + 1


def parameter_counts(model, config) -> dict[str, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    # A frozen backbone lives in the feature cache; it still counts in the deployed model.
    if "text" in config["model"]["modalities"] and not config["model"]["encoders"]["text"].get("unfreeze_last_n"):
        total += 66_362_880  # distilbert-base-uncased
    return {"trainable_params": trainable, "total_params": total}


def plot_history(history: list[dict], path: Path, title: str) -> None:
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for axis, keys, label in ((axes[0], ("train_loss", "val_loss"), "loss"),
                              (axes[1], ("train_macro_f1", "val_macro_f1"), "macro-F1")):
        for key in keys:
            axis.plot(epochs, [row[key] for row in history], label=key)
        axis.set_xlabel("epoch")
        axis.set_title(f"{title} - {label}")
        axis.legend()
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def plot_confusion(labels, predictions, names: list[str], path: Path, title: str) -> None:
    matrix = confusion_matrix(labels, predictions, labels=range(len(names)))
    figure, axis = plt.subplots(figsize=(10, 9))
    axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
    axis.set_yticks(range(len(names)), names, fontsize=7)
    for row in range(len(names)):
        for column in range(len(names)):
            if matrix[row, column]:
                axis.text(column, row, matrix[row, column], ha="center", va="center", fontsize=6,
                          color="white" if matrix[row, column] > matrix.max() / 2 else "black")
    axis.set_xlabel("predicted")
    axis.set_ylabel("true")
    axis.set_title(title)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def per_class(labels, predictions, names: list[str]) -> dict:
    report = classification_report(labels, predictions, labels=range(len(names)), target_names=names,
                                   output_dict=True, zero_division=0)
    return {name: {key: round(float(value), 4) for key, value in report[name].items()} for name in names}


def data_version(config: dict) -> dict[str, str]:
    processed = config["paths"]["processed"]
    files = [PROJECT_ROOT / processed[key] / f"{split}.{suffix}"
             for key, suffix in (("splits_dir", "csv"), ("tabular_dir", "csv"), ("features_dir", "pt"))
             for split in ("train", "validation", "test")]
    return {"data_hash": file_hash(*files), "dvc_lock_hash": file_hash(PROJECT_ROOT / "dvc.lock")}


def start_mlflow(config: dict, run_name: str, model_type: str, seed: int) -> None:
    settings = config["mlflow"]
    mlflow.set_tracking_uri(settings["tracking_uri"])
    mlflow.set_experiment(settings["experiment_name"])
    mlflow.start_run(run_name=run_name)
    mlflow.set_tags({"model_type": model_type, "author": settings.get("author", "unknown"), "task": "task4",
                     "git_commit": git_commit(PROJECT_ROOT), **data_version(config)})
    mlflow.log_params({f"model.{key}": json.dumps(value) for key, value in config["model"].items()})
    mlflow.log_params({f"training.{key}": value for key, value in config["training"].items()})
    mlflow.log_params({"seed": seed, "augmentations": json.dumps(config["augmentations"])})


def log_config_artifact(config: dict) -> None:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "config.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        mlflow.log_artifact(str(path))


def save_checkpoint(path: Path, model, config, labels, scaling, records, seed, best_epoch) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "config": {"model": config["model"]},
                "labels": labels, "scaling": scaling, "seed": seed, "best_epoch": best_epoch,
                "input_dims": input_dims(records, config["model"]["modalities"])}, path)
