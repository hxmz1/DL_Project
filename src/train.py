"""Training script for multimodal models with MLflow tracking.

Integrates with the Task 3 DataOps pipeline and MLflow for experiment tracking.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Optional

import mlflow
import mlflow.pytorch
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from src.common.config import load_config, PROJECT_ROOT
from src.data import MultimodalDataset, get_datasets, create_text_collate, get_training_augmentations
from src.models import MultimodalModel
from src.models.encoders.text_encoder import TextEncoder


def set_seed(seed: int = 42):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device() -> torch.device:
    """Get the best available device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def create_optimizer(model: MultimodalModel, config: dict[str, Any]) -> optim.Optimizer:
    """Create optimizer with differential learning rates.

    Args:
        model: MultimodalModel instance.
        config: Training configuration.

    Returns:
        Configured optimizer.
    """
    training_config = config.get("training", {})
    optimizer_config = config.get("optimizer", {})

    base_lr = float(training_config.get("learning_rate", 2e-5))
    encoder_lr = float(training_config.get("encoder_lr", 1e-5))
    fusion_lr = float(training_config.get("fusion_lr", 1e-4))
    head_lr = float(training_config.get("head_lr", 1e-3))
    weight_decay = float(training_config.get("weight_decay", 0.01))

    # Parameter groups with different learning rates
    param_groups = [
        {
            "params": model.get_encoder_parameters(),
            "lr": encoder_lr,
            "weight_decay": weight_decay,
        },
        {
            "params": model.get_fusion_parameters(),
            "lr": fusion_lr,
            "weight_decay": weight_decay,
        },
        {
            "params": model.get_head_parameters(),
            "lr": head_lr,
            "weight_decay": weight_decay,
        },
    ]

    optimizer_name = optimizer_config.get("name", "adamw").lower()
    betas = optimizer_config.get("betas", [0.9, 0.999])
    eps = optimizer_config.get("eps", 1e-8)

    if optimizer_name == "adamw":
        optimizer = optim.AdamW(param_groups, betas=betas, eps=eps)
    elif optimizer_name == "adam":
        optimizer = optim.Adam(param_groups, betas=betas, eps=eps)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    return optimizer


def create_scheduler(optimizer: optim.Optimizer, config: dict[str, Any], num_training_steps: int):
    """Create learning rate scheduler."""
    scheduler_config = config.get("scheduler", {})
    scheduler_name = scheduler_config.get("name", "cosine")

    training_config = config.get("training", {})
    warmup_ratio = training_config.get("warmup_ratio", 0.1)

    num_warmup_steps = int(num_training_steps * warmup_ratio)
    config_warmup = scheduler_config.get("num_warmup_steps")
    if config_warmup is not None and config_warmup != "auto":
        num_warmup_steps = int(config_warmup)

    if scheduler_name == "cosine":
        # Use CosineAnnealingLR which works with multiple param groups
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_training_steps)
    elif scheduler_name == "cosine_with_warmup":
        # Custom scheduler with warmup + cosine annealing
        class WarmupCosineScheduler:
            def __init__(self, optimizer, warmup_steps, total_steps):
                self.optimizer = optimizer
                self.warmup_steps = warmup_steps
                self.total_steps = total_steps
                self.step_count = 0
                self.base_lrs = [group['lr'] for group in optimizer.param_groups]

            def step(self):
                self.step_count += 1
                if self.step_count <= self.warmup_steps:
                    # Linear warmup
                    lr_mult = float(self.step_count) / float(max(1, self.warmup_steps))
                else:
                    # Cosine annealing
                    progress = float(self.step_count - self.warmup_steps) / float(max(1, self.total_steps - self.warmup_steps))
                    lr_mult = max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

                for i, group in enumerate(self.optimizer.param_groups):
                    group['lr'] = self.base_lrs[i] * lr_mult

            def state_dict(self):
                return {'step_count': self.step_count, 'base_lrs': self.base_lrs}

            def load_state_dict(self, state_dict):
                self.step_count = state_dict['step_count']
                self.base_lrs = state_dict['base_lrs']

        scheduler = WarmupCosineScheduler(optimizer, num_warmup_steps, num_training_steps)
    elif scheduler_name == "step":
        step_size = scheduler_config.get("step_size", num_training_steps // 3)
        gamma = scheduler_config.get("gamma", 0.1)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    else:
        raise ValueError(f"Unknown scheduler: {scheduler_name}")

    return scheduler


def compute_metrics(logits: torch.Tensor, labels: torch.Tensor, num_classes: int) -> dict[str, float]:
    """Compute classification metrics."""
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    preds = logits.argmax(dim=-1).detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy()

    metrics = {
        "accuracy": accuracy_score(labels_np, preds),
        "macro_f1": f1_score(labels_np, preds, average="macro", zero_division=0),
        "macro_precision": precision_score(labels_np, preds, average="macro", zero_division=0),
        "macro_recall": recall_score(labels_np, preds, average="macro", zero_division=0),
        "weighted_f1": f1_score(labels_np, preds, average="weighted", zero_division=0),
    }

    # Per-class metrics
    per_class_f1 = f1_score(labels_np, preds, average=None, zero_division=0)
    for i, f1 in enumerate(per_class_f1):
        metrics[f"class_{i}_f1"] = float(f1)

    return metrics


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    scheduler,
    device: torch.device,
    config: dict[str, Any],
    epoch: int,
    mlflow_client=None,
) -> dict[str, float]:
    """Train for one epoch."""
    model.train()

    training_config = config.get("training", {})
    max_grad_norm = training_config.get("max_grad_norm", 1.0)
    mixed_precision = training_config.get("mixed_precision", True)
    grad_accum_steps = training_config.get("gradient_accumulation_steps", 1)
    logging_steps = training_config.get("logging_steps", 50)

    scaler = torch.cuda.amp.GradScaler(enabled=mixed_precision)

    total_loss = 0.0
    num_batches = 0

    criterion = nn.CrossEntropyLoss()

    for step, batch in enumerate(dataloader):
        # Move to device
        inputs = batch["inputs"]
        masks = batch["mask"]
        labels = batch["y"].to(device)

        # Move inputs to device
        for modality in inputs:
            if isinstance(inputs[modality], dict):
                # Tokenized text
                for k, v in inputs[modality].items():
                    inputs[modality][k] = v.to(device)
            elif isinstance(inputs[modality], torch.Tensor):
                inputs[modality] = inputs[modality].to(device)

        if masks:
            for modality in masks:
                masks[modality] = masks[modality].to(device)

        # Forward pass with mixed precision
        with torch.cuda.amp.autocast(enabled=mixed_precision):
            logits = model(inputs, masks=masks)
            loss = criterion(logits, labels)
            loss = loss / grad_accum_steps

        # Backward pass
        scaler.scale(loss).backward()

        if (step + 1) % grad_accum_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            if scheduler:
                scheduler.step()

        total_loss += loss.item() * grad_accum_steps
        num_batches += 1

        # Logging
        if step % logging_steps == 0 and mlflow_client:
            mlflow_client.log_metric("train_loss_step", loss.item() * grad_accum_steps, step=epoch * len(dataloader) + step)

    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    return {"train_loss": avg_loss}


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    config: dict[str, Any],
    num_classes: int,
) -> dict[str, float]:
    """Evaluate model on validation/test set."""
    model.eval()

    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    all_logits = []
    all_labels = []

    for batch in dataloader:
        inputs = batch["inputs"]
        masks = batch["mask"]
        labels = batch["y"].to(device)

        for modality in inputs:
            if isinstance(inputs[modality], dict):
                for k, v in inputs[modality].items():
                    inputs[modality][k] = v.to(device)
            elif isinstance(inputs[modality], torch.Tensor):
                inputs[modality] = inputs[modality].to(device)

        if masks:
            for modality in masks:
                masks[modality] = masks[modality].to(device)

        logits = model(inputs, masks=masks)
        loss = criterion(logits, labels)

        total_loss += loss.item()
        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())

    all_logits = torch.cat(all_logits, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    metrics = compute_metrics(all_logits, all_labels, num_classes)
    metrics["loss"] = total_loss / len(dataloader)

    return metrics


def save_checkpoint(model: nn.Module, optimizer, scheduler, epoch: int, metrics: dict, path: Path):
    """Save training checkpoint."""
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "metrics": metrics,
    }
    torch.save(checkpoint, path)


def main(config_path: str = "configs/params.yaml"):
    """Main training function."""
    # Load config
    config = load_config(config_path)
    set_seed(config["project"]["random_seed"])

    device = get_device()
    print(f"Using device: {device}")

    # MLflow setup (with error handling)
    mlflow_config = config.get("mlflow", {})
    mlflow_active = False
    try:
        mlflow.set_tracking_uri(mlflow_config.get("tracking_uri", "file:./mlruns"))
        mlflow.set_experiment(mlflow_config.get("experiment_name", "candidate_screening_task4"))
        mlflow.start_run(run_name=mlflow_config.get("run_name", "task4_training"))
        mlflow_active = True
        # Log parameters (avoid nested dicts that cause conflicts)
        mlflow.log_params({
            "model": str(config.get("model", {})),
            "training": str(config.get("training", {})),
            "optimizer_name": config.get("optimizer", {}).get("name", "adamw"),
            "scheduler_name": config.get("scheduler", {}).get("name", "cosine"),
            "seed": config["project"]["random_seed"],
        })
        # Tags
        tags = mlflow_config.get("tags", {})
        for k, v in tags.items():
            mlflow.set_tag(k, v)
    except Exception as e:
        print(f"MLflow setup failed: {e}. Continuing without MLflow.")
        mlflow_active = False

    # Load datasets
    print("Loading datasets...")
    train_ds, val_ds, test_ds = get_datasets(config)
    num_classes = train_ds.num_classes
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
    print(f"Classes: {num_classes}")

    # Create tokenizer for text encoder
    model_config = config.get("model", {})
    text_encoder_config = model_config.get("encoders", {}).get("text", {})
    tokenizer = TextEncoder(
        model_name=text_encoder_config.get("name", "distilbert-base-uncased"),
        pretrained=False,  # Don't load model, just tokenizer
    ).get_tokenizer()

    # Create collate function
    collate_fn = create_text_collate(
        tokenizer,
        max_length=text_encoder_config.get("max_length", 512),
        padding="longest",
    )

    # Data loaders
    training_config = config.get("training", {})
    batch_size = training_config.get("batch_size", 16)
    num_workers = training_config.get("num_workers", 0)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=training_config.get("pin_memory", True),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=training_config.get("pin_memory", True),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=training_config.get("pin_memory", True),
    )

    # Create model
    print("Creating model...")
    model = MultimodalModel(config).to(device)

    # Log model summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if mlflow_active:
        mlflow.log_param("total_params", total_params)
        mlflow.log_param("trainable_params", trainable_params)

    print(f"Total params: {total_params:,}")
    print(f"Trainable params: {trainable_params:,}")

    # Optimizer and scheduler
    optimizer = create_optimizer(model, config)
    num_training_steps = len(train_loader) * training_config.get("epochs", 20)
    scheduler = create_scheduler(optimizer, config, num_training_steps)

    # Log optimizer/scheduler config
    if mlflow_active:
        mlflow.log_params({
            "optimizer_name": config.get("optimizer", {}).get("name", "adamw"),
            "scheduler_name": config.get("scheduler", {}).get("name", "cosine"),
            "epochs": training_config.get("epochs", 20),
            "batch_size": batch_size,
            "learning_rate": training_config.get("learning_rate", 2e-5),
        })

    # Training loop
    epochs = training_config.get("epochs", 20)
    early_stopping_patience = training_config.get("early_stopping_patience", 5)
    early_stopping_metric = training_config.get("early_stopping_metric", "val_macro_f1")
    early_stopping_mode = training_config.get("early_stopping_mode", "max")

    best_metric = -float("inf") if early_stopping_mode == "max" else float("inf")
    patience_counter = 0

    # Model saving
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(exist_ok=True)

    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")

        # Train
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, scheduler, device, config, epoch, mlflow if mlflow_active else None
        )

        # Evaluate on validation
        val_metrics = evaluate(model, val_loader, device, config, num_classes)

        # Log metrics
        if mlflow_active:
            for k, v in train_metrics.items():
                mlflow.log_metric(f"train_{k}", v, step=epoch)
            for k, v in val_metrics.items():
                mlflow.log_metric(f"val_{k}", v, step=epoch)

        print(f"Train Loss: {train_metrics.get('train_loss', 0):.4f}")
        print(f"Val Loss: {val_metrics.get('loss', 0):.4f}, Val Macro F1: {val_metrics.get('macro_f1', 0):.4f}")

        # Check early stopping
        current_metric = val_metrics.get(early_stopping_metric, 0)
        improved = (
            current_metric > best_metric if early_stopping_mode == "max"
            else current_metric < best_metric
        )

        if improved:
            best_metric = current_metric
            patience_counter = 0
            # Save best model
            best_model_path = models_dir / "best_model.pt"
            save_checkpoint(model, optimizer, scheduler, epoch, val_metrics, best_model_path)
            if mlflow_active:
                mlflow.log_artifact(str(best_model_path))
            print(f"  -> New best {early_stopping_metric}: {best_metric:.4f}")
        else:
            patience_counter += 1
            print(f"  -> No improvement ({patience_counter}/{early_stopping_patience})")

        if patience_counter >= early_stopping_patience:
            print(f"Early stopping triggered after {epoch + 1} epochs")
            break

    # Load best model for final evaluation
    best_model_path = models_dir / "best_model.pt"
    if best_model_path.exists():
        checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])

    # Final evaluation on test set
    print("\nFinal evaluation on test set...")
    test_metrics = evaluate(model, test_loader, device, config, num_classes)

    if mlflow_active:
        for k, v in test_metrics.items():
            mlflow.log_metric(f"test_{k}", v)

    print(f"Test Loss: {test_metrics.get('loss', 0):.4f}")
    print(f"Test Accuracy: {test_metrics.get('accuracy', 0):.4f}")
    print(f"Test Macro F1: {test_metrics.get('macro_f1', 0):.4f}")

    # Save final model
    final_model_path = models_dir / "final_model.pt"
    torch.save(model.state_dict(), final_model_path)
    if mlflow_active:
        mlflow.log_artifact(str(final_model_path))
        mlflow.pytorch.log_model(model, "model")

    # Save config
    config_path = PROJECT_ROOT / "reports" / "training_config.json"
    config_path.parent.mkdir(exist_ok=True)
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2, default=str)
    if mlflow_active:
        mlflow.log_artifact(str(config_path))
        mlflow.end_run()

    print("\nTraining completed!")
    return test_metrics


if __name__ == "__main__":
    import sys
    config_path = sys.argv[1] if len(sys.argv) > 1 else "configs/params.yaml"
    main(config_path)