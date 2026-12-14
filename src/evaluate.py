"""Evaluation script for trained models.

Loads a trained model and evaluates on test set with detailed metrics.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Optional

import mlflow
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)

from src.common.config import load_config, PROJECT_ROOT
from src.data import MultimodalDataset, get_datasets, create_text_collate
from src.models import MultimodalModel
from src.models.encoders.text_encoder import TextEncoder


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    num_classes: int,
) -> dict[str, Any]:
    """Evaluate model and return comprehensive metrics."""
    model.eval()

    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    all_logits = []
    all_labels = []
    all_ids = []

    with torch.no_grad():
        for batch in dataloader:
            inputs = batch["inputs"]
            masks = batch["mask"]
            labels = batch["y"].to(device)
            ids = batch["id"]

            # Move to device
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
            loss = nn.CrossEntropyLoss()(logits, labels)

            total_loss += loss.item()
            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())
            all_ids.extend(ids)

    all_logits = torch.cat(all_logits, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    preds = all_logits.argmax(dim=-1).numpy()
    labels_np = all_labels.numpy()

    # Compute metrics
    metrics = {
        "loss": total_loss / len(dataloader),
        "accuracy": accuracy_score(labels_np, preds),
        "macro_f1": f1_score(labels_np, preds, average="macro", zero_division=0),
        "macro_precision": precision_score(labels_np, preds, average="macro", zero_division=0),
        "macro_recall": recall_score(labels_np, preds, average="macro", zero_division=0),
        "weighted_f1": f1_score(labels_np, preds, average="weighted", zero_division=0),
    }

    # Per-class metrics
    per_class_f1 = f1_score(labels_np, preds, average=None, zero_division=0)
    per_class_precision = precision_score(labels_np, preds, average=None, zero_division=0)
    per_class_recall = recall_score(labels_np, preds, average=None, zero_division=0)

    metrics["per_class_f1"] = per_class_f1.tolist()
    metrics["per_class_precision"] = per_class_precision.tolist()
    metrics["per_class_recall"] = per_class_recall.tolist()

    # Confusion matrix
    cm = confusion_matrix(labels_np, preds)
    metrics["confusion_matrix"] = cm.tolist()

    # Classification report
    report = classification_report(labels_np, preds, output_dict=True, zero_division=0)
    metrics["classification_report"] = report

    return metrics


def main(
    model_path: str,
    config_path: str = "configs/params.yaml",
    split: str = "test",
    mlflow_uri: Optional[str] = None,
):
    """Main evaluation function."""
    config = load_config(config_path)
    device = get_device()
    print(f"Using device: {device}")

    # MLflow setup
    if mlflow_uri:
        mlflow.set_tracking_uri(mlflow_uri)

    # Load test dataset
    train_ds, val_ds, test_ds = get_datasets(config)
    num_classes = test_ds.num_classes

    # Use specified split
    if split == "test":
        eval_ds = test_ds
    elif split == "validation":
        eval_ds = val_ds
    else:
        eval_ds = train_ds

    print(f"Evaluating on {split} split: {len(eval_ds)} samples")

    # Create tokenizer and collate
    model_config = config.get("model", {})
    text_encoder_config = model_config.get("encoders", {}).get("text", {})
    tokenizer = TextEncoder(
        model_name=text_encoder_config.get("name", "distilbert-base-uncased"),
        pretrained=False,
    ).get_tokenizer()

    from src.data import create_text_collate
    collate_fn = create_text_collate(
        tokenizer,
        max_length=text_encoder_config.get("max_length", 512),
        padding="longest",
    )

    eval_loader = DataLoader(
        eval_ds,
        batch_size=config.get("training", {}).get("batch_size", 16),
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=config.get("training", {}).get("num_workers", 0),
    )

    # Create model and load weights
    model = MultimodalModel(config).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.eval()

    # Evaluate
    print(f"Evaluating model from {model_path}...")
    metrics = evaluate_model(model, eval_loader, device, num_classes)

    # Print results
    print("\n" + "=" * 50)
    print(f"EVALUATION RESULTS ({split} split)")
    print("=" * 50)
    print(f"Loss: {metrics['loss']:.4f}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    print(f"Macro Precision: {metrics['macro_precision']:.4f}")
    print(f"Macro Recall: {metrics['macro_recall']:.4f}")
    print(f"Weighted F1: {metrics['weighted_f1']:.4f}")
    print(f"\nPer-class F1:")
    for i, f1 in enumerate(metrics["per_class_f1"]):
        class_name = test_ds.idx_to_label.get(i, f"class_{i}")
        print(f"  {class_name}: {f1:.4f}")

    # Save metrics
    output_dir = PROJECT_ROOT / "reports" / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir / f"metrics_{split}.json"
    with open(metrics_path, "w") as f:
        # Convert numpy types to Python types for JSON
        serializable = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in metrics.items()}
        json.dump(serializable, f, indent=2)

    print(f"\nMetrics saved to: {metrics_path}")

    # Print confusion matrix
    print("\nConfusion Matrix:")
    cm = np.array(metrics["confusion_matrix"])
    print(cm)

    return metrics


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m src.evaluate <model_path> [config_path] [split] [mlflow_uri]")
        sys.exit(1)

    model_path = sys.argv[1]
    config_path = sys.argv[2] if len(sys.argv) > 2 else "configs/params.yaml"
    split = sys.argv[3] if len(sys.argv) > 3 else "test"
    mlflow_uri = sys.argv[4] if len(sys.argv) > 4 else None

    main(model_path, config_path, split, mlflow_uri)