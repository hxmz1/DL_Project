"""Run baseline models for comparison.

Implements:
1. Unimodal Text (DistilBERT)
2. Unimodal TF-IDF + Logistic Regression
3. Simple Late Fusion (average logits)
4. Simple Concat Fusion
5. Retained Fusion (Gated)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from torch.utils.data import DataLoader

from src.common.config import load_config, PROJECT_ROOT
from src.data import MultimodalDataset, get_datasets, create_text_collate
from src.models import MultimodalModel
from src.models.encoders.text_encoder import TextEncoder, TFIDFEncoder
from src.models.fusion import get_fusion_module


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def evaluate_pytorch_model(model, dataloader, device, num_classes):
    """Evaluate a PyTorch model."""
    model.eval()
    all_logits = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            inputs = batch["inputs"]
            masks = batch["mask"]
            labels = batch["y"]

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
            all_logits.append(logits.cpu())
            all_labels.append(labels)

    all_logits = torch.cat(all_logits, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    preds = all_logits.argmax(dim=-1).numpy()
    labels_np = all_labels.numpy()

    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    return {
        "accuracy": accuracy_score(labels_np, preds),
        "macro_f1": f1_score(labels_np, preds, average="macro", zero_division=0),
        "macro_precision": precision_score(labels_np, preds, average="macro", zero_division=0),
        "macro_recall": recall_score(labels_np, preds, average="macro", zero_division=0),
        "weighted_f1": f1_score(labels_np, preds, average="weighted", zero_division=0),
    }


def evaluate_sklearn_model(model, texts, labels):
    """Evaluate a scikit-learn model."""
    preds = model.predict(texts)
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
        "macro_precision": precision_score(labels, preds, average="macro", zero_division=0),
        "macro_recall": recall_score(labels, preds, average="macro", zero_division=0),
        "weighted_f1": f1_score(labels, preds, average="weighted", zero_division=0),
    }


def run_baselines(config_path: str = "configs/params.yaml"):
    """Run all baseline models and the fusion model."""
    config = load_config(config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # MLflow setup
    mlflow_config = config.get("mlflow", {})
    mlflow.set_tracking_uri(mlflow_config.get("tracking_uri", "file:./mlruns"))
    mlflow.set_experiment(mlflow_config.get("experiment_name", "candidate_screening_task4"))

    with mlflow.start_run(run_name="baseline_comparison"):
        # Load datasets
        train_ds, val_ds, test_ds = get_datasets(config)
        num_classes = train_ds.num_classes

        # Get raw texts and labels for sklearn models
        train_texts = [item["text"] for item in train_ds.items]
        train_labels = np.array([item["label"] for item in train_ds.items])
        test_texts = [item["text"] for item in test_ds.items]
        test_labels = np.array([item["label"] for item in test_ds.items])

        # Create tokenizer and collate for PyTorch models
        model_config = config.get("model", {})
        text_encoder_config = model_config.get("encoders", {}).get("text", {})
        tokenizer = TextEncoder(
            model_name=text_encoder_config.get("name", "distilbert-base-uncased"),
            pretrained=False,
        ).get_tokenizer()

        collate_fn = create_text_collate(
            tokenizer,
            max_length=text_encoder_config.get("max_length", 512),
            padding="longest",
        )

        test_loader = DataLoader(
            test_ds,
            batch_size=config.get("training", {}).get("batch_size", 16),
            shuffle=False,
            collate_fn=collate_fn,
        )

        results = {}

        # ===== BASELINE 1: TF-IDF + Logistic Regression =====
        print("\n=== Baseline 1: TF-IDF + Logistic Regression ===")
        tfidf_pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ])
        tfidf_pipeline.fit(train_texts, train_labels)
        tfidf_metrics = evaluate_sklearn_model(tfidf_pipeline, test_texts, test_labels)
        results["tfidf_logistic"] = tfidf_metrics
        print(f"  Accuracy: {tfidf_metrics['accuracy']:.4f}, Macro F1: {tfidf_metrics['macro_f1']:.4f}")

        # ===== BASELINE 2: DistilBERT (Text-only, frozen) =====
        print("\n=== Baseline 2: DistilBERT (frozen) ===")
        config_bert = config.copy()
        config_bert["model"] = config["model"].copy()
        config_bert["model"]["modalities"] = ["text"]
        config_bert["model"]["encoders"] = {"text": {"freeze": True}}
        config_bert["model"]["fusion"] = {"name": "concat", "dim": 256}
        config_bert["model"]["head"] = {"hidden_dims": [256, 128], "dropout": 0.2}

        bert_model = MultimodalModel(config_bert).to(device)
        # Load best model if exists
        best_model_path = PROJECT_ROOT / "models" / "best_model.pt"
        if best_model_path.exists():
            checkpoint = torch.load(best_model_path, map_location=device)
            bert_model.load_state_dict(checkpoint["model_state_dict"])
            print("  Loaded trained DistilBERT model")
        else:
            print("  Using untrained DistilBERT (random weights)")

        bert_metrics = evaluate_pytorch_model(bert_model, test_loader, device, num_classes)
        results["distilbert_frozen"] = bert_metrics
        print(f"  Accuracy: {bert_metrics['accuracy']:.4f}, Macro F1: {bert_metrics['macro_f1']:.4f}")

        # ===== BASELINE 3: Simple Concat Fusion (Text + TF-IDF) =====
        print("\n=== Baseline 3: Simple Concat Fusion (DistilBERT + TF-IDF) ===")
        # This would require a custom dataset that provides both modalities
        # For now, skip as we don't have per-candidate TF-IDF features

        # ===== BASELINE 4: Late Fusion (Text-only for now) =====
        # Same as DistilBERT for single modality

        # ===== RETAINED FUSION: Gated Fusion =====
        print("\n=== Retained Fusion: Gated Fusion (DistilBERT) ===")
        config_fusion = config.copy()
        config_fusion["model"] = config["model"].copy()
        config_fusion["model"]["fusion"] = {"name": "gated", "dim": 256, "dropout": 0.1}

        fusion_model = MultimodalModel(config_fusion).to(device)
        if best_model_path.exists():
            checkpoint = torch.load(best_model_path, map_location=device)
            fusion_model.load_state_dict(checkpoint["model_state_dict"])
            print("  Loaded trained fusion model")
        else:
            print("  Using untrained fusion model (random weights)")

        fusion_metrics = evaluate_pytorch_model(fusion_model, test_loader, device, num_classes)
        results["gated_fusion"] = fusion_metrics
        print(f"  Accuracy: {fusion_metrics['accuracy']:.4f}, Macro F1: {fusion_metrics['macro_f1']:.4f}")

        # Log results to MLflow
        for model_name, metrics in results.items():
            for metric_name, value in metrics.items():
                mlflow.log_metric(f"{model_name}_{metric_name}", value)

        # Log comparison table
        comparison = []
        for model_name, metrics in results.items():
            row = {"model": model_name}
            row.update(metrics)
            comparison.append(row)

        comparison_path = PROJECT_ROOT / "reports" / "baseline_comparison.json"
        comparison_path.parent.mkdir(exist_ok=True)
        with open(comparison_path, "w") as f:
            json.dump(comparison, f, indent=2)

        mlflow.log_artifact(str(comparison_path))

        # Print comparison table
        print("\n" + "=" * 80)
        print("BASELINE COMPARISON")
        print("=" * 80)
        print(f"{'Model':<25} {'Accuracy':>10} {'Macro F1':>10} {'Macro Prec':>10} {'Macro Rec':>10} {'Weighted F1':>10}")
        print("-" * 80)
        for model_name, metrics in results.items():
            print(f"{model_name:<25} {metrics['accuracy']:>10.4f} {metrics['macro_f1']:>10.4f} {metrics['macro_precision']:>10.4f} {metrics['macro_recall']:>10.4f} {metrics['weighted_f1']:>10.4f}")

        return results


if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else "configs/params.yaml"
    run_baselines(config_path)