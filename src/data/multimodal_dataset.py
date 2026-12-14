"""Multimodal Dataset for Candidate Screening.

Provides a Dataset class that returns samples with modality inputs, presence masks, and labels.
Designed to work with the Task 3 pipeline outputs (data/processed/splits/).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

import pandas as pd
import torch
from torch.utils.data import Dataset


class MultimodalDataset(Dataset):
    """Dataset for multimodal candidate screening.

    Returns dict with:
    - 'inputs': dict of modality_name -> tensor (or None if missing)
    - 'mask': dict of modality_name -> bool (True if modality present)
    - 'y': label tensor (int)
    - 'id': candidate ID (str)
    """

    def __init__(
        self,
        split_csv: str | Path,
        config: dict[str, Any],
        split: str,
        transforms: Optional[dict[str, Callable]] = None,
    ):
        """
        Args:
            split_csv: Path to train/validation/test CSV from Task 3 pipeline.
            config: Full config dict from params.yaml (with 'model', 'data' keys).
            split: 'train' | 'validation' | 'test' — used for logging/transforms.
            transforms: Optional dict of modality_name -> transform callable.
        """
        self.split = split
        self.config = config
        self.modalities = config.get("model", {}).get("modalities", ["text"])
        self.transforms = transforms or {}

        # Load split data
        df = pd.read_csv(split_csv, encoding="utf-8-sig")
        self.df = df.reset_index(drop=True)

        # Label encoding
        self.label_to_idx = {label: i for i, label in enumerate(sorted(df["Category"].unique()))}
        self.idx_to_label = {i: label for label, i in self.label_to_idx.items()}
        self.num_classes = len(self.label_to_idx)

        # Build item list for fast __getitem__
        self.items = []
        for _, row in self.df.iterrows():
            item = {
                "id": str(row["ID"]),
                "text": row["Resume_str"] if pd.notna(row["Resume_str"]) else "",
                "label": self.label_to_idx[row["Category"]],
            }
            self.items.append(item)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.items[idx]

        inputs = {}
        mask = {}

        # Text modality (always present in our data)
        if "text" in self.modalities:
            text = item["text"]
            if text is None or (isinstance(text, float) and pd.isna(text)):
                text = ""
            # Apply text transform if provided
            if "text" in self.transforms:
                text = self.transforms["text"](text)
            inputs["text"] = text
            mask["text"] = True  # We always have text (empty string if missing)

        # Placeholder for future structured modality (O*NET retrieval, etc.)
        # For now, mark as missing
        if "structured" in self.modalities:
            inputs["structured"] = None
            mask["structured"] = False

        return {
            "inputs": inputs,
            "mask": mask,
            "y": torch.tensor(item["label"], dtype=torch.long),
            "id": item["id"],
        }

    def get_class_weights(self) -> torch.Tensor:
        """Compute class weights for imbalanced dataset (inverse frequency)."""
        labels = [item["label"] for item in self.items]
        class_counts = torch.bincount(torch.tensor(labels), minlength=self.num_classes)
        weights = 1.0 / class_counts.float()
        weights[class_counts == 0] = 0.0
        return weights / weights.sum() * self.num_classes


def load_index(split_csv: str | Path, split: str) -> list[dict]:
    """Load items from split CSV for direct dataset construction.

    Returns list of dicts with keys: id, text, label.
    """
    df = pd.read_csv(split_csv, encoding="utf-8-sig")
    label_to_idx = {label: i for i, label in enumerate(sorted(df["Category"].unique()))}
    items = []
    for _, row in df.iterrows():
        items.append({
            "id": str(row["ID"]),
            "text": row["Resume_str"] if pd.notna(row["Resume_str"]) else "",
            "label": label_to_idx[row["Category"]],
        })
    return items


def get_datasets(
    config: dict[str, Any],
    transforms: Optional[dict[str, Callable]] = None,
) -> tuple[MultimodalDataset, MultimodalDataset, MultimodalDataset]:
    """Convenience function to load train/val/test datasets.

    Args:
        config: Full config from params.yaml.
        transforms: Dict of modality -> transform (applied in __getitem__).

    Returns:
        (train_dataset, val_dataset, test_dataset)
    """
    processed_dir = Path(config["paths"]["processed"]["root"])
    splits_dir = processed_dir / "splits"

    train_ds = MultimodalDataset(
        splits_dir / "train.csv", config, "train", transforms
    )
    val_ds = MultimodalDataset(
        splits_dir / "validation.csv", config, "validation", transforms
    )
    test_ds = MultimodalDataset(
        splits_dir / "test.csv", config, "test", transforms
    )

    return train_ds, val_ds, test_ds