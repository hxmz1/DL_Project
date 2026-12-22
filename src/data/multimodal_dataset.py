"""Dataset reading only the artefacts produced by the pipeline (splits, features)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import Dataset

from src.common.config import PROJECT_ROOT


class MultimodalDataset(Dataset):
    """Each record holds ``id``, ``label`` and one tensor (or None) per modality.

    A 2-D text tensor holds cached views of the same CV (view 0 is the original text,
    the others are augmented). Augmentations are used only when ``augment`` is True.
    """

    def __init__(self, records: list[dict[str, Any]], augment: bool = False, tabular_noise: float = 0.0):
        self.records = records
        self.augment = augment
        self.tabular_noise = tabular_noise
        first = records[0]
        self.modalities = [name for name in ("text", "tabular") if name in first]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        inputs, mask = {}, {}
        for name in self.modalities:
            value = record[name]
            present = record.get(f"has_{name}", value is not None)
            if name == "text" and isinstance(value, torch.Tensor) and value.dim() == 2:
                view = int(torch.randint(len(value), ())) if self.augment else 0
                value = value[view]
            if name == "tabular" and self.augment and self.tabular_noise > 0:
                value = value + self.tabular_noise * torch.randn_like(value)
            inputs[name], mask[name] = value, bool(present)
        return {"inputs": inputs, "mask": mask, "id": record["id"],
                "y": torch.tensor(record["label"], dtype=torch.long)}


def load_split(config: dict[str, Any], split: str) -> pd.DataFrame:
    path = PROJECT_ROOT / config["paths"]["processed"]["splits_dir"] / f"{split}.csv"
    return pd.read_csv(path, encoding="utf-8-sig")


def load_splits(config: dict[str, Any], modalities: list[str]) -> tuple[dict[str, list], list[str], dict]:
    """Records of the three splits, the label list and the train-only feature scaling."""
    frames = {name: load_split(config, name) for name in ("train", "validation", "test")}
    labels = sorted(frames["train"]["Category"].unique())
    index = {label: position for position, label in enumerate(labels)}
    processed = config["paths"]["processed"]
    records: dict[str, list] = {}
    scaling: dict[str, torch.Tensor] = {}

    for split, frame in frames.items():
        rows = [{"id": str(row.ID), "label": index[row.Category]} for row in frame.itertuples()]
        if "text" in modalities:
            cache = torch.load(PROJECT_ROOT / processed["features_dir"] / f"{split}.pt", weights_only=True)
            if cache["ids"] != [row["id"] for row in rows]:
                raise ValueError(f"Text feature cache does not match the {split} split; rerun src.features.")
            for row, value, present in zip(rows, cache["embeddings"], cache["present"]):
                row["text"], row["has_text"] = value.float(), bool(present)
        if "tabular" in modalities:
            table = pd.read_csv(Path(PROJECT_ROOT / processed["tabular_dir"] / f"{split}.csv"))
            table = table.set_index(table["ID"].astype(str)).loc[[row["id"] for row in rows]]
            present = table["has_tabular"].to_numpy(dtype=bool)
            values = torch.tensor(table.drop(columns=["ID", "has_tabular"]).to_numpy(dtype="float32"))
            if split == "train":
                scaling = {"mean": values[present].mean(dim=0), "std": values[present].std(dim=0).clamp(min=1e-6)}
            values = (values - scaling["mean"]) / scaling["std"]
            for row, value, has in zip(rows, values, present):
                row["tabular"], row["has_tabular"] = value, bool(has)
        records[split] = rows
    return records, labels, scaling
