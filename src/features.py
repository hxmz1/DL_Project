"""Feature extraction and embedding caching.

Optional DVC stage to pre-compute and cache embeddings from frozen encoders,
accelerating subsequent training runs.
"""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.common.config import load_config, PROJECT_ROOT
from src.data import MultimodalDataset, get_datasets, create_text_collate
from src.models import MultimodalModel
from src.models.encoders.text_encoder import TextEncoder


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def compute_config_hash(config: dict[str, Any]) -> str:
    """Compute hash of model-relevant config for cache invalidation."""
    relevant_keys = ["model", "data"]
    relevant_config = {k: config.get(k) for k in relevant_keys}
    config_str = json.dumps(relevant_config, sort_keys=True, default=str)
    return hashlib.sha256(config_str.encode()).hexdigest()[:16]


def extract_embeddings(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    modality: str = "text",
) -> dict[str, torch.Tensor]:
    """Extract embeddings from a frozen encoder.

    Args:
        model: MultimodalModel with frozen encoder.
        dataloader: DataLoader for the dataset.
        device: Device to run on.
        modality: Modality to extract embeddings for.

    Returns:
        Dict with 'embeddings', 'labels', 'ids'.
    """
    model.eval()
    encoder = model.encoders.get(modality)
    if encoder is None:
        raise ValueError(f"Encoder for modality '{modality}' not found")

    all_embeddings = []
    all_labels = []
    all_ids = []

    with torch.no_grad():
        for batch in dataloader:
            inputs = batch["inputs"]
            labels = batch["y"]
            ids = batch["id"]

            # Get text input
            if modality in inputs:
                text_input = inputs[modality]
                if isinstance(text_input, dict):
                    input_ids = text_input["input_ids"].to(device)
                    attention_mask = text_input.get("attention_mask", None)
                    if attention_mask is not None:
                        attention_mask = attention_mask.to(device)
                elif isinstance(text_input, torch.Tensor):
                    input_ids = text_input.to(device)
                    attention_mask = (input_ids != encoder.tokenizer.pad_token_id).long()
                else:
                    raise ValueError(f"Unexpected text input format")

                # Extract embeddings
                embeddings = encoder(input_ids=input_ids, attention_mask=attention_mask)
                all_embeddings.append(embeddings.cpu())
                all_labels.append(labels)
                all_ids.extend(ids)

    embeddings = torch.cat(all_embeddings, dim=0)
    labels = torch.cat(all_labels, dim=0)

    return {
        "embeddings": embeddings,
        "labels": labels,
        "ids": all_ids,
    }


def save_embeddings(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    ids: list[str],
    output_dir: Path,
    split: str,
    config_hash: str,
):
    """Save embeddings to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save embeddings
    embed_path = output_dir / f"{split}_embeddings_{config_hash}.pt"
    torch.save(embeddings, embed_path)

    # Save labels
    labels_path = output_dir / f"{split}_labels_{config_hash}.pt"
    torch.save(labels, labels_path)

    # Save IDs
    ids_path = output_dir / f"{split}_ids_{config_hash}.json"
    with open(ids_path, "w") as f:
        json.dump(ids, f)

    # Save metadata
    meta_path = output_dir / f"{split}_meta_{config_hash}.json"
    with open(meta_path, "w") as f:
        json.dump({
            "num_samples": len(ids),
            "embedding_dim": embeddings.shape[1],
            "config_hash": config_hash,
        }, f, indent=2)

    return {
        "embeddings": str(embed_path),
        "labels": str(labels_path),
        "ids": str(ids_path),
        "meta": str(meta_path),
    }


def load_embeddings(embeddings_path: str, labels_path: str, ids_path: str) -> tuple[torch.Tensor, torch.Tensor, list]:
    """Load cached embeddings."""
    embeddings = torch.load(embeddings_path)
    labels = torch.load(labels_path)
    with open(ids_path, "r") as f:
        ids = json.load(f)
    return embeddings, labels, ids


class CachedEmbeddingDataset(torch.utils.data.Dataset):
    """Dataset that loads pre-computed embeddings."""

    def __init__(self, embeddings: torch.Tensor, labels: torch.Tensor, ids: list[str]):
        self.embeddings = embeddings
        self.labels = labels
        self.ids = ids

    def __len__(self):
        return len(self.embeddings)

    def __getitem__(self, idx):
        return {
            "embeddings": self.embeddings[idx],
            "labels": self.labels[idx],
            "id": self.ids[idx],
        }


def main(config_path: str = "configs/params.yaml", modality: str = "text"):
    """Main feature extraction function."""
    config = load_config(config_path)
    config_hash = compute_config_hash(config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Config hash: {config_hash}")

    # Load datasets
    train_ds, val_ds, test_ds = get_datasets(config)

    # Create tokenizer and collate
    model_config = config.get("model", {})
    text_encoder_config = model_config.get("encoders", {}).get("text", {})
    from src.models.encoders.text_encoder import TextEncoder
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

    # Create model and load frozen encoder
    from src.models import MultimodalModel
    model = MultimodalModel(config).to(device)
    model.eval()

    # Freeze encoder
    model.freeze_encoders()

    # Data loaders
    batch_size = config.get("training", {}).get("batch_size", 16)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=False, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, collate_fn=collate_fn)

    # Output directory
    features_dir = PROJECT_ROOT / "data" / "features" / config_hash
    features_dir.mkdir(parents=True, exist_ok=True)

    # Extract and save for each split
    for split_name, loader in [("train", train_loader), ("validation", val_loader), ("test", test_loader)]:
        print(f"Extracting embeddings for {split_name}...")
        result = extract_embeddings(model, loader, device, modality="text")
        saved = save_embeddings(
            result["embeddings"],
            result["labels"],
            result["ids"],
            features_dir,
            split_name,
            config_hash,
        )
        print(f"  Saved to {features_dir}")

    # Save config hash for reference
    with open(features_dir / "config_hash.txt", "w") as f:
        f.write(config_hash)

    print(f"\nFeature extraction complete. Cache saved to: {features_dir}")
    print(f"Config hash: {config_hash}")


if __name__ == "__main__":
    import sys
    config_path = sys.argv[1] if len(sys.argv) > 1 else "configs/params.yaml"
    modality = sys.argv[2] if len(sys.argv) > 2 else "text"
    main(config_path, modality)