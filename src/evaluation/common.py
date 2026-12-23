"""Shared pieces of the Task 5 experiments: configurations, training and predictions."""

from __future__ import annotations

import copy
import json
import re
from typing import Any

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src.common.config import PROJECT_ROOT, load_config
from src.data import load_split, load_splits
from src.training import runner

NEURAL = ("unimodal-texte", "unimodal-tabulaire", "fusion-simple-concat", "fusion-simple-late", "fusion-retenue")
TFIDF = "tfidf-logreg"
FINAL = "fusion-retenue"


def output_dir(config: dict):
    path = PROJECT_ROOT / config["task5"]["output_dir"]
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def overrides_from(params: dict[str, Any]) -> dict[str, Any]:
    """Translate Optuna parameter names into dotted configuration keys."""
    keys = {
        "encoder_lr": "training.encoder_lr", "fusion_lr": "training.fusion_lr", "head_lr": "training.head_lr",
        "weight_decay": "training.weight_decay", "batch_size": "training.batch_size",
        "dim": "model.fusion.dim", "head_dropout": "model.head.dropout",
        "modality_dropout": "model.modality_dropout", "aux_weight": "model.auxiliary_loss_weight",
    }
    result = {keys[name]: value for name, value in params.items() if name in keys}
    if "encoder_dropout" in params:
        result["model.encoders.text.dropout"] = params["encoder_dropout"]
        result["model.encoders.tabular.dropout"] = params["encoder_dropout"]
    if "head_hidden" in params:
        result["model.head.hidden_dims"] = [params["head_hidden"]]
    return result


def variant_config(config: dict, variant: str, params: dict | None = None, extra: dict | None = None) -> dict:
    result = runner.with_overrides(config, config["experiments"]["variants"][variant])
    return runner.with_overrides(result, {**overrides_from(params or {}), **(extra or {})})


def best_params(config: dict) -> dict[str, dict]:
    return read_json(output_dir(config) / "best_params.json")


def records_for(config: dict):
    """Records with both modalities; single-modality models simply read the one they need."""
    return load_splits(config, ["text", "tabular"])


@torch.no_grad()
def logits(model, records, config, masks: dict[str, np.ndarray] | None = None,
           values: dict[str, torch.Tensor] | None = None) -> np.ndarray:
    """Logits of a model; ``masks`` overrides presence flags and ``values`` replaces a modality."""
    model.eval()
    inputs, present = {}, {}
    for name in model.modalities:
        stored = values[name] if values and name in values else torch.stack(
            [r[name][0] if name == "text" and r[name].dim() == 2 else r[name] for r in records])
        inputs[name] = stored.float()
        flags = torch.tensor([r.get(f"has_{name}", True) for r in records])
        if masks and name in masks:
            flags = flags & torch.as_tensor(masks[name])
        present[name] = flags
    return model(inputs, present).numpy()


def softmax(values: np.ndarray) -> np.ndarray:
    return torch.from_numpy(np.asarray(values)).softmax(dim=-1).numpy()


def labels_of(records) -> np.ndarray:
    return np.array([r["label"] for r in records])


def texts_of(config: dict, split: str) -> list[str]:
    return load_split(config, split)["Resume_str"].fillna("").astype(str).tolist()


def fit_tfidf(config: dict, params: dict):
    model = make_pipeline(
        TfidfVectorizer(max_features=params["max_features"], ngram_range=(1, params["ngram_max"]),
                        sublinear_tf=params["sublinear_tf"], min_df=params["min_df"], stop_words="english"),
        LogisticRegression(C=params["C"], max_iter=2000, class_weight="balanced", random_state=42))
    labels = records_labels(config, "train")
    return model.fit(texts_of(config, "train"), labels)


def records_labels(config: dict, split: str) -> np.ndarray:
    names = sorted(load_split(config, "train")["Category"].unique())
    index = {name: position for position, name in enumerate(names)}
    return np.array([index[name] for name in load_split(config, split)["Category"]])


def load_model(config: dict, variant: str, seed: int = 42):
    """Rebuild a model trained by the final evaluation."""
    from src.models import MultimodalModel

    path = PROJECT_ROOT / config["task5"]["models_dir"] / f"{variant}-seed{seed}.pt"
    checkpoint = torch.load(path, weights_only=True)
    settings = {**config, "model": checkpoint["config"]["model"]}
    model = MultimodalModel(settings, checkpoint["input_dims"], len(checkpoint["labels"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval(), settings


def redact(text: str) -> str:
    """Remove links, e-mail addresses and telephone numbers from a quoted CV extract."""
    text = re.sub(r"(https?://|www\.)\S+", "[lien]", text)
    text = re.sub(r"\S+@\S+\.\w+", "[email]", text)
    return re.sub(r"\(?\d{3}\)?[-. ]\d{3}[-. ]\d{4}", "[telephone]", text)


def save_finetuned(path, model, block, settings: dict, input_dims: dict, labels: list) -> None:
    """Save a head together with the fine-tuned last encoder block."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "block_state_dict": block.state_dict(),
                "model": settings["model"], "input_dims": input_dims, "labels": list(labels)}, path)


def load_finetuned(config: dict, path, block: torch.nn.Module):
    """Rebuild a fine-tuned candidate; ``block`` is a copy of the pretrained layer to overwrite."""
    from src.models import MultimodalModel

    checkpoint = torch.load(path, weights_only=True)
    settings = {**config, "model": checkpoint["model"]}
    model = MultimodalModel(settings, checkpoint["input_dims"], len(checkpoint["labels"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    block = copy.deepcopy(block)
    block.load_state_dict(checkpoint["block_state_dict"])
    return model.eval(), block.eval(), settings


__all__ = ["FINAL", "NEURAL", "TFIDF", "load_config"]
