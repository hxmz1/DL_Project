"""A tiny, randomly initialised model bundle built from synthetic text (tests and CI smoke image)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from transformers import DistilBertConfig, DistilBertModel, DistilBertTokenizerFast

from src.models import MultimodalModel
from src.serving import bundle

LABELS = ["ACCOUNTANT", "CHEF", "TEACHER"]
WORDS = ["account", "audit", "ledger", "tax", "kitchen", "food", "menu", "chef", "teacher", "school", "class", "lesson", "experience", "skills", "education", "summary", "manager", "years", "software", "computer"]


def onet_tables() -> dict[str, pd.DataFrame]:
    codes = ["13-2011.00", "35-1011.00", "25-2021.00"]
    occupations = pd.DataFrame({"O*NET-SOC Code": codes,
                                "Title": ["Accountants", "Chefs", "Teachers"],
                                "Description": ["account audit ledger tax", "kitchen food menu chef",
                                                "teacher school class lesson"]})
    tasks = pd.DataFrame({"O*NET-SOC Code": codes, "Task": ["audit ledger", "plan menu", "teach class"]})
    software = pd.DataFrame({"O*NET-SOC Code": codes,
                             "Workplace Example": ["ledger software", "menu software", "school software"]})
    return {"occupations": occupations, "task_statements": tasks, "software_skills": software}


def settings() -> dict:
    return {"model": {"modalities": ["text", "tabular"], "modality_dropout": 0.0, "auxiliary_loss_weight": 0.1,
                      "fusion": {"name": "gated", "dim": 16, "dropout": 0.0},
                      "head": {"hidden_dims": [8], "dropout": 0.0},
                      "encoders": {"text": {"dropout": 0.0}, "tabular": {"hidden_dim": 8, "dropout": 0.0}}}}


def make_bundle(folder: Path, seed: int = 0) -> Path:
    torch.manual_seed(seed)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    vocabulary = folder / "vocab.txt"
    vocabulary.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]), encoding="utf-8")
    tokenizer = DistilBertTokenizerFast(vocab_file=str(vocabulary))
    backbone = DistilBertModel(DistilBertConfig(vocab_size=len(tokenizer), dim=32, hidden_dim=64, n_layers=2,
                                                n_heads=2, max_position_embeddings=512))
    width = 10 + 3  # profile counts and one similarity per O*NET major group
    model = MultimodalModel(settings(), {"text": 32, "tabular": width}, len(LABELS))
    scaling = {"mean": torch.zeros(width), "std": torch.ones(width)}
    bundle.write(folder, model=model, backbone=backbone, tokenizer=tokenizer, settings=settings(),
                 labels=LABELS, scaling=scaling, onet=onet_tables(),
                 info={"max_length": 512, "trained_at": "2026-01-01", "smoke": True})
    return folder
