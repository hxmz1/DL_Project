"""Inference on a model bundle, with the preprocessing modules of the training pipeline.

The text modality is read as in training (whitespace normalisation, first 512 tokens, mean
pooling). The structured modality is either supplied by the caller or derived from the text by
``build_feature_table``, the function that built the training table.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from src.data.tabular_features import PROFILE_NAMES, ONetMatcher, build_feature_table
from src.models import MultimodalModel
from src.preprocessing.text_preprocessing import normalize_whitespace

NAMES = ("text", "tabular")
# Below this the class is right far less often (task 6 analysis: 91 % of answers right from 0.7).
LOW_CONFIDENCE = 0.7
# Frequent English words that French does not share. Under 5 % of them, only one CV out of the
# 2 483 of the project: such a text is very likely not in English.
ENGLISH_WORDS = frozenset({"the", "and", "of", "to", "in", "for", "with", "an", "at", "is", "are", "was", "were",
                           "by", "from", "or", "my", "this", "that", "have", "has", "be"})
ENGLISH_MIN_SHARE, ENGLISH_MIN_WORDS = 0.05, 30


def looks_english(text: str) -> bool:
    words = re.findall(r"[^\W\d_]+", text.lower())
    if len(words) < ENGLISH_MIN_WORDS:
        return True
    return sum(word in ENGLISH_WORDS for word in words) / len(words) >= ENGLISH_MIN_SHARE


class Predictor:
    def __init__(self, folder: str | Path):
        folder = Path(folder)
        self.folder = folder
        self.manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        self.labels: list[str] = self.manifest["labels"]
        self.tokenizer = AutoTokenizer.from_pretrained(folder / "backbone")
        self.backbone = AutoModel.from_pretrained(folder / "backbone", attn_implementation="eager").eval()
        checkpoint = torch.load(folder / "head.pt", weights_only=True)
        self.model = MultimodalModel({"model": checkpoint["model"]}, checkpoint["input_dims"],
                                     len(self.labels)).eval()
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.scaling = checkpoint["scaling"]
        tables = {name: pd.read_csv(folder / f"onet_{name}.csv") for name in
                  ("occupations", "task_statements", "software_skills")}
        extra = pd.concat([tables["task_statements"].rename(columns={"Task": "text"}),
                           tables["software_skills"].rename(columns={"Workplace Example": "text"})])
        self.matcher = ONetMatcher().fit(tables["occupations"], extra[["O*NET-SOC Code", "text"]].dropna())
        self.feature_names = [*PROFILE_NAMES, *self.matcher.names]

    # Representations ----------------------------------------------------
    def derive_features(self, text: str) -> dict[str, float]:
        frame = pd.DataFrame({"ID": [0], "Resume_str": [normalize_whitespace(text)]})
        row = build_feature_table(frame, self.matcher).drop(columns=["ID", "has_tabular"]).iloc[0]
        return {name: float(row[name]) for name in self.feature_names}

    def tokenize(self, text: str) -> dict[str, torch.Tensor]:
        return self.tokenizer(normalize_whitespace(text), truncation=True,
                              max_length=self.manifest["max_length"], return_tensors="pt")

    def read_share(self, text: str) -> float:
        """Share of the tokens of the text that fits in the input of the model."""
        length = len(self.tokenizer(normalize_whitespace(text), verbose=False)["input_ids"])
        return min(1.0, self.manifest["max_length"] / length)

    def check_features(self, features: dict[str, float]) -> None:
        unknown = sorted(set(features) - set(self.feature_names))
        if unknown:
            raise ValueError(f"Unknown structured features: {', '.join(unknown)}")
        missing = [name for name in self.feature_names if name not in features]
        if missing:
            raise ValueError(f"Missing structured features: {', '.join(missing)}")
        if not all(np.isfinite(value) for value in features.values()):
            raise ValueError("Structured features must be finite numbers.")

    def scale(self, features: dict[str, float]) -> torch.Tensor:
        values = torch.tensor([features[name] for name in self.feature_names], dtype=torch.float32)
        return (values - self.scaling["mean"]) / self.scaling["std"]

    @torch.no_grad()
    def embed(self, text: str) -> torch.Tensor:
        """Mean of the token vectors of the last block, the text representation of the model."""
        hidden = self.backbone(**{k: v for k, v in self.tokenize(text).items()
                                  if k in ("input_ids", "attention_mask")}).last_hidden_state
        return hidden[0].mean(dim=0)

    def _forward(self, text_vector: torch.Tensor, table: torch.Tensor, use_text, use_tabular) -> torch.Tensor:
        inputs = {"text": text_vector[None], "tabular": table[None]}
        masks = {"text": torch.tensor([use_text]), "tabular": torch.tensor([use_tabular])}
        return self.model(inputs, masks)[0]

    def _vectors(self, text: str | None, features: dict | None) -> tuple[torch.Tensor, torch.Tensor]:
        vector = self.embed(text) if text else torch.zeros(self.backbone.config.hidden_size)
        table = self.scale(features) if features else torch.zeros(len(self.feature_names))
        return vector, table

    @torch.no_grad()
    def probabilities(self, text: str | None, features: dict | None, use_text: bool | None = None,
                      use_tabular: bool | None = None) -> np.ndarray:
        vector, table = self._vectors(text, features)
        use_text = bool(text) if use_text is None else use_text
        use_tabular = bool(features) if use_tabular is None else use_tabular
        return self._forward(vector, table, use_text, use_tabular).softmax(dim=-1).numpy()

    # Public interface ---------------------------------------------------
    def resolve(self, text: str | None, features: dict | None, derive_structured: bool = True):
        text = text.strip() if text else None
        source = None
        if features:
            self.check_features(features)
            source = "provided"
        elif text and derive_structured:
            features, source = self.derive_features(text), "derived_from_text"
        if not text and not features:
            raise ValueError("Send at least one modality: resume_text or structured_features.")
        return text, features, source

    def predict(self, text: str | None = None, features: dict | None = None,
                derive_structured: bool = True) -> dict:
        text, features, source = self.resolve(text, features, derive_structured)
        vector, table = self._vectors(text, features)
        with torch.no_grad():
            probability = self._forward(vector, table, bool(text), bool(features)).softmax(dim=-1)
        best = int(probability.argmax())
        used = [name for name, value in zip(NAMES, (text, features)) if value]
        ranked = probability.argsort(descending=True, stable=True)[:3].tolist()
        share = self.read_share(text) if text else None
        warnings = [code for code, raised in (
            ("low_confidence", float(probability[best]) < LOW_CONFIDENCE),
            ("not_english", bool(text) and not looks_english(text)),
            ("text_truncated", share is not None and share < 1),
        ) if raised]
        return {"prediction": self.labels[best], "confidence": float(probability[best]),
                "top": [{"label": self.labels[i], "probability": float(probability[i])} for i in ranked],
                "warnings": warnings, "text_read_share": share,
                "modalities_used": used, "missing_modalities": [n for n in NAMES if n not in used],
                "structured_source": source,
                # Not returned by the API; kept by the drift monitor instead of the raw text.
                "_embedding": vector.numpy() if text else None,
                "_features": features}

    def explain(self, text: str | None = None, features: dict | None = None,
                derive_structured: bool = True, top: int = 8) -> dict:
        """Exact Shapley value of each modality, then gradient x input inside each modality."""
        text, features, _ = self.resolve(text, features, derive_structured)
        present = (bool(text), bool(features))
        value = {}
        for use_text in (False, True):
            for use_tabular in (False, True):
                value[use_text, use_tabular] = self.probabilities(
                    text, features, use_text and present[0], use_tabular and present[1])
        best = int(value[True, True].argmax())
        v = {key: float(array[best]) for key, array in value.items()}
        shapley_text = 0.5 * (v[True, False] - v[False, False]) + 0.5 * (v[True, True] - v[False, True])
        shapley_tabular = 0.5 * (v[False, True] - v[False, False]) + 0.5 * (v[True, True] - v[True, False])
        report = {"prediction": self.labels[best], "probability": v[True, True],
                  "probability_without_inputs": v[False, False],
                  "modality_contributions": {"text": shapley_text, "tabular": shapley_tabular},
                  "words": [], "structured_features": []}
        vector, table = self._vectors(text, features)
        table = table.clone().requires_grad_(True)
        if text:
            batch = self.tokenize(text)
            embeddings = self.backbone.get_input_embeddings()(batch["input_ids"]).detach().requires_grad_(True)
            hidden = self.backbone(inputs_embeds=embeddings,
                                   attention_mask=batch["attention_mask"]).last_hidden_state
            vector = hidden[0].mean(dim=0)
        output = self._forward(vector, table, present[0], present[1])[best]
        output.backward()
        if text:
            scores = (embeddings.grad * embeddings).sum(dim=-1)[0].detach()
            tokens = self.tokenizer.convert_ids_to_tokens(batch["input_ids"][0])
            words: dict[str, float] = {}
            current, total = "", 0.0
            for token, score in zip([*tokens, "[SEP]"], [*scores.tolist(), 0.0]):
                if token.startswith("##"):
                    current, total = current + token[2:], total + score
                    continue
                if current.isalpha() and len(current) > 2:
                    words[current] = words.get(current, 0.0) + total
                current, total = token, score
            ranked = sorted(words.items(), key=lambda item: -item[1])[:top]
            report["words"] = [{"word": word, "score": score} for word, score in ranked]
        if features:
            attribution = (table.grad * table).detach()
            report["structured_features"] = [
                {"name": self.feature_names[i], "score": float(attribution[i]), "value": features[self.feature_names[i]]}
                for i in attribution.abs().argsort(descending=True)[:top].tolist()]
        return report
