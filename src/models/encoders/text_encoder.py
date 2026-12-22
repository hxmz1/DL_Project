"""Text branch: DistilBERT over windows of a long CV, then a projection head.

``TextBackbone`` turns token windows of shape (batch, windows, length) into one 768-d
vector per CV. With a frozen encoder its output is cached once (``src.features``) and
``TextEncoder`` only trains the projection on top of it.
"""

from __future__ import annotations

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer


def tokenize_windows(tokenizer, texts: list[str], max_length: int = 512, max_windows: int = 3):
    """Cut each CV into at most ``max_windows`` consecutive windows (CVs rarely fit in one)."""
    body = max_length - 2
    encoded = tokenizer([text or "" for text in texts], add_special_tokens=False, truncation=True,
                        max_length=body * max_windows)["input_ids"]
    windows = [[ids[i:i + body] for i in range(0, max(len(ids), 1), body)][:max_windows] for ids in encoded]
    count = max(len(item) for item in windows)
    length = max(len(window) for item in windows for window in item) + 2
    input_ids = torch.full((len(texts), count, length), tokenizer.pad_token_id, dtype=torch.long)
    attention = torch.zeros_like(input_ids)
    for row, item in enumerate(windows):
        for column, window in enumerate(item):
            sequence = [tokenizer.cls_token_id, *window, tokenizer.sep_token_id]
            input_ids[row, column, :len(sequence)] = torch.tensor(sequence)
            attention[row, column, :len(sequence)] = 1
    return {"input_ids": input_ids, "attention_mask": attention}


class TextBackbone(nn.Module):
    def __init__(self, name: str = "distilbert-base-uncased", pooling: str = "mean", unfreeze_last_n: int = 0):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(name)
        self.pooling = pooling
        self.dim = self.encoder.config.hidden_size
        self.unfreeze_last_n = unfreeze_last_n
        for parameter in self.encoder.parameters():
            parameter.requires_grad = False
        if unfreeze_last_n:
            for layer in self.encoder.transformer.layer[-unfreeze_last_n:]:
                for parameter in layer.parameters():
                    parameter.requires_grad = True

    @staticmethod
    def tokenizer(name: str = "distilbert-base-uncased"):
        return AutoTokenizer.from_pretrained(name)

    def train(self, mode: bool = True):
        super().train(mode)
        if not self.unfreeze_last_n:
            self.encoder.eval()  # a frozen encoder must not apply dropout
        return self

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        batch, windows, length = input_ids.shape
        flat_ids = input_ids.reshape(batch * windows, length)
        flat_mask = attention_mask.reshape(batch * windows, length)
        used = flat_mask.sum(dim=1) > 0
        hidden = self.encoder(input_ids=flat_ids[used], attention_mask=flat_mask[used]).last_hidden_state
        tokens = flat_mask[used].unsqueeze(-1).to(hidden.dtype)
        if self.pooling == "cls":
            tokens = torch.zeros_like(tokens)
            tokens[:, 0] = 1
        pooled = flat_mask.new_zeros((batch * windows, self.dim), dtype=hidden.dtype)
        counts = flat_mask.new_zeros((batch * windows, 1), dtype=hidden.dtype)
        pooled[used] = (hidden * tokens).sum(dim=1)
        counts[used] = tokens.sum(dim=1)
        return pooled.view(batch, windows, -1).sum(dim=1) / counts.view(batch, windows, 1).sum(dim=1).clamp(min=1)


class TextEncoder(nn.Module):
    """Projection head, preceded by the backbone only when it is being fine-tuned."""

    def __init__(self, output_dim: int = 256, dropout: float = 0.1, input_dim: int = 768,
                 backbone: TextBackbone | None = None):
        super().__init__()
        self.backbone = backbone
        self.output_dim = output_dim
        self.projection = nn.Sequential(
            nn.Linear(input_dim, output_dim), nn.LayerNorm(output_dim), nn.ReLU(), nn.Dropout(dropout))

    def forward(self, inputs):
        if isinstance(inputs, torch.Tensor):
            return self.projection(inputs)
        if self.backbone is None:
            raise ValueError("Token input requires a model built with unfreeze_last_n > 0.")
        return self.projection(self.backbone(inputs["input_ids"], inputs["attention_mask"]))
