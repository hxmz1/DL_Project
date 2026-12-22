"""Simple intermediate fusion: concatenation followed by a projection."""

from __future__ import annotations

import torch
from torch import nn


class ConcatFusion(nn.Module):
    def __init__(self, input_dims: dict[str, int], output_dim: int, dropout: float = 0.1):
        super().__init__()
        self.modalities = list(input_dims)
        self.output_dim = output_dim
        self.projection = nn.Sequential(
            nn.Linear(sum(input_dims.values()), output_dim), nn.LayerNorm(output_dim), nn.ReLU(), nn.Dropout(dropout))

    def forward(self, modalities: dict[str, torch.Tensor], masks: dict[str, torch.Tensor] | None = None):
        parts = []
        for name in self.modalities:
            value = modalities[name]
            if masks is not None and name in masks:
                value = value * masks[name].unsqueeze(-1).to(value.dtype)
            parts.append(value)
        return self.projection(torch.cat(parts, dim=-1))
