"""Cross-attention between the two modality tokens (kept as an alternative fusion)."""

from __future__ import annotations

import torch
from torch import nn


class CrossAttentionFusion(nn.Module):
    def __init__(self, input_dims: dict[str, int], output_dim: int, dropout: float = 0.1, num_heads: int = 4):
        super().__init__()
        self.modalities = list(input_dims)
        self.output_dim = output_dim
        self.projections = nn.ModuleDict({name: nn.Linear(dim, output_dim) for name, dim in input_dims.items()})
        self.attention = nn.MultiheadAttention(output_dim, num_heads, dropout=dropout, batch_first=True)
        self.output = nn.Sequential(nn.Linear(output_dim, output_dim), nn.LayerNorm(output_dim), nn.ReLU())

    def forward(self, modalities: dict[str, torch.Tensor], masks: dict[str, torch.Tensor] | None = None):
        tokens = torch.stack([self.projections[name](modalities[name]) for name in self.modalities], dim=1)
        if masks is None:
            present = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        else:
            present = torch.stack([masks[name] for name in self.modalities], dim=1)
        # A row with nothing present would give NaN attention; let it attend to everything.
        safe = present | ~present.any(dim=1, keepdim=True)
        attended, _ = self.attention(tokens, tokens, tokens, key_padding_mask=~safe, need_weights=False)
        weights = safe.to(tokens.dtype).unsqueeze(-1)
        pooled = ((tokens + attended) * weights).sum(dim=1) / weights.sum(dim=1)
        return self.output(pooled)
