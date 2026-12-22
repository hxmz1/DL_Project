"""Late fusion: one head per modality, average of the logits of the present modalities."""

from __future__ import annotations

import torch
from torch import nn


class LateFusion(nn.Module):
    def forward(self, logits: dict[str, torch.Tensor], masks: dict[str, torch.Tensor] | None = None):
        stacked = torch.stack(list(logits.values()), dim=0)
        if masks is None:
            return stacked.mean(dim=0)
        weights = torch.stack([masks[name].to(stacked.dtype) for name in logits], dim=0).unsqueeze(-1)
        return (stacked * weights).sum(dim=0) / weights.sum(dim=0).clamp(min=1.0)
