"""Retained fusion (Task 3): vector gated unit between text and structured representations.

    g = sigmoid(W_g [z_t || z_s] + b_g)
    z = g * z_t + (1 - g) * z_s

When a modality is absent the gate is forced to the other one.
"""

from __future__ import annotations

import torch
from torch import nn


class GatedFusion(nn.Module):
    def __init__(self, input_dims: dict[str, int], output_dim: int, dropout: float = 0.1):
        super().__init__()
        if len(input_dims) != 2:
            raise ValueError("Gated fusion needs exactly two modalities.")
        self.modalities = list(input_dims)
        self.output_dim = output_dim
        self.projections = nn.ModuleDict(
            {name: nn.Identity() if dim == output_dim else nn.Linear(dim, output_dim) for name, dim in input_dims.items()})
        self.gate = nn.Linear(2 * output_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
        self.last_gate: torch.Tensor | None = None

    def forward(self, modalities: dict[str, torch.Tensor], masks: dict[str, torch.Tensor] | None = None):
        first, second = self.modalities
        z_first = self.projections[first](modalities[first])
        z_second = self.projections[second](modalities[second])
        if masks is not None:
            present_first = masks[first].unsqueeze(-1)
            present_second = masks[second].unsqueeze(-1)
            z_first = z_first * present_first.to(z_first.dtype)
            z_second = z_second * present_second.to(z_second.dtype)
        gate = torch.sigmoid(self.gate(torch.cat([z_first, z_second], dim=-1)))
        if masks is not None:
            gate = torch.where(present_second, gate, torch.ones_like(gate))
            gate = torch.where(present_first, gate, torch.zeros_like(gate))
        self.last_gate = gate.detach()
        return self.dropout(gate * z_first + (1 - gate) * z_second)
