"""MLP encoder of the structured candidate features."""

from __future__ import annotations

from torch import nn


class TabularEncoder(nn.Module):
    def __init__(self, input_dim: int, output_dim: int = 256, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.output_dim = output_dim
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim), nn.LayerNorm(output_dim), nn.ReLU())

    def forward(self, features):
        return self.network(features)
