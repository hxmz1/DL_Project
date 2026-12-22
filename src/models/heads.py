"""Classification and regression heads for multimodal models."""

from __future__ import annotations

import torch
from torch import nn


class ClassificationHead(nn.Module):
    """Classification head with configurable architecture.

    Supports:
    - Configurable hidden layers
    - Dropout
    - Batch/Layer normalization
    - Multiple activation functions
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.2,
        activation: str = "relu",
        norm: str = "layernorm",  # "batchnorm", "layernorm", "none"
        bias: bool = True,
    ):
        """
        Args:
            input_dim: Input feature dimension.
            num_classes: Number of output classes.
            hidden_dims: List of hidden layer dimensions.
            dropout: Dropout rate.
            activation: Activation function ("relu", "gelu", "tanh", "leaky_relu").
            norm: Normalization type.
            bias: Whether to use bias in linear layers.
        """
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_dims = hidden_dims or [256, 128]

        # Activation
        act_map = {
            "relu": nn.ReLU,
            "gelu": nn.GELU,
            "tanh": nn.Tanh,
            "leaky_relu": lambda: nn.LeakyReLU(0.1),
        }
        activation_fn = act_map.get(activation.lower(), nn.ReLU)

        # Normalization
        def get_norm(dim):
            if norm == "batchnorm":
                return nn.BatchNorm1d(dim)
            elif norm == "layernorm":
                return nn.LayerNorm(dim)
            return nn.Identity()

        layers = []
        prev_dim = input_dim

        for hidden_dim in self.hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim, bias=bias))
            layers.append(get_norm(hidden_dim))
            layers.append(activation_fn())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        # Final classification layer
        layers.append(nn.Linear(prev_dim, num_classes, bias=bias))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input features (batch_size, input_dim).

        Returns:
            Logits: (batch_size, num_classes).
        """
        return self.network(x)
