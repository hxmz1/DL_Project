"""Assemble encoders, fusion and head from the configuration alone."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from src.models.encoders import TabularEncoder, TextBackbone, TextEncoder
from src.models.fusion import INTERMEDIATE, LateFusion
from src.models.heads import ClassificationHead


class MultimodalModel(nn.Module):
    """``modalities`` of one or two entries; ``fusion.name`` in gated, concat, late, cross_attention."""

    def __init__(self, config: dict[str, Any], input_dims: dict[str, int], num_classes: int):
        super().__init__()
        model = config["model"]
        self.modalities = list(model["modalities"])
        self.modality_dropout = float(model.get("modality_dropout", 0.0))
        fusion = model["fusion"]
        dim = int(fusion.get("dim", 256))
        text = model["encoders"]["text"]
        tabular = model["encoders"]["tabular"]
        head = model["head"]

        self.encoders = nn.ModuleDict()
        for name in self.modalities:
            if name == "text":
                unfreeze = int(text.get("unfreeze_last_n", 0))
                backbone = TextBackbone(text["name"], text.get("pooling", "mean"), unfreeze) if unfreeze else None
                self.encoders[name] = TextEncoder(dim, text.get("dropout", 0.1), input_dims[name], backbone)
            elif name == "tabular":
                self.encoders[name] = TabularEncoder(
                    input_dims[name], dim, tabular.get("hidden_dim", 128), tabular.get("dropout", 0.1))
            else:
                raise ValueError(f"Unknown modality: {name}")

        def make_head():
            return ClassificationHead(dim, num_classes, head["hidden_dims"], head["dropout"],
                                      head.get("activation", "relu"))

        self.heads = nn.ModuleDict()
        self.auxiliary = nn.ModuleDict()
        if len(self.modalities) == 1:
            self.fusion_name, self.fusion = "none", None
            self.head = make_head()
        elif fusion["name"] == "late":
            self.fusion_name, self.fusion = "late", LateFusion()
            self.heads.update({name: make_head() for name in self.modalities})
            self.head = None
        else:
            self.fusion_name = fusion["name"]
            self.fusion = INTERMEDIATE[self.fusion_name](
                {name: dim for name in self.modalities}, dim, fusion.get("dropout", 0.1))
            self.head = make_head()
            if float(model.get("auxiliary_loss_weight", 0.0)) > 0:
                self.auxiliary.update({name: nn.Linear(dim, num_classes) for name in self.modalities})

    def drop_modalities(self, masks: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Per-sample modality dropout which always leaves at least one present modality."""
        if not self.training or self.modality_dropout <= 0 or len(self.modalities) < 2:
            return masks
        present = torch.stack([masks[name] for name in self.modalities], dim=1)
        kept = present & (torch.rand(present.shape, device=present.device) >= self.modality_dropout)
        emptied = ~kept.any(dim=1, keepdim=True)
        kept = torch.where(emptied, present, kept)
        return {name: kept[:, index] for index, name in enumerate(self.modalities)}

    def forward(self, inputs: dict[str, Any], masks: dict[str, torch.Tensor] | None = None,
                return_auxiliary: bool = False):
        encoded = {name: self.encoders[name](inputs[name]) for name in self.modalities}
        first = next(iter(encoded.values()))
        if masks is None:
            masks = {name: torch.ones(len(first), dtype=torch.bool, device=first.device) for name in self.modalities}
        masks = self.drop_modalities({name: masks[name] for name in self.modalities})

        auxiliary = {}
        if self.fusion_name == "none":
            name = self.modalities[0]
            logits = self.head(encoded[name] * masks[name].unsqueeze(-1).to(first.dtype))
        elif self.fusion_name == "late":
            auxiliary = {name: self.heads[name](encoded[name]) for name in self.modalities}
            logits = self.fusion(auxiliary, masks)
        else:
            logits = self.head(self.fusion(encoded, masks))
            auxiliary = {name: layer(encoded[name]) for name, layer in self.auxiliary.items()}
        return (logits, auxiliary) if return_auxiliary else logits
