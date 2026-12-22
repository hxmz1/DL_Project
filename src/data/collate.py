"""Stack samples per modality, pad variable-size tensors and keep presence masks."""

from __future__ import annotations

from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence


def _stack(values: list[torch.Tensor], padding: int = 0) -> torch.Tensor:
    if all(value.shape == values[0].shape for value in values):
        return torch.stack(values)
    if values[0].dim() == 1:
        return pad_sequence(values, batch_first=True, padding_value=padding)
    shape = [max(value.shape[axis] for value in values) for axis in range(values[0].dim())]
    output = values[0].new_full((len(values), *shape), padding)
    for row, value in enumerate(values):
        output[(row, *map(slice, value.shape))] = value
    return output


def collate_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    names = list(batch[0]["inputs"])
    inputs = {}
    for name in names:
        values = [sample["inputs"][name] for sample in batch]
        if isinstance(values[0], dict):  # token windows of a fine-tuned text encoder
            inputs[name] = {key: _stack([value[key] for value in values]) for key in values[0]}
        else:
            inputs[name] = _stack(values)
    return {
        "inputs": inputs,
        "mask": {name: torch.tensor([sample["mask"][name] for sample in batch]) for name in names},
        "y": torch.stack([sample["y"] for sample in batch]),
        "id": [sample["id"] for sample in batch],
    }
