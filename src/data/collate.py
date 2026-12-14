"""Collate functions for multimodal DataLoaders.

Handles:
- Variable-length text sequences (padding)
- Missing modalities (modalities marked with mask)
- Stacking tensors of different modalities
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import torch
from torch.nn.utils.rnn import pad_sequence


def default_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Default collate for multimodal batches.

    Expects each sample to have:
    - 'inputs': dict of modality_name -> value (str for text, tensor/None for others)
    - 'mask': dict of modality_name -> bool
    - 'y': label tensor (int)
    - 'id': candidate ID (str)

    Returns:
    - 'inputs': dict of modality_name -> batched tensor
    - 'mask': dict of modality_name -> batched bool tensor
    - 'y': batched label tensor (long)
    - 'id': list of candidate IDs
    """
    if not batch:
        return {}

    # Extract components
    inputs_list = [item["inputs"] for item in batch]
    masks_list = [item["mask"] for item in batch]
    labels = [item["y"] for item in batch]
    ids = [item["id"] for item in batch]

    # Get all modalities present in batch
    modalities = set()
    for inp in inputs_list:
        modalities.update(inp.keys())

    # Collate each modality
    collated_inputs = {}
    collated_masks = {}

    for modality in modalities:
        modality_values = [inp.get(modality) for inp in inputs_list]
        modality_masks = [m.get(modality, False) for m in masks_list]

        if modality == "text":
            # Text values are strings; tokenization happens in model/transform
            collated_inputs[modality] = modality_values
            collated_masks[modality] = torch.tensor(modality_masks, dtype=torch.bool)
        else:
            # For tensor modalities (structured, image, etc.)
            # Filter out None values for present modalities
            present_tensors = [v for v, m in zip(modality_values, modality_masks) if m and v is not None]
            if present_tensors:
                # Stack if all same shape, else pad
                if all(t.shape == present_tensors[0].shape for t in present_tensors):
                    collated_inputs[modality] = torch.stack(present_tensors)
                else:
                    # Pad sequences
                    collated_inputs[modality] = pad_sequence(present_tensors, batch_first=True)
            else:
                # All missing - create empty tensor with expected dim
                collated_inputs[modality] = torch.empty(0)

            # Mask: True where modality present
            collated_masks[modality] = torch.tensor(modality_masks, dtype=torch.bool)

    return {
        "inputs": collated_inputs,
        "mask": collated_masks,
        "y": torch.stack(labels) if labels else torch.empty(0, dtype=torch.long),
        "id": ids,
    }


def create_text_collate(tokenizer, max_length: int = 512, padding: str = "longest"):
    """Create a collate function that tokenizes text on-the-fly.

    Args:
        tokenizer: HuggingFace tokenizer (must have __call__ method).
        max_length: Maximum sequence length.
        padding: Padding strategy ('longest', 'max_length', True, False).

    Returns:
        Collate function that tokenizes text and returns model-ready tensors.
    """
    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
        # First use default collate to structure the batch
        collated = default_collate(batch)

        # Tokenize text if present
        if "text" in collated["inputs"]:
            texts = collated["inputs"]["text"]
            tokenized = tokenizer(
                texts,
                padding=padding,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            collated["inputs"]["text"] = tokenized  # Contains input_ids, attention_mask

        return collated

    return collate_fn


def create_multimodal_collate(
    tokenizer=None,
    max_length: int = 512,
    padding: str = "longest",
    structured_dim: Optional[int] = None,
) -> Callable:
    """Factory for collate function based on available modalities.

    Args:
        tokenizer: Optional HuggingFace tokenizer for text.
        max_length: Max sequence length for text.
        padding: Padding strategy.
        structured_dim: Expected dimension for structured modality (if any).

    Returns:
        Collate function.
    """
    if tokenizer is not None:
        return create_text_collate(tokenizer, max_length, padding)
    return default_collate