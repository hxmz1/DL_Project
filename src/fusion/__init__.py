"""Fusion methods of the project; the implementations live in src.models.fusion."""

from src.models.fusion import (
    ConcatFusion,
    CrossAttentionFusion,
    GatedFusion,
    LateFusion,
)

__all__ = ["ConcatFusion", "CrossAttentionFusion", "GatedFusion", "LateFusion"]
