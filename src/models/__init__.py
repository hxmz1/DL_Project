"""Models package for multimodal candidate screening."""

from src.models.encoders import TabularEncoder, TextBackbone, TextEncoder
from src.models.fusion import (
           ConcatFusion,
           CrossAttentionFusion,
           GatedFusion,
           LateFusion,
)
from src.models.heads import ClassificationHead
from src.models.multimodal import MultimodalModel

__all__ = [
           "ClassificationHead",
           "ConcatFusion",
           "CrossAttentionFusion",
           "GatedFusion",
           "LateFusion",
           "MultimodalModel",
           "TabularEncoder",
           "TextBackbone",
           "TextEncoder",
]
