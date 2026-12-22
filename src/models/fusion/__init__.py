"""Fusion modules. Intermediate modules return a representation, late fusion returns logits."""

from src.models.fusion.concat import ConcatFusion
from src.models.fusion.cross_attention import CrossAttentionFusion
from src.models.fusion.gated import GatedFusion
from src.models.fusion.late import LateFusion

INTERMEDIATE = {"concat": ConcatFusion, "gated": GatedFusion, "cross_attention": CrossAttentionFusion}

__all__ = ["INTERMEDIATE", "ConcatFusion", "CrossAttentionFusion", "GatedFusion", "LateFusion"]
