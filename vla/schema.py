"""Phase 2 output contract: the VLA/VLM doesn't emit stroke coordinates
directly (the architecture plan is explicit that VLMs are weak at precise
pixel coordinates) - it emits a *region plan*: which parts of the image
matter, roughly where they are, how coarse/fine to paint them, and in what
order. Precise stroke coordinates still come from Phase 1's classical CV
pipeline, run per-region with parameters this plan controls. This is the
"classical CV fallback for grounding" the plan's Layer 2 section calls for,
just wired up as the primary grounding path rather than a fallback.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

BrushScale = Literal["coarse", "medium", "fine"]


class Region(BaseModel):
    description: str = Field(description="What this region contains, e.g. 'sky', 'car hood', 'left tree line'.")
    bbox_norm: list[float] = Field(
        description="[x0, y0, x1, y1], each in [0, 1] as a fraction of image width/height. "
        "Approximate is fine - this is a region hint, not a pixel-precise mask."
    )
    brush_scale: BrushScale = Field(
        description="'coarse' for broad flat-color washes (sky, background), 'medium' for "
        "moderate detail, 'fine' for small/detailed areas that need precision."
    )
    paint_order: int = Field(description="Lower paints first. Typically background/broad areas before foreground/detail.")


class RegionPlan(BaseModel):
    style_notes: str = Field(description="Brief overall style guidance, e.g. 'loose impressionist, visible brushwork'.")
    regions: list[Region]
