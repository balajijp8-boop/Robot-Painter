"""Stroke plan data model — the JSON contract between the classical bootstrap
pipeline (Phase 1) and everything downstream (VLA planner, RL contact policy,
IK layer). Coordinates are in canvas pixel space at `canvas_size`; mapping to
robot/world coordinates happens later, in Phase 0 calibration.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Stroke:
    id: int
    type: str  # e.g. "brush" (classical pipeline emits only this for now)
    path: list[tuple[float, float]]  # (x, y) in canvas pixel space, in draw order
    color: tuple[int, int, int]  # RGB, 0-255
    width: float  # brush diameter in canvas pixels
    opacity: float  # 0-1

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "type": self.type,
            "path": [[round(x, 2), round(y, 2)] for x, y in self.path],
            "color": list(self.color),
            "width": round(self.width, 2),
            "opacity": round(self.opacity, 3),
        }


@dataclass
class StrokePlan:
    source_image: str
    canvas_size: tuple[int, int]  # (width, height) in pixels
    strokes: list[Stroke] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "source_image": self.source_image,
            "canvas_size": list(self.canvas_size),
            "strokes": [s.to_dict() for s in self.strokes],
        }
