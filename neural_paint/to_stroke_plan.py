"""Converts an optimized neural_paint checkpoint (Bezier control points +
width + color + opacity per stroke) into the standard Stroke/StrokePlan
schema, so the exact same physical execution pipeline that runs
stroke_plan.json and stencil_stroke_plan.json (sim.paint_stroke,
sim.paint_canvas) works on it unmodified — the differentiable-optimization
result isn't just a 2D preview technique, its output is a real,
physically-paintable stroke set once optimization is done.

Stroke path = the same Bezier curve sampled at more points than the
renderer needs for rasterizing (renderer.py uses 16 for a good soft
raster; a physical brush just needs enough waypoints to follow the
curve's shape, 10 is plenty for a quadratic curve). `width` here is a
*radius* (matches the renderer's sigmoid-falloff convention, see
renderer.py) — the Stroke schema wants a diameter, so it's doubled.

    python -m neural_paint.to_stroke_plan out/neural_paint_snapshots/checkpoint.pt
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from stroke_plan.schema import Stroke, StrokePlan

from .optimize import materialize
from .renderer import bezier_points


def checkpoint_to_stroke_plan(checkpoint_path: str, source_image: str, min_opacity: float = 0.05) -> StrokePlan:
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    canvas_h, canvas_w = ckpt["canvas_h"], ckpt["canvas_w"]
    control_points, widths, colors, opacities = materialize(
        ckpt["cp_raw"], ckpt["width_raw"], ckpt["color_raw"], ckpt["opacity_raw"], canvas_h, canvas_w
    )
    paths = bezier_points(control_points, n_samples=10)  # (N, 10, 2)

    strokes: list[Stroke] = []
    for i in range(control_points.shape[0]):
        opacity = float(opacities[i].detach())
        if opacity < min_opacity:
            continue
        path = [(float(x), float(y)) for x, y in paths[i].detach().tolist()]
        color = tuple(int(round(c * 255)) for c in colors[i].detach().tolist())
        strokes.append(
            Stroke(id=len(strokes), type="neural_bezier", path=path, color=color,
                   width=float(widths[i].detach()) * 2, opacity=opacity)
        )

    return StrokePlan(source_image=source_image, canvas_size=(canvas_w, canvas_h), strokes=strokes)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a neural_paint checkpoint to a Stroke/StrokePlan JSON.")
    parser.add_argument("checkpoint")
    parser.add_argument("--source-image", default="out/mona_lisa.jpg")
    parser.add_argument("--out", default="out/neural_paint_stroke_plan.json")
    parser.add_argument("--min-opacity", type=float, default=0.05, help="drop strokes fainter than this")
    args = parser.parse_args()

    plan = checkpoint_to_stroke_plan(args.checkpoint, args.source_image, args.min_opacity)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(plan.to_dict(), f, indent=2)
    print(f"strokes: {len(plan.strokes)}  canvas: {plan.canvas_size}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
