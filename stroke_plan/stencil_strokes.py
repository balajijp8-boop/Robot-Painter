"""Converts stencil.py's flat color regions into actual executable brush
strokes — a real brush can't paint an arbitrary filled polygon in one
motion, so each region gets a dense horizontal zigzag (boustrophedon)
raster fill, the same idea as 3D-printer/CNC infill. Output conforms to
the normal Stroke/StrokePlan schema, so it's a drop-in replacement for
generator.py's output: the existing renderer (render.py) and the entire
Phase 3 physical execution pipeline (sim.paint_stroke, sim.paint_canvas)
work on it completely unmodified.

    python -m stroke_plan.stencil_strokes <image> [--colors 5] [--spacing 5]
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np

from .schema import Stroke, StrokePlan
from .stencil import generate_stencil


def region_to_zigzag_strokes(region: dict, canvas_shape: tuple[int, int], spacing: int, width: float, next_id: int):
    pts = np.array(region["points"], dtype=np.int32)
    x0, y0, rw, rh = cv2.boundingRect(pts)
    if rw <= 0 or rh <= 0:
        return [], next_id

    mask = np.zeros(canvas_shape, dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)

    strokes: list[Stroke] = []
    row_idx = 0
    for y in range(y0, y0 + rh, spacing):
        row = mask[y, x0 : x0 + rw] > 0
        if not row.any():
            continue
        diffs = np.diff(row.astype(np.int8))
        starts = list(np.where(diffs == 1)[0] + 1)
        ends = list(np.where(diffs == -1)[0] + 1)
        if row[0]:
            starts = [0] + starts
        if row[-1]:
            ends = ends + [len(row)]
        segments = list(zip(starts, ends))
        if row_idx % 2 == 1:
            segments = segments[::-1]

        for s, e in segments:
            xs, xe = x0 + s, x0 + e - 1
            if row_idx % 2 == 1:
                xs, xe = xe, xs
            strokes.append(
                Stroke(id=next_id, type="fill_hatch", path=[(float(xs), float(y)), (float(xe), float(y))],
                       color=region["color"], width=width, opacity=0.95)
            )
            next_id += 1
        row_idx += 1

    return strokes, next_id


def generate_stencil_stroke_plan(image_path: str, max_dim: int = 512, n_colors: int = 5,
                                  min_area: int = 40, spacing: int = 5) -> StrokePlan:
    regions, (canvas_w, canvas_h) = generate_stencil(image_path, max_dim, n_colors, min_area)
    all_strokes: list[Stroke] = []
    next_id = 0
    for region in regions:  # already ordered largest-first by generate_stencil
        strokes, next_id = region_to_zigzag_strokes(region, (canvas_h, canvas_w), spacing, float(spacing), next_id)
        all_strokes.extend(strokes)
    return StrokePlan(source_image=image_path, canvas_size=(canvas_w, canvas_h), strokes=all_strokes)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stencil regions -> actual zigzag-fill brush strokes.")
    parser.add_argument("image")
    parser.add_argument("--out", default="out/stencil_stroke_plan.json")
    parser.add_argument("--preview", default="out/stencil_stroke_preview.png")
    parser.add_argument("--colors", type=int, default=5)
    parser.add_argument("--min-area", type=int, default=40)
    parser.add_argument("--spacing", type=int, default=5)
    parser.add_argument("--max-dim", type=int, default=512)
    args = parser.parse_args()

    plan = generate_stencil_stroke_plan(args.image, args.max_dim, args.colors, args.min_area, args.spacing)

    import json

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(plan.to_dict(), f, indent=2)

    from .render import render_stroke_plan

    rendered = render_stroke_plan(plan)
    os.makedirs(os.path.dirname(args.preview) or ".", exist_ok=True)
    cv2.imwrite(args.preview, cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR))

    print(f"strokes: {len(plan.strokes)}  canvas: {plan.canvas_size}")
    print(f"wrote {args.out}")
    print(f"wrote {args.preview}")


if __name__ == "__main__":
    main()
