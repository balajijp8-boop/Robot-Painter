"""Bridges Phase 2's RegionPlan to Phase 1's classical stroke generator:
runs the generator once per region (cropped to that region's bounding box,
with layer parameters derived from its brush_scale), offsets each region's
stroke coordinates back into full-canvas space, and concatenates in
paint_order. Phase 1's generator itself is untouched - this composes with
it rather than modifying it.
"""
from __future__ import annotations

import os
import tempfile

import cv2

from stroke_plan.generator import generate_stroke_plan
from stroke_plan.schema import Stroke, StrokePlan

from .schema import RegionPlan

BRUSH_SCALE_LAYERS = {
    "coarse": ((18, 26),),
    "medium": ((10, 14), (5, 7)),
    "fine": ((4, 6), (2, 3)),
}


def region_plan_to_strokes(
    image_path: str, region_plan: RegionPlan, max_canvas_dim: int = 512, seed: int = 0
) -> StrokePlan:
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(image_path)
    h, w = img_bgr.shape[:2]
    scale = max_canvas_dim / max(h, w)
    if scale < 1.0:
        img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    canvas_h, canvas_w = img_bgr.shape[:2]

    all_strokes: list[Stroke] = []
    next_id = 0

    with tempfile.TemporaryDirectory(prefix="robot_painter_region_") as tmp_dir:
        for region_idx, region in enumerate(sorted(region_plan.regions, key=lambda r: r.paint_order)):
            x0, y0, x1, y1 = region.bbox_norm
            px0 = max(0, min(canvas_w, int(x0 * canvas_w)))
            py0 = max(0, min(canvas_h, int(y0 * canvas_h)))
            px1 = max(0, min(canvas_w, int(x1 * canvas_w)))
            py1 = max(0, min(canvas_h, int(y1 * canvas_h)))
            if px1 - px0 < 8 or py1 - py0 < 8:
                continue  # too small for a whole generator pass

            crop = img_bgr[py0:py1, px0:px1]
            crop_path = os.path.join(tmp_dir, f"region_{region_idx}.png")
            cv2.imwrite(crop_path, crop)

            layers = BRUSH_SCALE_LAYERS[region.brush_scale]
            region_plan_strokes = generate_stroke_plan(
                crop_path, max_canvas_dim=max(px1 - px0, py1 - py0), layers=layers, seed=seed + region_idx
            )

            for s in region_plan_strokes.strokes:
                offset_path = [(x + px0, y + py0) for x, y in s.path]
                all_strokes.append(
                    Stroke(id=next_id, type=s.type, path=offset_path, color=s.color, width=s.width, opacity=s.opacity)
                )
                next_id += 1

    return StrokePlan(source_image=image_path, canvas_size=(canvas_w, canvas_h), strokes=all_strokes)
