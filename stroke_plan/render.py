"""Render a StrokePlan back into a raster image, and score it against a
reference. This is a deliberately simple prototype of the "stroke-fidelity
metric" the architecture plan flags as its single highest-risk piece
(section 6) and recommends prototyping early — this is that first pass.
A perceptual metric (SSIM/LPIPS) is a reasonable later upgrade once this
is wired into the RL reward.
"""
from __future__ import annotations

import cv2
import numpy as np

from .schema import StrokePlan


def render_stroke_plan(plan: StrokePlan, background: tuple[int, int, int] = (255, 255, 255)) -> np.ndarray:
    w, h = plan.canvas_size
    canvas = np.full((h, w, 3), background, dtype=np.float32)

    for stroke in plan.strokes:
        mask = np.zeros((h, w), dtype=np.uint8)
        pts = np.array(stroke.path, dtype=np.int32)
        radius = max(1, int(round(stroke.width / 2)))
        if len(pts) == 1:
            cv2.circle(mask, tuple(pts[0]), radius, 255, -1, lineType=cv2.LINE_AA)
        else:
            cv2.polylines(mask, [pts], False, 255, thickness=radius * 2, lineType=cv2.LINE_AA)
            for p in (pts[0], pts[-1]):
                cv2.circle(mask, tuple(p), radius, 255, -1, lineType=cv2.LINE_AA)

        alpha = (mask.astype(np.float32) / 255.0 * stroke.opacity)[..., None]
        color = np.array(stroke.color, dtype=np.float32)
        canvas = canvas * (1 - alpha) + color * alpha

    return np.clip(canvas, 0, 255).astype(np.uint8)


def fidelity_score(rendered_rgb: np.ndarray, reference_rgb: np.ndarray) -> float:
    """Placeholder fidelity metric in [0, 1] (1 = pixel-identical): 1 minus
    normalized MSE. Crude but cheap — good enough to sanity-check the
    classical pipeline; not intended as the final RL reward signal.
    """
    if rendered_rgb.shape != reference_rgb.shape:
        reference_rgb = cv2.resize(reference_rgb, (rendered_rgb.shape[1], rendered_rgb.shape[0]))
    diff = rendered_rgb.astype(np.float64) - reference_rgb.astype(np.float64)
    mse = float(np.mean(diff**2))
    return 1.0 - mse / (255.0**2)
