"""Bold, high-contrast stencil-style rendering — a genuinely different
technique from generator.py's soft painterly brush strokes. Quantizes the
image to a handful of flat colors (k-means) and fills each contiguous
region as a solid shape with clean edges, instead of growing soft
gradient-following strokes. Not wired into the Stroke/StrokePlan schema
(a filled region isn't a brush path) — this is a separate 2D-rendering
experiment to nail a visual target before deciding how region-fills would
map to actual brush strokes for physical execution (e.g. dense hatching
inside each region — not implemented here).

    python -m stroke_plan.stencil <image> [--colors 5] [--min-area 40]
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np


def generate_stencil(image_path: str, max_dim: int = 512, n_colors: int = 5, min_area: int = 40):
    bgr = cv2.imread(image_path)
    if bgr is None:
        raise FileNotFoundError(image_path)
    h, w = bgr.shape[:2]
    scale = max_dim / max(h, w)
    if scale < 1.0:
        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    canvas_h, canvas_w = bgr.shape[:2]

    # Smooth away photo/canvas texture noise while keeping major edges,
    # or k-means fragments into thousands of tiny speckled regions.
    smoothed = cv2.bilateralFilter(bgr, d=9, sigmaColor=60, sigmaSpace=60)
    smoothed = cv2.bilateralFilter(smoothed, d=9, sigmaColor=60, sigmaSpace=60)

    samples = smoothed.reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, labels, centers = cv2.kmeans(samples, n_colors, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
    labels = labels.reshape(canvas_h, canvas_w)
    centers = centers.astype(np.uint8)

    # Largest regions (background) filled first, smallest (fine detail) last.
    order = sorted(range(n_colors), key=lambda i: -np.sum(labels == i))

    regions = []
    for cluster_idx in order:
        mask = (labels == cluster_idx).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        color = tuple(int(c) for c in centers[cluster_idx][::-1])  # BGR -> RGB
        for cnt in contours:
            if cv2.contourArea(cnt) < min_area:
                continue
            eps = 0.003 * cv2.arcLength(cnt, True)
            simplified = cv2.approxPolyDP(cnt, eps, True)
            regions.append({"color": color, "points": simplified.reshape(-1, 2).tolist()})

    return regions, (canvas_w, canvas_h)


def render_stencil(regions, canvas_size, background=(255, 255, 255)) -> np.ndarray:
    w, h = canvas_size
    canvas = np.full((h, w, 3), background, dtype=np.uint8)
    for region in regions:
        pts = np.array(region["points"], dtype=np.int32)
        if len(pts) < 3:
            continue
        cv2.fillPoly(canvas, [pts], region["color"])
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Bold stencil-style rendering (posterize + flat-fill regions).")
    parser.add_argument("image")
    parser.add_argument("--out", default="out/stencil_preview.png")
    parser.add_argument("--colors", type=int, default=5)
    parser.add_argument("--min-area", type=int, default=40)
    parser.add_argument("--max-dim", type=int, default=512)
    args = parser.parse_args()

    regions, canvas_size = generate_stencil(args.image, args.max_dim, args.colors, args.min_area)
    rendered = render_stencil(regions, canvas_size)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    cv2.imwrite(args.out, cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR))
    print(f"regions: {len(regions)}  colors: {args.colors}  canvas: {canvas_size}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
