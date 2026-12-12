"""CLI entrypoint for the Phase 1 classical bootstrap pipeline.

    python -m stroke_plan.cli <image> [--out out/stroke_plan.json] [--preview out/preview.png]
"""
from __future__ import annotations

import argparse
import json
import os

import cv2

from .generator import generate_stroke_plan
from .render import fidelity_score, render_stroke_plan


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a classical CV stroke plan for an image.")
    parser.add_argument("image", help="Path to the input image.")
    parser.add_argument("--out", default="out/stroke_plan.json", help="Where to write the stroke plan JSON.")
    parser.add_argument("--preview", default="out/preview.png", help="Where to write the rendered preview.")
    parser.add_argument("--max-dim", type=int, default=512, help="Max canvas dimension in pixels.")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed for stroke placement.")
    args = parser.parse_args()

    plan = generate_stroke_plan(args.image, max_canvas_dim=args.max_dim, seed=args.seed)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(plan.to_dict(), f, indent=2)

    rendered = render_stroke_plan(plan)
    os.makedirs(os.path.dirname(args.preview) or ".", exist_ok=True)
    cv2.imwrite(args.preview, cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR))

    w, h = plan.canvas_size
    reference_bgr = cv2.imread(args.image)
    reference_bgr = cv2.resize(reference_bgr, (w, h), interpolation=cv2.INTER_AREA)
    reference_rgb = cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2RGB)
    score = fidelity_score(rendered, reference_rgb)

    print(f"strokes generated : {len(plan.strokes)}")
    print(f"canvas size        : {w}x{h}")
    print(f"fidelity (placeholder MSE-based, 1.0=identical): {score:.3f}")
    print(f"wrote               : {args.out}")
    print(f"wrote               : {args.preview}")


if __name__ == "__main__":
    main()
