"""End-to-end entry point: give it any image, the robot draws it.

Pipeline: image -> VLA region plan (Claude if ANTHROPIC_API_KEY/`ant auth`
is set, else Gemini if GEMINI_API_KEY is set - Google AI Studio's free
tier, no cost - else the classical Phase 1 generator as a fallback) ->
stroke plan -> physical execution through the full MuJoCo/IK pipeline,
using the trained RL contact policy if one exists, else the fixed
heuristic.

    python paint_image.py <image_path> [--style "loose impressionist"] [--strokes 20]

Set GEMINI_API_KEY (get one free at aistudio.google.com) for VLA-guided
planning at no cost. Claude (ANTHROPIC_API_KEY / `ant auth login`) is
tried first if present, but neither is required - the classical fallback
always works with zero setup.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import cv2

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))


def choose_vla_backend() -> str | None:
    """Returns 'claude', 'gemini', or None (classical fallback)."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "claude"
    try:
        result = subprocess.run(["ant", "auth", "status"], capture_output=True, timeout=10)
        if result.returncode == 0:
            return "claude"
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GEMINI_KEY"):
        return "gemini"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Give it an image, the robot draws it.")
    parser.add_argument("image")
    parser.add_argument("--style", default=None, help="optional style guidance, passed to the VLA if it runs")
    parser.add_argument("--strokes", type=int, default=20, help="how many of the generated strokes to physically execute")
    parser.add_argument("--out-plan", default="pipeline_stroke_plan.json")
    parser.add_argument("--model", default="out/contact_policy_ppo.zip")
    args = parser.parse_args()

    out_dir = os.path.join(REPO_ROOT, "out")
    os.makedirs(out_dir, exist_ok=True)

    backend = choose_vla_backend()
    if backend == "claude":
        print("ANTHROPIC_API_KEY / ant auth found -- using Claude vision for region planning.")
        from vla.client import plan_regions
        from vla.plan_to_strokes import region_plan_to_strokes
    elif backend == "gemini":
        print("GEMINI_API_KEY found -- using Gemini (free tier) for region planning.")
        from vla.gemini_client import plan_regions
        from vla.plan_to_strokes import region_plan_to_strokes
    else:
        print("No VLA credentials found (checked ANTHROPIC_API_KEY, ant auth, GEMINI_API_KEY).")
        print("Falling back to the classical Phase 1 pipeline (stroke_plan.generator).")
        print("To enable VLA-guided planning for free: get a key at aistudio.google.com and set GEMINI_API_KEY.")

    if backend is not None:
        region_plan = plan_regions(args.image, style_prompt=args.style)
        plan = region_plan_to_strokes(args.image, region_plan)
        print(f"region plan: {len(region_plan.regions)} regions -> {len(plan.strokes)} strokes")
    else:
        from stroke_plan.generator import generate_stroke_plan

        plan = generate_stroke_plan(args.image, max_canvas_dim=512)
        print(f"classical plan: {len(plan.strokes)} strokes")

    plan_filename = os.path.basename(args.out_plan)
    with open(os.path.join(out_dir, plan_filename), "w") as f:
        json.dump(plan.to_dict(), f, indent=2)
    print(f"wrote {os.path.join('out', plan_filename)}")

    from stroke_plan.render import render_stroke_plan

    preview = render_stroke_plan(plan)
    cv2.imwrite(os.path.join(out_dir, "pipeline_preview.png"), cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))
    print("wrote out/pipeline_preview.png (2D simulated preview)")

    n = min(args.strokes, len(plan.strokes))
    model_path = os.path.join(REPO_ROOT, args.model)
    if os.path.exists(model_path):
        print(f"physically executing {n} strokes with the trained contact policy ({args.model})...")
        cmd = [sys.executable, "-m", "rl.paint_with_policy", str(n), args.model, plan_filename]
        result_file = "paint_with_policy_result.png"
    else:
        print(f"no trained policy at {args.model} -- physically executing {n} strokes with the fixed heuristic...")
        cmd = [sys.executable, "-m", "sim.paint_canvas", str(n), plan_filename]
        result_file = "paint_canvas_multi_stroke.png"
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)
    print(f"done -- see out/{result_file} for the physically painted result.")


if __name__ == "__main__":
    main()
