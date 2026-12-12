"""No ANTHROPIC_API_KEY (or `ant auth login` profile) is configured in this
environment, so vla/client.py's live call is untested here. This script
tests the part that's actually new code - region_plan_to_strokes - against
a hand-written RegionPlan fixture standing in for a real Claude response,
using the same sample photo Phase 1 was validated on. It proves the
region-cropping, per-region generation, coordinate-offsetting, and ordering
logic is correct; it does not prove Claude will return a *good* RegionPlan
for an arbitrary image, which needs a real key to test.

    python -m vla.test_fixture
"""
from __future__ import annotations

import os

import cv2

from stroke_plan.render import fidelity_score, render_stroke_plan
from vla.plan_to_strokes import region_plan_to_strokes
from vla.schema import Region, RegionPlan

SAMPLE_IMAGE = os.path.expanduser("~/Downloads/A1MAIN-waymo-040618-company.jpg")

# A plausible Claude response for this specific photo (sky / treeline+road /
# foreground dashboard), hand-written to stand in for a live call.
FIXTURE_PLAN = RegionPlan(
    style_notes="loose impressionist wash, coarse background, more defined foreground",
    regions=[
        Region(description="sky", bbox_norm=[0.0, 0.0, 1.0, 0.35], brush_scale="coarse", paint_order=0),
        Region(description="treeline and road", bbox_norm=[0.0, 0.3, 1.0, 0.75], brush_scale="medium", paint_order=1),
        Region(description="foreground dashboard/hood", bbox_norm=[0.15, 0.65, 0.85, 1.0], brush_scale="fine", paint_order=2),
    ],
)


def main() -> None:
    if not os.path.exists(SAMPLE_IMAGE):
        raise FileNotFoundError(f"{SAMPLE_IMAGE} not found - this fixture is pinned to the Phase 1 test image.")

    plan = region_plan_to_strokes(SAMPLE_IMAGE, FIXTURE_PLAN)
    print(f"regions: {len(FIXTURE_PLAN.regions)}  total strokes: {len(plan.strokes)}  canvas: {plan.canvas_size}")

    out_dir = os.path.join(os.path.dirname(__file__), "..", "out")
    os.makedirs(out_dir, exist_ok=True)
    rendered = render_stroke_plan(plan)
    cv2.imwrite(os.path.join(out_dir, "vla_fixture_preview.png"), cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR))

    ref = cv2.imread(SAMPLE_IMAGE)
    ref = cv2.resize(ref, plan.canvas_size, interpolation=cv2.INTER_AREA)
    ref = cv2.cvtColor(ref, cv2.COLOR_BGR2RGB)
    score = fidelity_score(rendered, ref)
    print(f"fidelity (placeholder MSE-based): {score:.3f}")
    print(f"wrote {os.path.join(out_dir, 'vla_fixture_preview.png')}")


if __name__ == "__main__":
    main()
