"""Calls Claude's vision capability to produce a RegionPlan for an image.
Requires real credentials (ANTHROPIC_API_KEY env var, or an `ant auth login`
profile) - this repo has neither configured, so this path is untested live
here. The request/response contract (schema.py + plan_to_strokes.py) is
tested against a fixture instead - see vla/test_fixture.py.
"""
from __future__ import annotations

import base64
import mimetypes

import anthropic

from .schema import RegionPlan

MODEL = "claude-opus-5"

SYSTEM_PROMPT = """You are the planning stage of a robotic painting system. \
A 7-DOF arm holding a physical brush will execute your plan on canvas - you are not \
choosing pixel colors, you are directing a painter's process: what to treat as one \
region, how coarse or fine to render it, and in what order to paint it (background \
washes before foreground detail is the usual painter's order, but follow the image).

Keep the region count small (roughly 3-8) - each region becomes a separate pass of \
the classical stroke generator, not an individually-authored stroke."""


def plan_regions(image_path: str, style_prompt: str | None = None, model: str = MODEL) -> RegionPlan:
    media_type = mimetypes.guess_type(image_path)[0] or "image/jpeg"
    with open(image_path, "rb") as f:
        image_b64 = base64.standard_b64encode(f.read()).decode("utf-8")

    user_text = "Plan how to paint this image."
    if style_prompt:
        user_text += f" Style guidance from the user: {style_prompt}"

    client = anthropic.Anthropic()
    response = client.messages.parse(
        model=model,
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": image_b64}},
                {"type": "text", "text": user_text},
            ],
        }],
        output_format=RegionPlan,
    )
    return response.parsed_output
