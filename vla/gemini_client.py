"""Calls the Gemini API (free tier, no cost) for region planning — the same
interface as vla/client.py's Claude-based plan_regions(), so paint_image.py
can use whichever backend has credentials without caring which one ran.
Chosen because there's no paid ANTHROPIC_API_KEY in this environment;
Google AI Studio's free tier (aistudio.google.com) gives real, ongoing free
access to Gemini Flash, not just trial credits.

Retries on 503 (transient "model overloaded") — confirmed this happens
under normal use, not just occasionally; not retrying on other errors,
those are real failures worth surfacing.
"""
from __future__ import annotations

import os
import time

from google import genai
from google.genai import types
from google.genai.errors import ServerError
from PIL import Image

from .schema import RegionPlan

MODEL = "gemini-flash-latest"

SYSTEM_PROMPT = """You are the planning stage of a robotic painting system. \
A 7-DOF arm holding a physical brush will execute your plan on canvas - you are not \
choosing pixel colors, you are directing a painter's process: what to treat as one \
region, how coarse or fine to render it, and in what order to paint it (background \
washes before foreground detail is the usual painter's order, but follow the image).

Keep the region count small (roughly 3-8) - each region becomes a separate pass of \
the classical stroke generator, not an individually-authored stroke."""


def plan_regions(image_path: str, style_prompt: str | None = None, max_retries: int = 4) -> RegionPlan:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GEMINI_KEY")
    if not api_key:
        raise RuntimeError("No GEMINI_API_KEY (or GEMINI_KEY) set in the environment.")

    client = genai.Client(api_key=api_key)
    img = Image.open(image_path)
    img.thumbnail((768, 768))

    user_text = "Plan how to paint this image."
    if style_prompt:
        user_text += f" Style guidance from the user: {style_prompt}"

    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=[img, user_text],
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    response_schema=RegionPlan,
                    # Confirmed directly (app.py's classify_intent_gemini hit the exact
                    # same bug): the google-genai client has no default timeout, so a
                    # stalled connection hangs forever instead of erroring. This call is
                    # heavier (vision + structured output, not just text) and measured
                    # ~2min on a real successful run, so the bound is generous - still
                    # finite is what matters here, not fast.
                    http_options=types.HttpOptions(timeout=90_000),
                ),
            )
            return response.parsed
        except ServerError as exc:
            last_error = exc
            if "503" not in str(exc) and "UNAVAILABLE" not in str(exc):
                raise
            time.sleep(2 ** attempt * 2)
    raise RuntimeError(f"Gemini API still unavailable after {max_retries} retries") from last_error
