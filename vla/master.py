"""The old-master (Leonardo / sfumato) layered process, as shown in "How To Paint Sfumato
Like Leonardo Da Vinci" (Richard Barton Studio, CC BY, youtu.be/YHHx7ckz7V8), whose
stratigraphy follows de Viguerie et al. 2010 and Sustic 2014:

    imprimatura + drawing -> brown (umber) underpainting -> flesh/colour underpainting
    -> colour glaze + scumbled lights (repeated, smaller and smaller) -> dark glazes

STAGES gives, per layer, how the canvas should look after it (a teacher for photos the
painters never painted) and how the robot lays it: opacity (glaze vs body paint),
which areas it may touch, palette size and brush size.
"""
from __future__ import annotations

import cv2
import numpy as np

MASTER_PHRASES = [
    "paint it like Leonardo da Vinci, layer by layer",
    "old master portrait: underpainting, glazes, sfumato",
    "paint with a brown underpainting first, then glaze the colour",
    "sfumato, soft edges, built up in thin layers",
    "classical oil portrait, imprimatura then umber underpainting then glazes",
    "paint it the way the old masters did",
]

IMPRIMATURA = np.array([196, 158, 116], np.float32)  # transparent warm ochre ground
UMBER_DARK = np.array([52, 34, 22], np.float32)       # raw/burnt umber shadow

# name, blur (fraction of the long side), palette k, opacity, region
#   region: "all" | "lights" (only where the canvas is darker than the target: scumble)
#           | "darks" (only where the canvas is lighter than the target: shadow glaze)
STAGES = [
    ("imprimatura", 0.0, 1, 0.55, "all"),
    ("umber underpainting", 0.012, 10, 0.9, "all"),
    ("colour underpainting", 0.008, 24, 0.85, "all"),
    ("glaze 1", 0.004, 64, 0.5, "all"),
    ("scumble 1", 0.004, 64, 0.9, "lights"),
    ("glaze 2", 0.0015, 128, 0.5, "all"),
    ("scumble 2", 0.0015, 128, 0.9, "lights"),
    ("dark glazes", 0.0, 128, 0.6, "darks"),
]


def _blur(img, frac, side=None):
    s = frac * (side or max(img.shape[:2]))
    return cv2.GaussianBlur(img, (0, 0), s) if s > 0.3 else img


def umber(src):
    """Monochrome value study in umber over the ochre ground (the brown underpainting)."""
    lum = cv2.cvtColor(src.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    t = np.clip(lum * 1.1, 0, 1)[..., None]  # light areas are left as ground, darks in umber
    return UMBER_DARK * (1 - t) + IMPRIMATURA * t


def stage_image(src, k, side=None):
    """What the canvas looks like after layer k (k = -1: blank primed canvas). `side` is
    the long side of the full picture when `src` is a crop of it."""
    src = src.astype(np.float32)
    if k < 0:
        return np.full_like(src, 255)
    name, blur, *_ = STAGES[k]
    if name == "imprimatura":
        return np.broadcast_to(0.45 * 255 + 0.55 * IMPRIMATURA, src.shape).copy()
    if name == "umber underpainting":
        return _blur(umber(src), blur, side)
    if name == "colour underpainting":
        # muted colour over the value study (the "pink layer"): chroma comes up later
        c = _blur(src, blur, side)
        g = cv2.cvtColor(c.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)[..., None]
        return 0.6 * c + 0.4 * (0.5 * g + 0.5 * _blur(umber(src), blur, side))
    return _blur(src, blur, side)


def region_mask(canvas, target, region, thr=10):
    d = target.astype(np.float32).mean(2) - canvas.astype(np.float32).mean(2)
    if region == "lights":
        return d > thr
    if region == "darks":
        return d < -thr
    return np.abs(target.astype(int) - canvas.astype(int)).max(2) > thr
