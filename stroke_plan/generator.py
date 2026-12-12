"""Phase 1 — classical bootstrap stroke-plan generator.

Converts an input image into an ordered list of brush strokes using a
coarse-to-fine painterly-rendering approach (Hertzmann-style): for each
"layer" (brush size), lay a jittered grid of candidate stroke seeds over
the canvas, and at each seed grow a short stroke by marching perpendicular
to the local image gradient (i.e. along the edge, not across it), stopping
when the stroke wanders off the seed color or hits the canvas edge. Coarser
layers run first and paint everywhere; finer layers only add strokes where
the coarse result doesn't yet match the reference image, which naturally
produces a background-to-detail stroke order.

This has no dependency on any robot/VLM/RL component — its only job is to
produce the stroke_plan.json contract (see schema.py) that later phases
consume, and to serve as the fallback + initial VLA fine-tuning label
source described in the architecture plan.
"""
from __future__ import annotations

import cv2
import numpy as np

from .schema import Stroke, StrokePlan

# (brush_radius_px, grid_step_px) per layer, coarse first.
DEFAULT_LAYERS: tuple[tuple[int, int], ...] = ((16, 22), (9, 12), (4, 6))
COLOR_MATCH_THRESHOLD = 38.0  # max per-stroke color drift (0-255 scale) before stopping growth
LAYER_ERROR_THRESHOLD = 26.0  # min canvas-vs-reference error to justify a stroke in later layers


def _load_and_resize(image_path: str, max_dim: int) -> np.ndarray:
    bgr = cv2.imread(image_path)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    h, w = bgr.shape[:2]
    scale = max_dim / max(h, w)
    if scale < 1.0:
        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)


def _grow_stroke(
    seed: np.ndarray,
    ref: np.ndarray,
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    radius: float,
    max_len: int,
    rng: np.random.Generator,
    use_seed_color: bool = False,
) -> tuple[list[tuple[float, float]], tuple[int, int, int]]:
    h, w = ref.shape[:2]
    seed_color = ref[int(seed[1]), int(seed[0])].copy()
    step = max(1.5, radius * 0.6)

    def perpendicular(pos: np.ndarray, prev_dir: np.ndarray | None) -> np.ndarray:
        xi, yi = int(np.clip(pos[0], 0, w - 1)), int(np.clip(pos[1], 0, h - 1))
        gx, gy = grad_x[yi, xi], grad_y[yi, xi]
        if abs(gx) < 1e-3 and abs(gy) < 1e-3:
            angle = rng.uniform(0, 2 * np.pi)
            d = np.array([np.cos(angle), np.sin(angle)])
        else:
            d = np.array([-gy, gx])
            d /= np.linalg.norm(d) + 1e-8
        if prev_dir is not None and np.dot(d, prev_dir) < 0:
            d = -d
        return d

    def march(start: np.ndarray, direction_sign: float) -> list[tuple[float, float]]:
        pts: list[tuple[float, float]] = []
        pos = start.astype(np.float64).copy()
        prev_dir = None
        for _ in range(max_len):
            d = perpendicular(pos, prev_dir) * direction_sign
            prev_dir = d if direction_sign > 0 else -d
            pos = pos + d * step
            if not (0 <= pos[0] < w and 0 <= pos[1] < h):
                break
            xi, yi = int(pos[0]), int(pos[1])
            if np.linalg.norm(ref[yi, xi] - seed_color) > COLOR_MATCH_THRESHOLD:
                break
            pts.append((pos[0], pos[1]))
        return pts

    forward = march(seed, 1.0)
    backward = march(seed, -1.0)
    path = list(reversed(backward)) + [(float(seed[0]), float(seed[1]))] + forward

    if use_seed_color:
        # The path-mean below was assumed safe for fine layers too ("fine layers keep
        # strokes short") - true for ordinary subtle-gradient detail, but wrong for a
        # tiny, extreme-contrast point feature (e.g. a ~3px pupil): confirmed directly,
        # even a 1-2 step path averaging in just one adjacent skin-tone sample pulled a
        # true near-black seed pixel's reported color to mid-gray, so the "detected"
        # stroke still rendered as a faint smudge instead of a dark mark. Use the
        # single sampled seed pixel - exactly where the dense fine-layer grid placed
        # it - undiluted by whatever the short path wandered across.
        return path, tuple(int(c) for c in seed_color)

    # Report the mean color actually along the path, not just the seed
    # pixel — matters more once strokes get long relative to local color
    # variation (fine layers keep strokes short, so this mainly helps
    # coarser layers whose strokes cross subtler gradients).
    samples = [ref[int(np.clip(y, 0, h - 1)), int(np.clip(x, 0, w - 1))] for x, y in path]
    mean_color = np.mean(samples, axis=0) if samples else seed_color
    return path, tuple(int(c) for c in mean_color)


def generate_stroke_plan(
    image_path: str,
    max_canvas_dim: int = 512,
    layers: tuple[tuple[int, int], ...] = DEFAULT_LAYERS,
    seed: int = 0,
) -> StrokePlan:
    ref = _load_and_resize(image_path, max_canvas_dim)
    h, w = ref.shape[:2]
    canvas = np.full_like(ref, 255.0)
    rng = np.random.default_rng(seed)

    strokes: list[Stroke] = []
    stroke_id = 0
    coarsest_radius = layers[0][0]

    for layer_idx, (radius, grid_step) in enumerate(layers):
        # Below radius 4, drop to a much lighter blur (was the same max(radius*0.5, 1.0)
        # formula used at every scale). Confirmed directly this was erasing small,
        # high-contrast marks (e.g. a ~3px pupil) before the generator could ever see
        # them: even at the finest default radius (2px), sigma=1.0 was enough to smooth
        # a pupil's near-black value into the surrounding skin tone in both the
        # seed/growth sampling and the patch-error comparison below, so no stroke was
        # ever triggered near it - not a budget problem, a visibility problem. Radius
        # >=4 is untouched (same formula as before) since that's broad-area/medium
        # detail work already validated all session and not where this bug showed up.
        sigma = max(radius * 0.5, 1.0) if radius >= 4 else radius * 0.25
        blurred = cv2.GaussianBlur(ref, (0, 0), sigmaX=sigma)
        gray = cv2.cvtColor(blurred.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=5)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=5)
        max_len = max(3, int(radius * 1.3))

        ys = np.arange(grid_step / 2, h, grid_step)
        xs = np.arange(grid_step / 2, w, grid_step)
        seeds = [(x, y) for y in ys for x in xs]
        rng.shuffle(seeds)

        for sx, sy in seeds:
            jx = sx + rng.uniform(-grid_step / 2, grid_step / 2)
            jy = sy + rng.uniform(-grid_step / 2, grid_step / 2)
            jx, jy = np.clip(jx, 0, w - 1), np.clip(jy, 0, h - 1)

            if layer_idx > 0:
                x0, x1 = int(max(0, jx - radius)), int(min(w, jx + radius + 1))
                y0, y1 = int(max(0, jy - radius)), int(min(h, jy + radius + 1))
                patch_diff = np.abs(canvas[y0:y1, x0:x1] - blurred[y0:y1, x0:x1])
                # Mean patch error (below) is the right, stable signal for a
                # broad/medium patch, but it dilutes a tiny high-contrast feature: a
                # single fully-mismatched pixel (a pupil) inside an otherwise-matching
                # 5x5 patch averages out to well under threshold even though that one
                # pixel is exactly the detail this layer exists to catch - confirmed
                # directly from a real stroke plan (2,397 strokes touched the face
                # region, zero were near-black). Use the patch's max error instead at
                # the finest radii, where a single standout pixel is the signal, not
                # noise to average away.
                patch_err = patch_diff.max() if radius < 4 else patch_diff.mean()
                # Scale the trigger threshold down with brush radius: a
                # radius-2 detail layer should react to much smaller
                # residual error than a radius-16 background layer, or it
                # never fires because the coarse layers already satisfied
                # the coarse threshold — confirmed directly (a 5-layer
                # extension down to radius 2 barely changed stroke count
                # or fidelity score until this was added).
                layer_threshold = LAYER_ERROR_THRESHOLD * (radius / coarsest_radius)
                if patch_err < layer_threshold:
                    continue

            path, color = _grow_stroke(
                np.array([jx, jy]), blurred, grad_x, grad_y, radius, max_len, rng,
                use_seed_color=radius < 4,
            )
            if layer_idx > 0 and radius < 4:
                # The trigger above fires on the max error anywhere in the x0:x1,y0:y1
                # patch, but the exact (jittered, float-truncated) seed coordinate is
                # often a pixel or two away from that actual standout point - confirmed
                # directly: a real pupil triggered refinement correctly but the sampled
                # seed seed_color still came back mid-gray, not black. Resample the
                # darkest pixel in that same patch so the stroke's color matches
                # whatever feature actually triggered it, not an adjacent lighter one.
                patch = blurred[y0:y1, x0:x1].reshape(-1, 3)
                color = tuple(int(c) for c in patch[np.argmin(patch.sum(axis=1))])
            if len(path) < 2:
                continue

            stroke = Stroke(
                id=stroke_id,
                type="brush",
                path=path,
                color=color,
                width=radius * 2,
                # Was 0.9/0.95 (layer 0 / later layers) - every stroke semi-transparently
                # blended into whatever was underneath it (canvas = canvas*(1-a) + color*a
                # in both this module's own working-canvas compositing and every downstream
                # renderer that reads this field: render.py, rl/paint_with_policy_video.py,
                # sim/paint_canvas.py). With hundreds of overlapping strokes per layer, that
                # compounds into a soft, washed-out blend - real alpha-blending math, not a
                # bug, but the wrong look for a precise/pencil-like result. Full opacity
                # makes each stroke a decisive, fully-covering mark like a real brush
                # dab/pencil stroke instead of a translucent wash.
                opacity=1.0,
            )
            strokes.append(stroke)
            stroke_id += 1

            # Paint onto the working canvas so later strokes (this layer and
            # the next) can see what's already covered.
            mask = np.zeros((h, w), dtype=np.uint8)
            pts = np.array(path, dtype=np.int32)
            cv2.polylines(mask, [pts], False, 255, thickness=max(1, int(stroke.width)), lineType=cv2.LINE_AA)
            alpha = (mask.astype(np.float32) / 255.0 * stroke.opacity)[..., None]
            canvas = canvas * (1 - alpha) + np.array(color, dtype=np.float32) * alpha

    return StrokePlan(source_image=image_path, canvas_size=(w, h), strokes=strokes)
