"""Physical-paint canvas model: what a brush stroke actually deposits, so the robot's
canvas looks painted instead of like a stamped digital image.

Per stroke (from the contact path the simulated arm actually traced):
  * footprint      - round brush, anti-aliased edge, round caps
  * bristle streaks - per-stroke random bristle density across the brush width
  * paint load     - the brush is loaded at a palette dip and runs down with painted
                     area; low load = thinner coverage (dry-brush), so dips matter
  * wet pick-up    - the brush picks up a little of the wet paint it drags through,
                     slightly tinting the rest of that load
  * impasto        - deposited paint adds height; with the linen weave of the canvas
                     this is lit (normal-mapped shading + a little sheen) for display

`albedo` (paint colour, unlit) is what a cross-polarised camera sees - the VLA's
observation. `render()` is the lit painting for display / the 3D canvas texture.
"""
from __future__ import annotations

import numpy as np
import cv2

CANVAS_PRIMER = (244, 240, 230)  # off-white primed linen


def capacity_px2(width: float, canvas_w: int) -> float:
    """Paint area (px^2) one brush load covers; scales with brush size and canvas res."""
    return (3000 + 600 * width) * (canvas_w / 1280) ** 2


def dip_schedule(strokes, canvas_w: int, n_wells: int = 8, reload_at: float = 0.8):
    """Decide where the robot goes back to the palette: on every colour change, and
    whenever the brush has used `reload_at` of its load. Returns per-stroke
    (dip_well or -1, load_at_stroke_start) and the well->colour history."""
    out, wells, lru = [], [None] * n_wells, list(range(n_wells))
    cur, used, cap = None, 0.0, 1.0
    for s in strokes:
        col = tuple(s["color"])
        w = s["width"]
        L = float(np.hypot(*np.subtract(s["path"][-1], s["path"][0])))
        area = L * w + w * w
        well = -1
        if col != cur or used + area > reload_at * cap:
            if col in wells:
                well = wells.index(col)
            else:
                well = lru[0]
                wells[well] = col
            lru.remove(well)
            lru.append(well)
            cur, used, cap = col, 0.0, capacity_px2(w, canvas_w)
        out.append((well, 1.0 - used / cap))
        used += area
    return out


def _linen(h, w, seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    weave = 0.5 * np.sin(x * 1.9) * np.sin(y * 0.35) + 0.5 * np.sin(y * 1.9) * np.sin(x * 0.35)
    noise = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 0.8)
    return weave * 0.6 + noise * 0.5


class PaintCanvas:
    def __init__(self, w: int, h: int, seed: int = 0):
        self.w, self.h = w, h
        self.albedo = np.empty((h, w, 3), np.float32)
        self.albedo[:] = CANVAS_PRIMER
        self.height = np.zeros((h, w), np.float32)
        self.weave = _linen(h, w, seed)
        self.rng = np.random.default_rng(seed + 1)
        self.brush = np.array(CANVAS_PRIMER, np.float32)
        self.load = 0.0

    # --- state for closed-loop passes ---
    def save(self, path):
        np.savez_compressed(path, albedo=self.albedo.astype(np.float16), height=self.height.astype(np.float16))

    @classmethod
    def load_state(cls, path, seed=0):
        d = np.load(path)
        h, w = d["height"].shape
        c = cls(w, h, seed)
        c.albedo[:] = d["albedo"].astype(np.float32)
        c.height[:] = d["height"].astype(np.float32)
        return c

    def dip(self, colour, load: float = 1.0):
        self.brush = np.asarray(colour, np.float32).copy()
        self.load = load

    def stroke(self, s: dict, pts: np.ndarray, load: float | None = None):
        """Deposit one stroke along the executed contact path `pts` (N,2 px)."""
        if len(pts) == 0:
            return
        if load is not None:
            self.load = load
        target = np.asarray(s["color"], np.float32)
        r = max(0.5, s["width"] / 2)
        p0, p1 = pts[0].astype(np.float64), pts[-1].astype(np.float64)
        x0 = int(max(0, np.floor(min(p0[0], p1[0]) - r - 2)))
        x1 = int(min(self.w, np.ceil(max(p0[0], p1[0]) + r + 3)))
        y0 = int(max(0, np.floor(min(p0[1], p1[1]) - r - 2)))
        y1 = int(min(self.h, np.ceil(max(p0[1], p1[1]) + r + 3)))
        if x1 <= x0 or y1 <= y0:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        d = p1 - p0
        L = float(np.hypot(*d))
        if L < 0.5:
            u = np.zeros_like(xx)
            v = np.hypot(xx - p0[0], yy - p0[1])
            dist = v
        else:
            t = d / L
            rx, ry = xx - p0[0], yy - p0[1]
            u = rx * t[0] + ry * t[1]
            v = -rx * t[1] + ry * t[0]
            uc = np.clip(u, 0, L)
            dist = np.hypot(rx - uc * t[0], ry - uc * t[1])
        foot = np.clip(r + 1.0 - dist, 0, 1)  # wet paint spreads ~0.5px past the bristles: no primer seams
        if r >= 1.5:
            n_b = max(4, int(2 * r / 1.3))  # bristle tufts across the brush
            prof = self.rng.uniform(0.55, 1.0, n_b + 2).astype(np.float32)
            idx = np.clip((v / (2 * r) + 0.5) * n_b, 0, n_b)
            streak = np.interp(idx.ravel(), np.arange(n_b + 2), prof).reshape(idx.shape)
            run = np.clip(self.load - u / max(L, 1) * 0.15, 0, 1)  # brush runs down along the stroke
            # oil paint is nearly opaque: streaks/dry-brush only thin it a little (the
            # bristle marks mostly show in the relief, not as primer showing through)
            cov = np.clip((0.9 + 0.1 * np.sqrt(run)) * (0.96 + 0.08 * streak), 0, 1)
        else:
            streak = np.ones_like(foot)
            cov = 0.96 + 0.04 * np.sqrt(max(self.load, 0))
        # glazes / imprimatura are thin transparent paint: the layer below shows through
        op = float(s.get("opacity", 1.0))
        a = (foot * cov * 0.99 * op)[..., None]
        under = self.albedo[y0:y1, x0:x1]
        # wet pick-up: brush paint drifts toward the wet paint it is dragged through
        if a.sum() > 0:
            mean_under = (under * a).sum((0, 1)) / a.sum()
            self.brush += (mean_under - self.brush) * min(0.01, 0.0002 * float(a.sum()) / max(r, 1))
        paint = 0.94 * target + 0.06 * self.brush
        self.albedo[y0:y1, x0:x1] = under * (1 - a) + paint * a
        # new paint covers the old surface: height moves toward this stroke's own body
        # (ridged by its bristles) instead of piling up dab on dab
        hs = self.height[y0:y1, x0:x1]
        body = (0.25 + 0.06 * min(r, 12)) * (0.5 + 0.5 * streak) if r >= 1.5 else 0.15
        body = body * op if op < 1 else body  # a glaze is a thin film, not impasto
        self.height[y0:y1, x0:x1] = hs * (1 - 0.8 * a[..., 0]) + a[..., 0] * body
        self.load = max(0.0, self.load - (L * 2 * r + 4 * r * r) / capacity_px2(2 * r, self.w))

    def albedo_u8(self) -> np.ndarray:
        return np.clip(self.albedo, 0, 255).astype(np.uint8)

    def render(self, relief: float = 1.0) -> np.ndarray:
        """Lit painting: impasto + linen weave normal-mapped under a raking key light."""
        H = cv2.GaussianBlur(self.height, (0, 0), 0.7) + self.weave * 0.25
        gx = cv2.Sobel(H, cv2.CV_32F, 1, 0, ksize=3) * 0.35 * relief
        gy = cv2.Sobel(H, cv2.CV_32F, 0, 1, ksize=3) * 0.35 * relief
        inv = 1 / np.sqrt(gx * gx + gy * gy + 1)
        lx, ly, lz = -0.45, -0.55, 0.70
        ndl = (-gx * lx - gy * ly + lz) * inv
        shade = 1 + 0.45 * (ndl / lz - 1)
        hx, hy, hz = lx, ly, lz + 1
        hn = np.sqrt(hx * hx + hy * hy + hz * hz)
        spec = np.clip((-gx * hx - gy * hy + hz) * inv / hn, 0, 1) ** 40
        wet = np.clip(self.height / 3, 0, 1)
        out = self.albedo * shade[..., None] + (spec * wet * 22)[..., None]
        return np.clip(out, 0, 255).astype(np.uint8)
