"""Full-resolution 1:1 stroke planner for flat-colour images (cartoons, vector art).

Quantizes the image to a palette, then fills every colour region with brush
strokes, coarse to fine: at each brush radius, stroke centres are restricted to
the region eroded by that radius, so a stroke never paints outside its own
region. Each pass only lays strokes where pixels are still unpainted, and the
last pass (1px brush) mops up whatever is left, so the plan covers every pixel
at native resolution. Output is a normal StrokePlan.

    python -m stroke_plan.vector_paint <image> [--colors 24] [--out out/vector_plan.json]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import cv2
import numpy as np

from .schema import Stroke, StrokePlan

MEDIAN_K = 3  # photo label-map cleanup; 5 merges more fragments but visibly smears faces
RADII = (40, 20, 10, 5, 3, 2, 1, 0)  # brush radius in px; stroke width = 2r+1


def _disk(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def quantize(img_rgb: np.ndarray, k: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    flat = img_rgb.reshape(-1, 3).astype(np.float32)
    sample = flat[rng.choice(len(flat), min(200_000, len(flat)), replace=False)]
    cv2.setRNGSeed(seed)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.2)
    _, _, centers = cv2.kmeans(sample, k, None, crit, 4, cv2.KMEANS_PP_CENTERS)
    return _snap(img_rgb, np.clip(np.round(centers), 0, 255).astype(np.uint8))


def _snap(img_rgb: np.ndarray, palette: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat = img_rgb.reshape(-1, 3).astype(np.float32)
    centers = palette.astype(np.float32)
    labels = np.empty(len(flat), dtype=np.int32)
    c2 = (centers**2).sum(1)
    for i in range(0, len(flat), 1_000_000):
        chunk = flat[i : i + 1_000_000]
        labels[i : i + len(chunk)] = np.argmin(c2[None] - 2 * chunk @ centers.T, axis=1)
    return labels.reshape(img_rgb.shape[:2]), palette


def _row_runs(row: np.ndarray):
    d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
    return zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1)


def fill_region(mask: np.ndarray, color, offset, next_id: int, min_r: int = 0, max_aspect: float = 0):
    """Strokes covering `mask` (uint8 0/1, cropped) using only strokes inside it.
    min_r > 0: only brushes of at least that radius (a block-in layer leaves the small
    bits for later, finer layers). max_aspect > 0: split runs longer than
    max_aspect x brush width, the way a painter lifts and reloads mid-area."""
    ox, oy = offset
    covered = np.zeros_like(mask)
    strokes: list[Stroke] = []
    for r in [r for r in RADII if r >= min_r]:
        need = mask & (1 - covered)
        if not need.any():
            break
        allowed = cv2.erode(mask, _disk(r), borderType=cv2.BORDER_CONSTANT, borderValue=0) if r else mask
        centres = allowed & (cv2.dilate(need, _disk(r)) if r else need)
        if not centres.any():
            continue
        step = max(1, int(1.6 * r))  # row pitch < brush width -> overlapping rows, no gaps
        ys = np.where(centres.any(1))[0]
        rows = np.arange(ys[0], ys[-1] + 1, step)
        sub = centres[rows]
        d = np.diff(np.pad(sub.astype(np.int8), ((0, 0), (1, 1))), axis=1)
        ri, xs = np.nonzero(d == 1)
        _, xe = np.nonzero(d == -1)  # same row-major order as the starts
        xe = xe - 1
        flip = (ri % 2) == 1  # boustrophedon: odd rows run right-to-left
        xs, xe = np.where(flip, xe, xs), np.where(flip, xs, xe)
        order = np.lexsort((np.where(flip, -xs, xs), ri))
        col = tuple(int(c) for c in color)
        seg = max_aspect * (2 * r + 1) if max_aspect > 0 else 0
        for j in order:
            y = int(rows[ri[j]])
            cv2.line(covered, (int(xs[j]), y), (int(xe[j]), y), 1, 2 * r + 1, cv2.LINE_8)
            a, b = float(xs[j]), float(xe[j])
            n_seg = max(1, int(np.ceil(abs(b - a) / seg))) if seg else 1
            for k in range(n_seg):
                p0 = a + (b - a) * k / n_seg
                p1 = a + (b - a) * (k + 1) / n_seg
                path = [(p0 + ox, float(y + oy)), (p1 + ox, float(y + oy))]
                strokes.append(Stroke(next_id, "brush", path, col, float(2 * r + 1), 1.0))
                next_id += 1
        covered &= mask
    return strokes, next_id, int((mask & (1 - covered)).sum())


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    return 10 * np.log10(255**2 / max(np.mean((a.astype(float) - b.astype(float)) ** 2), 1e-9))


def auto_quantize(img: np.ndarray, target_psnr: float, max_k: int = 128):
    """Smallest palette (doubling from 16) whose quantized image reaches target_psnr.
    Flat art stops at 16-32 colours; photos climb to 64-128."""
    k = 16
    while True:
        labels, palette = quantize(img, k)
        p = _psnr(palette[labels], img)
        print(f"  k={k}: palette PSNR {p:.2f} dB")
        if p >= target_psnr or k >= max_k:
            return labels, palette
        k *= 2


def plan_image(path: str, k: int, target_psnr: float = 32.0, max_side: int = 0) -> tuple[StrokePlan, np.ndarray, np.ndarray]:
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    if max_side and max(img.shape[:2]) != max_side:  # fit the long side to the target canvas
        s = max_side / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_LANCZOS4 if s > 1 else cv2.INTER_AREA)
    h, w = img.shape[:2]
    if k > 0:
        labels, palette = quantize(img, k)
    else:
        labels, palette = auto_quantize(img, target_psnr)
        k = len(palette)
    if k > 32:
        # Photo-like: per-pixel quantization noise would shatter regions into
        # millions of 1px fragments. Clean the label map with a median of the
        # quantized image (edge-preserving) and re-snap to the palette.
        q = cv2.medianBlur(palette[labels], MEDIAN_K)
        labels, _ = _snap(q, palette)
    plan = plan_from_labels(labels, palette, os.path.abspath(path))
    return plan, img, palette[labels]


def orientation_field(img_rgb: np.ndarray, sigma: float = 6.0) -> tuple[np.ndarray, np.ndarray]:
    """Brush direction (radians) along image structure: perpendicular to the smoothed
    structure-tensor gradient, plus its coherence (0 = no dominant direction)."""
    g = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    jxx, jyy, jxy = (cv2.GaussianBlur(a, (0, 0), sigma) for a in (gx * gx, gy * gy, gx * gy))
    theta = 0.5 * np.arctan2(2 * jxy, jxx - jyy) + np.pi / 2  # along edges
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy**2) / (jxx + jyy + 1e-6)
    return theta, coh


def fill_region_oriented(mask: np.ndarray, color, offset, next_id: int, angle: float, min_r: int = 0,
                         max_aspect: float = 0):
    """fill_region with strokes running at `angle` (radians, image coords) instead of
    horizontal rows: fill the mask rotated into a horizontal frame, rotate the strokes
    back, then mop up any rotation-rounding gaps with the normal horizontal fill."""
    h, w = mask.shape
    deg = np.degrees(angle)
    c = (w / 2, h / 2)
    R = cv2.getRotationMatrix2D(c, deg, 1.0)  # rotates the stroke direction onto +x
    cos, sin = abs(R[0, 0]), abs(R[0, 1])
    nw, nh = int(h * sin + w * cos) + 4, int(h * cos + w * sin) + 4
    R[0, 2] += nw / 2 - c[0]
    R[1, 2] += nh / 2 - c[1]
    rot = cv2.warpAffine(mask, R, (nw, nh), flags=cv2.INTER_NEAREST)
    strokes, next_id, _ = fill_region(rot, color, (0, 0), next_id, min_r, max_aspect)
    Rinv = cv2.invertAffineTransform(R)
    covered = np.zeros_like(mask)
    ox, oy = offset
    for s in strokes:
        p = np.array(s.path) @ Rinv[:, :2].T + Rinv[:, 2]
        pi = np.round(p).astype(np.int32)
        cv2.line(covered, tuple(pi[0]), tuple(pi[-1]), 1, int(s.width), cv2.LINE_8)
        s.path = [(float(x + ox), float(y + oy)) for x, y in p]
    left = (mask & (1 - (covered & mask))).astype(np.uint8)
    extra, next_id, miss = fill_region(left, color, offset, next_id, min_r, max_aspect) if left.any() else ([], next_id, 0)
    return strokes + extra, next_id, miss


def plan_from_labels(labels: np.ndarray, palette: np.ndarray, source: str, paint_mask: np.ndarray | None = None,
                     verbose: bool = True, orient: tuple[np.ndarray, np.ndarray] | None = None,
                     min_oriented_area: int = 300, min_r: int = 0, max_aspect: float = 0,
                     dark_first: bool = False) -> StrokePlan:
    """Stroke compiler: palette-index map -> confined coarse-to-fine fill strokes.
    paint_mask (bool HxW) limits painting to those pixels (closed-loop correction passes).
    orient = orientation_field(source): each sizeable connected region is brushed along
    the image's local structure (hair, contours) like a painter would, not in raster rows."""
    h, w = labels.shape
    plan = StrokePlan(source_image=source, canvas_size=(w, h))
    # Paint light/large regions first, dark (outline) colours last - or dark first when
    # the human painting model says that's what painters do.
    order = sorted(range(len(palette)), key=lambda i: palette[i].astype(int).sum() * (1 if dark_first else -1))
    next_id, missed = 0, 0
    for i in order:
        m = labels == i
        if paint_mask is not None:
            m &= paint_mask
        m = m.astype(np.uint8)
        if not m.any():
            continue
        x, y, bw, bh = cv2.boundingRect(m)
        mc = np.ascontiguousarray(m[y : y + bh, x : x + bw])
        if orient is None:
            strokes, next_id, miss = fill_region(mc, palette[i], (x, y), next_id, min_r, max_aspect)
        else:
            theta, coh = orient[0][y : y + bh, x : x + bw], orient[1][y : y + bh, x : x + bw]
            n, cc, stats, _ = cv2.connectedComponentsWithStats(mc, connectivity=8)
            small = np.zeros_like(mc)
            strokes, miss = [], 0
            for j in range(1, n):
                cx, cy, cw, ch, area = stats[j]
                comp = (cc[cy:cy + ch, cx:cx + cw] == j).astype(np.uint8)
                if area < min_oriented_area:
                    small[cy:cy + ch, cx:cx + cw] |= comp
                    continue
                sel = comp.astype(bool)
                wgt = coh[cy:cy + ch, cx:cx + cw][sel] + 1e-3
                t2 = 2 * theta[cy:cy + ch, cx:cx + cw][sel]  # circular mean of an axis (period pi)
                ang = 0.5 * np.arctan2((np.sin(t2) * wgt).sum(), (np.cos(t2) * wgt).sum())
                s, next_id, ms = fill_region_oriented(comp, palette[i], (x + cx, y + cy), next_id, ang, min_r, max_aspect)
                strokes += s
                miss += ms
            if small.any():
                s, next_id, ms = fill_region(small, palette[i], (x, y), next_id, min_r, max_aspect)
                strokes += s
                miss += ms
        plan.strokes.extend(strokes)
        missed += miss
        if verbose:
            print(f"colour {tuple(palette[i])}: {m.sum():>8} px, {len(strokes):>6} strokes, {miss} unpainted")
    if verbose:
        print(f"total strokes {len(plan.strokes)}, unpainted px {missed}")
    return plan


def plan_within_budget(path: str, max_strokes: int, sides=(3840, 2560, 1920, 1280, 960, 640)):
    """Largest canvas (4K first) whose full 1:1 plan fits the stroke budget. Flat art
    fits at 4K; photos fragment into far more strokes and step down in resolution."""
    # Probe at the smallest size and extrapolate instead of planning a photo at 4K first
    # (that alone takes minutes). Measured: strokes grow ~side^1.25, between edge-length
    # and area scaling.
    probe = len(plan_image(path, 0, max_side=sides[-1])[0].strokes)
    side = next((s for s in sides if probe * (s / sides[-1]) ** 1.3 <= max_strokes), sides[-1])
    return plan_image(path, 0, max_side=side)


def render_fast(plan: StrokePlan, background=(255, 255, 255)) -> np.ndarray:
    w, h = plan.canvas_size
    canvas = np.full((h, w, 3), background, dtype=np.uint8)
    for s in plan.strokes:
        p = np.round(np.array(s.path)).astype(np.int32)
        cv2.line(canvas, tuple(p[0]), tuple(p[-1]), tuple(int(c) for c in s.color), int(s.width), cv2.LINE_8)
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--colors", type=int, default=0, help="palette size; 0 = auto from --target-psnr")
    ap.add_argument("--target-psnr", type=float, default=32.0)
    ap.add_argument("--max-side", type=int, default=3840, help="upscale smaller inputs so the long side is this (0 = native)")
    ap.add_argument("--out", default="out/vector_plan.json")
    ap.add_argument("--preview", default="out/vector_paint_4k.png")
    args = ap.parse_args()
    t = time.time()
    plan, img, quant = plan_image(args.image, args.colors, args.target_psnr, args.max_side)
    with open(args.out, "w") as f:
        json.dump(plan.to_dict(), f)
    out = render_fast(plan)
    cv2.imwrite(args.preview, cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    mse = np.mean((out.astype(float) - img.astype(float)) ** 2)
    print(f"PSNR vs source {10 * np.log10(255**2 / mse):.2f} dB, "
          f"pixel match to palette image {np.mean(np.all(out == quant, -1)) * 100:.3f}%  ({time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
