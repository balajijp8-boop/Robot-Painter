"""Make a stroke plan paint like a painter, not a printer.

The region filler (vector_paint.fill_region) lays each colour as top-to-bottom
boustrophedon rows, and the robot executes the plan in that order: a raster sweep.
Painters instead (1) draw the outline first, (2) block in big masses with big brushes
before small ones, and (3) work patch by patch from the centre of interest outwards,
hatching in different places rather than scanning lines.

Same-plan strokes of different colours are confined to their own (disjoint) regions,
so reordering them does not change the painted result, only how it is built up.

  outline_strokes(img)   -> the drawing: contour lines in thin umber, long contours first
  painterly_order(strokes, w, h, img) -> big-to-small brush tiers; inside a tier, patches
                            visited from the focal point by a nearest-neighbour walk;
                            inside a patch, grouped by colour (one dip) and shuffled
"""
from __future__ import annotations

import cv2
import numpy as np

from .schema import Stroke


def focal_point(img: np.ndarray) -> tuple[float, float]:
    """Centre of detail (edge density, biased to the canvas centre): where a painter starts."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    e = cv2.GaussianBlur(cv2.Canny(g, 60, 150).astype(np.float32), (0, 0), max(g.shape) / 12)
    h, w = g.shape
    yy, xx = np.mgrid[0:h, 0:w]
    e *= np.exp(-(((xx - w / 2) / w) ** 2 + ((yy - h / 2) / h) ** 2) * 4)
    y, x = np.unravel_index(int(e.argmax()), e.shape)
    return float(x), float(y)


def outline_strokes(img: np.ndarray, color=(52, 34, 22), width: float = 3.0, next_id: int = 0,
                    min_len_frac: float = 0.04, seg_px: float = 30.0) -> list[Stroke]:
    """The drawing on the imprimatura: main contours of the picture as short straight line
    segments (the robot draws straight segments), longest contour (silhouette) first."""
    h, w = img.shape[:2]
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (0, 0), max(h, w) / 300)
    hi = float(np.percentile(cv2.Sobel(g, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(g, cv2.CV_32F, 0, 1) ** 2, 96)) ** 0.5
    edges = cv2.Canny(g, 0.4 * hi, hi)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8))
    cs, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    min_len = min_len_frac * max(h, w)
    cs = sorted((c for c in cs if cv2.arcLength(c, False) >= min_len), key=lambda c: -cv2.arcLength(c, False))
    out, seen = [], np.zeros((h, w), np.uint8)
    col = tuple(int(c) for c in color)
    for c in cs:
        # contours of a 2px edge come back as both sides: skip ones already drawn
        pts = c[:, 0]
        if seen[pts[:, 1], pts[:, 0]].mean() > 0.6:
            continue
        poly = cv2.approxPolyDP(c, 1.5, False)[:, 0].astype(float)
        for a, b in zip(poly[:-1], poly[1:]):
            n = max(1, int(np.ceil(np.hypot(*(b - a)) / seg_px)))
            for k in range(n):
                p0, p1 = a + (b - a) * k / n, a + (b - a) * (k + 1) / n
                out.append(Stroke(next_id, "brush", [tuple(p0), tuple(p1)], col, width, 0.85))
                next_id += 1
                cv2.line(seen, tuple(int(v) for v in p0), tuple(int(v) for v in p1), 1, int(width) + 4)
    return out


def painterly_order(strokes: list[Stroke], w: int, h: int, img: np.ndarray | None = None,
                    seed: int = 0) -> list[Stroke]:
    if not strokes:
        return strokes
    rng = np.random.default_rng(seed)
    fx, fy = focal_point(img) if img is not None else (w / 2, h / 2)
    widths = np.array([s.width for s in strokes])
    mids = np.array([np.mean(s.path, axis=0) for s in strokes])
    out: list[Stroke] = []
    # brush tiers: big masses first, then smaller brushes (x2 width bands)
    tier = np.floor(np.log2(np.maximum(widths, 1))).astype(int)
    for t in sorted(set(tier.tolist()), reverse=True):
        idx = np.where(tier == t)[0]
        tile = max(120.0, 10.0 * 2 ** t)
        cell = np.stack([mids[idx, 0] // tile, mids[idx, 1] // tile], 1).astype(int)
        keys = {}
        for j, c in zip(idx, map(tuple, cell)):
            keys.setdefault(c, []).append(j)
        centres = {c: mids[v].mean(0) for c, v in keys.items()}
        # nearest-neighbour walk over patches, starting at the focal point
        left = set(keys)
        pos = np.array([fx, fy])
        while left:
            cand = list(left)
            d = np.array([np.hypot(*(centres[c] - pos)) for c in cand])
            d *= rng.uniform(0.85, 1.15, len(d))  # not a strict spiral either
            c = cand[int(d.argmin())]
            left.remove(c)
            pos = centres[c]
            js = np.array(keys[c])
            # one colour at a time inside a patch (one palette dip), strokes shuffled
            cols = [tuple(strokes[j].color) for j in js]
            for col in sorted(set(cols), key=lambda q: -sum(q)):
                g = js[[cc == col for cc in cols]]
                rng.shuffle(g)
                for j in g:
                    s = strokes[j]
                    if rng.random() < 0.5:  # painters pull both ways
                        s.path = s.path[::-1]
                    out.append(s)
    for i, s in enumerate(out):
        s.id = i
    return out
