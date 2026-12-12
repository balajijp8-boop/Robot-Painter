"""Stroke-by-stroke extraction from videos of humans painting.

Between consecutive frames of the canvas, a new paint mark is a region that changed
AND stays changed in the following frame (hands, brushes, cursors and shadows pass
through and are rejected by that persistence test). Every mark is logged with its
position, direction, length, width, colour, the painting's local structure direction
there, and when in the painting it was made:

  t, x, y, angle, length, width, area, L, a, b, dL, struct_angle, coherence, detail

(x, y, length, width relative to the canvas long side; t = progress through the video.)

Sources: out/human_videos/raw (Wikimedia Commons, CC BY / BY-SA) and
out/human_videos/yt/vid (YouTube uploads verified Creative-Commons-Attribution;
credits in out/human_videos/yt/selected.json).

    python -m vla.human_strokes
"""
from __future__ import annotations

import glob
import json
import os
from multiprocessing import Pool

import cv2
import numpy as np

from vla.human_process import canvas_box, medoid

OUT = "out/human_videos/strokes"
WORK_SIDE = 320
MAX_SAMPLES = 1500


def read_samples(path):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    if total < 50:
        return None, None
    # ~2 samples per second of video, capped; read sequentially (seeking webm is slow)
    step = max(1, int(round(max(fps / 2, total / MAX_SAMPLES))))
    frames, times, i, size = [], [], 0, None
    lo, hi = int(total * 0.03), int(total * 0.97)
    while True:
        ok = cap.grab()
        if not ok:
            break
        if lo <= i <= hi and (i - lo) % step == 0:
            ok, f = cap.retrieve()
            if ok:
                if size is None:
                    s = 480 / max(f.shape[:2])
                    size = (int(f.shape[1] * s), int(f.shape[0] * s))
                frames.append(cv2.resize(f, size, interpolation=cv2.INTER_AREA))
                times.append(i / total)
        i += 1
    return (np.stack(frames), np.array(times)) if len(frames) > 30 else (None, None)


def canvas_box_blank(frames, final):
    """Canvas = region that starts blank (flat) and ends up painted. App UI panels and
    studio backgrounds are textured from the first frame, so they are excluded."""
    early = np.median(frames[int(len(frames) * 0.02): max(int(len(frames) * 0.08), 3)], axis=0).astype(np.float32)
    g = cv2.cvtColor(early.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    std = np.sqrt(np.maximum(cv2.blur(g * g, (9, 9)) - cv2.blur(g, (9, 9)) ** 2, 0))
    changed = np.abs(early - final.astype(np.float32)).max(2) > 25
    m = ((std < 8) & changed).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    j = 1 + int(st[1:, cv2.CC_STAT_AREA].argmax())
    x, y, w, h = st[j, :4]
    return (x, y, w, h) if w * h > 0.06 * m.size else None


def structure(img_bgr):
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    jxx, jyy, jxy = (cv2.GaussianBlur(a, (0, 0), 3) for a in (gx * gx, gy * gy, gx * gy))
    theta = 0.5 * np.arctan2(2 * jxy, jxx - jyy) + np.pi / 2
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6)
    detail = cv2.GaussianBlur(np.abs(cv2.Laplacian(g, cv2.CV_32F)), (0, 0), 3)
    return theta, coh, detail / (detail.mean() + 1e-6)


def extract(path):
    name = os.path.splitext(os.path.basename(path))[0]
    frames, times = read_samples(path)
    if frames is None:
        return name, None, "too few frames"
    tail = frames[int(len(frames) * 0.85):]
    final = tail[medoid(tail[:: max(1, len(tail) // 40)]) * max(1, len(tail) // 40)]
    box = canvas_box_blank(frames, final) or canvas_box(frames[:: max(1, len(frames) // 300)], final)
    if box is None:
        return name, None, "no canvas"
    x, y, w, h = box
    s = WORK_SIDE / max(w, h)
    size = (max(16, int(w * s)), max(16, int(h * s)))
    C = np.stack([cv2.resize(f[y:y + h, x:x + w], size, interpolation=cv2.INTER_AREA) for f in frames])
    fin = cv2.resize(final[y:y + h, x:x + w], size, interpolation=cv2.INTER_AREA)
    lab = np.stack([cv2.cvtColor(c, cv2.COLOR_BGR2LAB) for c in C]).astype(np.float32)
    theta, coh, detail = structure(fin)
    Hc, Wc = size[1], size[0]
    rows = []
    for k in range(1, len(C) - 1):
        a, b, c = lab[k - 1], lab[k], lab[k + 1]
        dab = np.abs(b - a).max(2)
        frac = (dab > 14).mean()
        if frac > 0.2 or frac == 0:  # camera move / cut / big occlusion, or nothing happened
            continue
        persist = np.abs(c - b).max(2) < 10
        new = ((dab > 14) & persist).astype(np.uint8)
        new = cv2.morphologyEx(new, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n, cc, st, cen = cv2.connectedComponentsWithStats(new)
        for j in range(1, n):
            area = st[j, cv2.CC_STAT_AREA]
            if area < 5 or area > 0.05 * Hc * Wc:
                continue
            ys, xs = np.nonzero(cc == j)
            pts = np.stack([xs, ys], 1).astype(np.float32)
            mu = pts.mean(0)
            cov = np.cov((pts - mu).T) + 1e-3 * np.eye(2)
            ev, evec = np.linalg.eigh(cov)
            length = 4 * np.sqrt(ev[1])
            width = max(1.0, area / max(length, 1.0))
            ang = float(np.arctan2(evec[1, 1], evec[0, 1]))
            cx, cy = int(mu[0]), int(mu[1])
            col = b[ys, xs].mean(0)
            dL = float(col[0] - a[ys, xs, 0].mean())
            rows.append([times[k], mu[0] / max(Wc, Hc), mu[1] / max(Wc, Hc), ang, length / max(Wc, Hc),
                         width / max(Wc, Hc), area / (Wc * Hc), col[0], col[1], col[2], dL,
                         theta[cy, cx], coh[cy, cx], detail[cy, cx]])
    if len(rows) < 50:
        return name, None, f"only {len(rows)} marks"
    arr = np.array(rows, np.float32)
    np.save(os.path.join(OUT, f"{name}.npy"), arr)
    cv2.imwrite(os.path.join(OUT, f"{name}_final.png"), fin)
    return name, len(arr), f"{len(arr)} stroke marks from {len(C)} frames, canvas {w}x{h}"


def main():
    os.makedirs(OUT, exist_ok=True)
    vids = sorted(glob.glob("out/human_videos/raw/[0-9][0-9].*") + glob.glob("out/human_videos/yt/vid/*.mp4")
                  + glob.glob("out/human_videos/yt/vid/*.webm"))
    vids = [v for v in vids if "utm" not in v and not os.path.exists(os.path.join(OUT, os.path.splitext(os.path.basename(v))[0] + ".npy"))]
    print(f"{len(vids)} videos to process", flush=True)
    with Pool(6) as pool:
        for name, n, info in pool.imap_unordered(extract, vids):
            print(name, info, flush=True)


if __name__ == "__main__":
    main()
