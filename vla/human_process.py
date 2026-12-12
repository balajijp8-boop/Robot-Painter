"""Extract how humans paint from freely-licensed painting time-lapse videos
(out/human_videos, Wikimedia Commons, CC BY / BY-SA - see manifest.json for credits).

For each video: find the canvas (the region that changes between early frames and the
finished painting, so app UI / studio background are excluded), drop frames that are
not part of the monotone painting progression (title/end cards, zoom/pan, hands or
cursor covering the canvas), and resample the process into stages at fixed progress
levels. A stage sequence is the human demonstration: given the finished target and
the canvas at stage k, what does the painter's canvas look like at stage k+1.

    python -m vla.human_process
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np

ROOT = "out/human_videos"
OUT = "out/human_videos/stages"
N_SAMPLE = 360
PROGRESS = np.array([0.0, 0.12, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0])
SIDE = 512


def sample_frames(path, n=N_SAMPLE, skip=0.03):
    """n evenly spaced frames, read sequentially (seeking compressed webm/VP9 is very slow)."""
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = set(np.linspace(total * skip, total * (1 - skip) - 1, n).astype(int).tolist())
    frames, size, i = [], None, 0
    last = max(want) if want else 0
    while i <= last:
        if not cap.grab():
            break
        if i in want:
            ok, f = cap.retrieve()
            if ok:
                if size is None:
                    s = 640 / max(f.shape[:2])
                    size = (int(f.shape[1] * s), int(f.shape[0] * s))
                frames.append(cv2.resize(f, size, interpolation=cv2.INTER_AREA))
        i += 1
    return np.stack(frames)


def medoid(frames):
    small = frames[:, ::4, ::4].astype(np.float32)
    d = np.abs(small[:, None] - small[None]).mean((2, 3, 4))
    return int(d.sum(1).argmin())


def canvas_box(frames, final):
    """Bounding box of the region that changed from early in the video to the end."""
    early = np.median(frames[len(frames) // 10: len(frames) // 5], axis=0).astype(np.float32)
    diff = np.abs(early - final.astype(np.float32)).max(2)
    m = (diff > 25).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    j = 1 + int(st[1:, cv2.CC_STAT_AREA].argmax())
    x, y, w, h = st[j, :4]
    if w * h < 0.08 * m.size:
        return None
    return x, y, w, h


def process(path):
    frames = sample_frames(path)
    tail = frames[int(len(frames) * 0.8):]
    final = tail[medoid(tail)]
    box = canvas_box(frames, final)
    if box is None:
        return None, "no canvas region"
    x, y, w, h = box
    crops = frames[:, y:y + h, x:x + w].astype(np.float32)
    fin = crops[int(len(frames) * 0.8) + medoid(tail)]
    d = np.abs(crops - fin).mean((1, 2, 3))
    # keep the monotone painting progression: a frame may not be further from the
    # finished painting than the progress already reached (zoom/pan/cards/occlusion)
    keep, best = [], np.inf
    start = int(np.argmax(d[: len(d) // 3]))  # the emptiest early canvas
    for t in range(start, len(d)):
        if d[t] <= best * 1.06 + 1.0:
            keep.append(t)
            best = min(best, d[t])
    if len(keep) < 20:
        return None, f"only {len(keep)} consistent frames"
    kept = crops[keep]
    kd = d[keep]
    prog = 1 - (kd - kd.min()) / max(kd[0] - kd.min(), 1e-6)
    stages = []
    for p in PROGRESS:
        t = int(np.argmin(np.abs(prog - p)))
        lo, hi = max(0, t - 2), min(len(kept), t + 3)
        stages.append(np.median(kept[lo:hi], axis=0))  # temporal median removes cursor/hand flicker
    s = SIDE / max(w, h)
    size = (max(8, int(w * s)), max(8, int(h * s)))
    stages = [cv2.resize(st.astype(np.uint8), size, interpolation=cv2.INTER_AREA) for st in stages]
    return stages, f"{len(keep)}/{len(d)} frames kept, canvas {w}x{h}"


def main():
    os.makedirs(OUT, exist_ok=True)
    manifest = json.load(open(os.path.join(ROOT, "manifest.json"), encoding="utf-8"))
    vids = [(os.path.join(ROOT, o["file"]), o["title"], o["license"]) for o in manifest]
    for sub in ("yt", "master"):  # master: CC old-master / glazing / underpainting portrait videos
        sel = os.path.join(ROOT, sub, "selected.json")
        if not os.path.exists(sel):
            continue
        for o in json.load(open(sel, encoding="utf-8")):
            f = next((os.path.join(ROOT, sub, "vid", o["id"] + e) for e in (".mp4", ".webm")
                      if os.path.exists(os.path.join(ROOT, sub, "vid", o["id"] + e))), None)
            if f:
                vids.append((f, o["title"] + " - " + o["url"], o["license"]))
    index = []
    for path, title, lic in sorted(vids):
        name = os.path.splitext(os.path.basename(path))[0]
        if os.path.exists(os.path.join(OUT, f"{name}_s7.png")):
            index.append({"name": name, "title": title, "license": lic, "n_stages": 8})
            continue
        try:
            stages, info = process(path)
        except Exception as exc:  # unreadable / odd video: skip it
            stages, info = None, repr(exc)
        print(name, info, flush=True)
        if stages is None:
            continue
        for k, st in enumerate(stages):
            cv2.imwrite(os.path.join(OUT, f"{name}_s{k}.png"), st)
        index.append({"name": name, "title": title, "license": lic, "n_stages": len(stages)})
    json.dump(index, open(os.path.join(OUT, "index.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{len(index)} usable human painting processes")


if __name__ == "__main__":
    main()
