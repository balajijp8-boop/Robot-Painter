"""Build the VLA policy's demonstration dataset from local images.

For every image x style: teacher paint map at 768px long side, then random 128x128
(source, target) crops into one uint8 memmap, plus a frozen SmolVLM-256M embedding of
(whole image, instruction phrasing) for every image/style/phrasing.

    python -m vla.build_dataset [--crops-per 24]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from multiprocessing import Pool

import cv2
import numpy as np

from .styles import STYLE_NAMES, STYLES, teacher

OUT = "out/vla_data"
SIDE = 768
CROP = 128
SOURCES = ["~/Pictures", "~/Downloads", "~/Desktop", "~/AI/ComfyUI/output"]


def list_images(max_images: int = 1200):
    files = []
    for d in SOURCES:
        for ext in ("jpg", "jpeg", "png", "webp"):
            files += glob.glob(os.path.join(os.path.expanduser(d), "**", f"*.{ext}"), recursive=True)
    files = sorted(f for f in set(files) if os.path.getsize(f) > 30_000 and "robot-painter" not in f)
    if len(files) > max_images:  # ~9.5k on this laptop; a fixed random subset keeps the memmap ~7GB
        files = sorted(np.random.default_rng(0).choice(files, max_images, replace=False).tolist())
    return files


def load(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None or min(img.shape[:2]) < CROP:
        return None
    s = SIDE / max(img.shape[:2])
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    if min(img.shape[:2]) < CROP:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def process(args):
    idx, path, crops_per = args
    img = load(path)
    if img is None:
        return idx, None
    rng = np.random.default_rng(idx)
    h, w = img.shape[:2]
    out = []
    for si, style in enumerate(STYLE_NAMES):
        tgt = teacher(img, style)
        for _ in range(crops_per):
            y, x = rng.integers(0, h - CROP + 1), rng.integers(0, w - CROP + 1)
            out.append((si, np.concatenate([img[y:y + CROP, x:x + CROP], tgt[y:y + CROP, x:x + CROP]], axis=2)))
    return idx, out


def embed_all(paths, keep):
    """Frozen SmolVLM-256M embedding of (image, instruction): mean of image-token and of
    text-token final hidden states, concatenated (1152-d)."""
    from .vlm_encoder import VLMEncoder
    from concurrent.futures import ThreadPoolExecutor
    enc = VLMEncoder()
    n_ph = len(next(iter(STYLES.values())))
    texts = [ph for s in STYLE_NAMES for ph in STYLES[s]]
    T = enc.encode_instructions(texts).cpu().numpy().reshape(len(STYLE_NAMES), n_ph, -1)  # once, not per image
    E = np.zeros((len(paths), len(STYLE_NAMES), n_ph, enc.dim), np.float16)
    t = time.time()
    bs = 16
    with ThreadPoolExecutor(8) as ex:  # image decode/resize off the GPU's critical path
        for k in range(0, len(keep), bs):
            ids = keep[k:k + bs]
            imgs = list(ex.map(lambda i: load(paths[i]), ids))
            I = enc.encode_images(imgs).cpu().numpy()
            for j, i in enumerate(ids):
                E[i, :, :, : I.shape[1]] = I[j]
                E[i, :, :, I.shape[1]:] = T
            if k % 160 == 0:
                print(f"  embedded {k}/{len(keep)}  {time.time() - t:.0f}s", flush=True)
    return E


def embed_only():
    """Re-run just the embedding stage on an already-built crop set."""
    idx = json.load(open(os.path.join(OUT, "index.json")))
    np.save(os.path.join(OUT, "vlm_emb.npy"), embed_all(idx["paths"], idx["keep"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops-per", type=int, default=16)
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    paths = list_images()
    print(f"{len(paths)} images")
    t = time.time()
    n_max = len(paths) * len(STYLE_NAMES) * args.crops_per
    X = np.lib.format.open_memmap(os.path.join(OUT, "crops.npy"), "w+", np.uint8, (n_max, CROP, CROP, 6))
    meta = np.zeros((n_max, 2), np.int32)  # image idx, style idx
    n, keep = 0, []
    with Pool(args.workers) as pool:
        for k, (idx, res) in enumerate(pool.imap_unordered(process, [(i, p, args.crops_per) for i, p in enumerate(paths)])):
            if res:
                keep.append(idx)
                for si, c in res:
                    X[n] = c
                    meta[n] = (idx, si)
                    n += 1
            if k % 50 == 0:
                print(f"  {k}/{len(paths)} images, {n} crops  {time.time() - t:.0f}s", flush=True)
    X.flush()
    np.save(os.path.join(OUT, "meta.npy"), meta[:n])
    json.dump({"n": n, "paths": paths, "keep": sorted(keep), "styles": STYLE_NAMES}, open(os.path.join(OUT, "index.json"), "w"))
    print(f"{n} crops from {len(keep)} images  {time.time() - t:.0f}s")
    np.save(os.path.join(OUT, "vlm_emb.npy"), embed_all(paths, sorted(keep)))
    print(f"done  {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
