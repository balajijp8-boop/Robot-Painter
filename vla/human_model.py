"""Fit a model of how humans paint from the extracted stroke logs (vla.human_strokes)
and stage sequences (vla.human_process), saved to out/human_model.json:

  width_curve      relative stroke width vs progress (big brushes first -> fine last)
  aspect           stroke length/width quantiles (how long humans pull a stroke)
  alignment        how often strokes follow the local image structure (vs chance)
  locality         distance between consecutive marks (painters work an area, then move)
  lum_curve        mean lightness of new paint vs progress (dark->light or not)
  detail_curve     image detail where paint lands vs progress (low-detail areas first)
  blur_curve       how rough the canvas is vs progress: the Gaussian blur of the final
                   painting that best matches each stage (from the stage frames)

    python -m vla.human_model
"""
from __future__ import annotations

import glob
import json
import os

import cv2
import numpy as np

STROKES = "out/human_videos/strokes"
STAGES = "out/human_videos/stages"
OUT = "out/human_model.json"
BINS = np.linspace(0, 1, 11)


def per_bin(t, v, bins=BINS, fn=np.median):
    return [float(fn(v[(t >= bins[i]) & (t < bins[i + 1] + (i == len(bins) - 2))])) if
            ((t >= bins[i]) & (t < bins[i + 1] + (i == len(bins) - 2))).sum() > 10 else float("nan")
            for i in range(len(bins) - 1)]


def fit_strokes():
    vids = sorted(glob.glob(os.path.join(STROKES, "*.npy")))
    width_c, lum_c, det_c, aspects, aligned, loc = [], [], [], [], [], []
    for f in vids:
        a = np.load(f)
        if len(a) < 200:
            continue
        t, wd, L = a[:, 0], a[:, 5], a[:, 4]
        t = (t - t.min()) / max(np.ptp(t), 1e-6)
        # per-video normalisation so painters with different brushes/canvases are comparable
        width_c.append(np.array(per_bin(t, wd)) / np.median(wd))
        lum_c.append(np.array(per_bin(t, a[:, 7])) - np.median(a[:, 7]))
        det_c.append(np.array(per_bin(t, a[:, 13])) / max(np.median(a[:, 13]), 1e-6))
        aspects.append(L / np.maximum(wd, 1e-6))
        coh = a[:, 12] > 0.3
        d = np.abs(((a[:, 3] - a[:, 11]) + np.pi / 2) % np.pi - np.pi / 2)  # axis difference in [0, pi/2]
        aligned.append((d[coh] < np.pi / 6).mean() if coh.sum() > 20 else np.nan)
        xy = a[:, 1:3]
        loc.append(np.linalg.norm(np.diff(xy, axis=0), axis=1))
    asp = np.concatenate(aspects)
    lc = np.concatenate(loc)
    return {
        "n_videos": len(width_c),
        "n_marks": int(sum(len(x) for x in aspects)),
        "width_curve": np.nanmedian(np.array(width_c), 0).tolist(),
        "lum_curve": np.nanmedian(np.array(lum_c), 0).tolist(),
        "detail_curve": np.nanmedian(np.array(det_c), 0).tolist(),
        "aspect_q": {q: float(np.quantile(asp, q)) for q in (0.25, 0.5, 0.75, 0.9)},
        "aligned_frac": float(np.nanmean(aligned)), "aligned_chance": 1 / 3,
        "locality_q": {q: float(np.quantile(lc, q)) for q in (0.25, 0.5, 0.75, 0.9)},
    }


def fit_stages():
    """For each human stage frame, the blur sigma (fraction of canvas size) of the final
    painting that best explains it, and the fraction of the canvas covered."""
    names = sorted({os.path.basename(p).rsplit("_s", 1)[0] for p in glob.glob(os.path.join(STAGES, "*_s0.png"))})
    sig_grid = np.array([0, 0.002, 0.004, 0.008, 0.015, 0.025, 0.04, 0.06, 0.09])
    rows = []
    for n in names:
        st = [cv2.imread(os.path.join(STAGES, f"{n}_s{k}.png")).astype(np.float32) for k in range(8)]
        fin = st[-1]
        S = max(fin.shape[:2])
        blurs = [fin if s == 0 else cv2.GaussianBlur(fin, (0, 0), s * S) for s in sig_grid]
        r = []
        for k in range(8):
            err = [np.abs(st[k] - b).mean() for b in blurs]
            r.append(float(sig_grid[int(np.argmin(err))]))
        rows.append(r)
    rows = np.array(rows)
    return {"stage_progress": [0.0, 0.12, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0],
            "blur_curve": np.median(rows, 0).tolist(), "n_stage_videos": len(rows)}


def main():
    m = fit_strokes()
    m.update(fit_stages())
    json.dump(m, open(OUT, "w"), indent=1)
    print(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
