"""Train the stroke world model on every logged sim/paint_4k.py run, holding one run out
to measure generalisation to an unseen image (and a different canvas resolution).

    python -m world_model.train [--holdout ajith_sim] [--epochs 30]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import time

import cv2
import mujoco
import numpy as np
import torch

from sim.paint_4k import Arm, stamp
from .model import (K, OFF_SCALE, StrokeWorldModel, WorldModel, planned_points, px_to_m, resample_path,
                    stroke_features)

OUT = "out"
# (tag, plan json) for every full sim/paint_4k.py run so far
RUNS = [
    ("southpark_sim4k", "out/vector_plan.json"),
    ("frontend4k_669e6d09", "out/frontend4k_669e6d09_plan.json"),
    ("ajith_sim", "out/ajith_plan_m3.json"),
]


def home_tip_m():
    arm = Arm()
    p = arm.data.site_xpos[arm.tip]
    from sim.paint_4k import CANVAS_POS
    return np.array([CANVAS_POS[0] - p[0], p[1] - CANVAS_POS[1]])  # canvas-centred, px axes


def load_run(tag, plan_path, tip_home):
    plan = json.load(open(plan_path))
    w, _ = plan["canvas_size"]
    S = plan["strokes"]
    p0 = px_to_m([s["path"][0] for s in S], w)
    p1 = px_to_m([s["path"][-1] for s in S], w)
    width = np.array([s["width"] for s in S]) * (0.18 / w)
    tip_prev = np.vstack([tip_home[None], p1[:-1]])
    target, logsteps = np.zeros((len(S), K, 2), np.float32), np.zeros(len(S), np.float32)
    i = 0
    for f in sorted(glob.glob(os.path.join(OUT, f"_{tag}_chunks", "*.pkl"))):
        for j, (sid, pts, _q, steps, *_dip) in enumerate(pickle.load(open(f, "rb"))):  # dip info (newer runs) unused
            assert sid == S[i]["id"]
            if j == 0:
                tip_prev[i] = tip_home  # each sim worker chunk starts from the home pose
            path = resample_path(px_to_m(pts, w)) if len(pts) else planned_points(p0[i:i + 1], p1[i:i + 1])[0]
            target[i] = (path - planned_points(p0[i:i + 1], p1[i:i + 1])[0]) / OFF_SCALE
            logsteps[i] = np.log1p(steps)
            i += 1
    assert i == len(S), (tag, i, len(S))
    return stroke_features(p0, p1, width, tip_prev), target, logsteps, plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", default="ajith_sim")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--final", action="store_true", help="train on all runs (after the holdout check)")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tip_home = home_tip_m()
    data = {tag: load_run(tag, p, tip_home) for tag, p in RUNS}
    train_tags = [t for t in data if args.final or t != args.holdout]
    X = np.concatenate([data[t][0] for t in train_tags])
    Y = np.concatenate([data[t][1] for t in train_tags])
    L = np.concatenate([data[t][2] for t in train_tags])
    print(f"train strokes {len(X)} from {train_tags}")

    net = StrokeWorldModel().to(dev)
    net.mu.copy_(torch.from_numpy(X.mean(0)))
    net.sd.copy_(torch.from_numpy(X.std(0) + 1e-6))
    Xt, Yt, Lt = (torch.from_numpy(a).to(dev) for a in (X, Y, L))
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    steps_per_epoch = (len(X) + 4095) // 4096
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=args.epochs * steps_per_epoch)
    t = time.time()
    for ep in range(args.epochs):
        perm = torch.randperm(len(X), device=dev)
        tot = 0.0
        for b in range(steps_per_epoch):
            idx = perm[b * 4096:(b + 1) * 4096]
            off, ls = net(Xt[idx])
            loss = torch.nn.functional.smooth_l1_loss(off, Yt[idx]) + 0.1 * torch.nn.functional.mse_loss(ls, Lt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        if ep % 5 == 4 or ep == args.epochs - 1:
            print(f"epoch {ep + 1}: loss {tot / steps_per_epoch:.4f}  {time.time() - t:.0f}s", flush=True)

    path = os.path.join(OUT, "world_model.pt" if args.final else "world_model_holdout.pt")
    torch.save({"state_dict": net.state_dict(), "meta": {"trained_on": train_tags}}, path)
    print("saved", path)

    # --- evaluation on every run (the holdout is the honest number) ---
    wm = WorldModel(path, dev)
    for tag, (Xr, Yr, Lr, plan) in data.items():
        paths, secs = wm.imagine(plan)
        w, h = plan["canvas_size"]
        pred_off = np.stack([px_to_m(p, w) for p in paths]) - planned_points(
            px_to_m([s["path"][0] for s in plan["strokes"]], w), px_to_m([s["path"][-1] for s in plan["strokes"]], w))
        true_off = Yr * OFF_SCALE
        px = w / 0.18
        err_wm = np.linalg.norm(pred_off - true_off, axis=2).mean() * px
        err_naive = np.linalg.norm(true_off, axis=2).mean() * px
        sim_secs = np.expm1(Lr).sum() * 0.002
        imagined = np.full((h, w, 3), 255, np.uint8)
        naive = np.full((h, w, 3), 255, np.uint8)
        for s, p in zip(plan["strokes"], paths):
            stamp(imagined, s, p)
            stamp(naive, s, np.array(s["path"], np.float32))
        sim_canvas = cv2.cvtColor(cv2.imread(os.path.join(OUT, f"{tag}_canvas.png")), cv2.COLOR_BGR2RGB)
        held = " (HELD OUT)" if tag not in train_tags else ""
        print(f"{tag}{held}: contact-path error vs sim {err_wm:.3f}px (naive planned-path {err_naive:.3f}px); "
              f"canvas PSNR vs sim canvas: world model {cv2.PSNR(imagined, sim_canvas):.2f} dB, "
              f"naive {cv2.PSNR(naive, sim_canvas):.2f} dB; sim time predicted {secs / 3600:.1f}h vs real {sim_secs / 3600:.1f}h")


if __name__ == "__main__":
    main()
