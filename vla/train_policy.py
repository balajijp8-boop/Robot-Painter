"""Behaviour-clone the VLA paint policy on the teacher demonstrations (vla.build_dataset).

Closed-loop states are synthesised on the GPU: the observed canvas is blank (first pass)
or the teacher's result with damage - unpainted blobs, misregistered/smeared patches,
wrong colours - like what physical execution leaves behind, and the policy must output
the correct colour map plus a mask of exactly where paint is still needed.

    python -m vla.train_policy [--steps 15000]
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import queue
import time

import numpy as np
import torch
import torch.nn.functional as F

from .policy import FiLMUNet

DATA = "out/vla_data"
CKPT = "out/vla_policy.pt"
MASK_THR = 10 / 255
SHARP = 0  # index of "sharp" in STYLE_NAMES


def blobs(b, h, w, dev, density):
    """Random smooth blob masks (B,1,H,W)."""
    n = torch.randn(b, 1, h // 16, w // 16, device=dev)
    n = F.interpolate(n, size=(h, w), mode="bicubic", align_corners=False)
    flat = n.flatten(1)
    k = ((1 - density[:, 0, 0, 0]) * (flat.shape[1] - 1)).long()
    thr = flat.sort(1).values.gather(1, k[:, None])  # per-sample quantile
    return (n > thr[:, :, None, None]).float()


def make_canvas(tgt):
    """Synthesise an observed canvas for each target tile (B,3,H,W) in [0,1]."""
    b, _, h, w = tgt.shape
    dev = tgt.device
    canvas = tgt.clone()
    blank = torch.rand(b, device=dev) < 0.4
    canvas[blank] = 1.0
    dens = torch.rand(b, 1, 1, 1, device=dev) * 0.4 + 0.02
    holes = blobs(b, h, w, dev, dens)  # unpainted
    canvas = canvas * (1 - holes) + holes
    dens2 = torch.rand(b, 1, 1, 1, device=dev) * 0.3
    smear = blobs(b, h, w, dev, dens2)
    sh = torch.randint(-3, 4, (2,)).tolist()
    shifted = torch.roll(tgt, shifts=sh, dims=(2, 3)) + (torch.rand(b, 3, 1, 1, device=dev) - 0.5) * 0.15
    canvas = canvas * (1 - smear) + shifted.clamp(0, 1) * smear
    canvas[blank] = 1.0
    need = ((canvas - tgt).abs().amax(1, keepdim=True) > MASK_THR).float()
    return canvas, need


def grad_l1(a, b):
    return ((a[..., 1:, :] - a[..., :-1, :]) - (b[..., 1:, :] - b[..., :-1, :])).abs().mean() + \
           ((a[..., 1:] - a[..., :-1]) - (b[..., 1:] - b[..., :-1])).abs().mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--init", default="", help="checkpoint to fine-tune from")
    ap.add_argument("--lr", type=float, default=6e-4)
    args = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    X = np.load(os.path.join(DATA, "crops.npy"), mmap_mode="r")
    meta = np.load(os.path.join(DATA, "meta.npy"))
    idx = json.load(open(os.path.join(DATA, "index.json")))
    n = idx["n"]
    E = torch.from_numpy(np.load(os.path.join(DATA, "vlm_emb.npy")).astype(np.float32)).to(dev)
    n_ph = E.shape[2]
    keep = np.array(idx["keep"])
    rng = np.random.default_rng(0)
    val_imgs = set(rng.choice(keep, max(1, len(keep) // 20), replace=False).tolist())
    is_val = np.array([m in val_imgs for m in meta[:, 0]])
    tr, va = np.where(~is_val)[0], np.where(is_val)[0]
    print(f"train crops {len(tr)}, val crops {len(va)} ({len(val_imgs)} held-out images)")

    q: queue.Queue = queue.Queue(maxsize=6)

    def loader():
        r = np.random.default_rng(1)
        while True:
            b = np.sort(r.choice(tr, args.batch, replace=False))
            q.put((torch.from_numpy(np.ascontiguousarray(X[b])), torch.from_numpy(meta[b])))

    for _ in range(3):
        threading.Thread(target=loader, daemon=True).start()

    def batch_to(xb, mb, ph=None):
        xb = xb.to(dev, non_blocking=True).permute(0, 3, 1, 2).float().div(255)
        src, tgt = xb[:, :3], xb[:, 3:]
        # "sharp" = paint the image itself: the stroke compiler does the one colour
        # quantisation at the end (training on an already-quantised target and then
        # quantising again stacked two errors, ~2-3 dB of visible softness)
        sharp = (mb[:, 1] == SHARP).to(dev)[:, None, None, None]
        tgt = torch.where(sharp, src, tgt)
        p = torch.randint(0, n_ph, (len(mb),), device=dev) if ph is None else torch.full((len(mb),), ph, device=dev)
        ctx = E[mb[:, 0].to(dev), mb[:, 1].to(dev), p]
        if torch.rand(()) < 0.5:  # flips: free augmentation
            src, tgt = src.flip(3), tgt.flip(3)
        return src, tgt, ctx

    net = FiLMUNet().to(dev).to(memory_format=torch.channels_last)
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location=dev)["state_dict"])
    print(f"policy params {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M")
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.05)
    t = time.time()
    for step in range(1, args.steps + 1):
        xb, mb = q.get()
        src, tgt, ctx = batch_to(xb, mb)
        canvas, need = make_canvas(tgt)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            colour, mlog = net(src, canvas, ctx)
        colour = colour.float()
        loss = F.l1_loss(colour, tgt) + 0.5 * grad_l1(colour, tgt) + \
            0.3 * F.binary_cross_entropy_with_logits(mlog.float(), need)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0:
            print(f"step {step}: loss {loss.item():.4f}  {time.time() - t:.0f}s", flush=True)
        if step % 5000 == 0 or step == args.steps:
            torch.save({"state_dict": net.state_dict(), "step": step}, CKPT)
            evaluate(net, X, meta, va, E, idx["styles"], batch_to)


@torch.no_grad()
def evaluate(net, X, meta, va, E, styles, batch_to):
    """Held-out images: colour-map PSNR vs the style teacher, against the trivial 'copy the
    source' baseline (shows whether the policy actually follows the instruction), and
    mask accuracy on synthetic closed-loop states."""
    net.eval()
    torch.manual_seed(123)
    res = {s: [[], [], []] for s in styles}
    for i in range(0, min(len(va), 2400), 48):
        b = va[i:i + 48]
        xb, mb = torch.from_numpy(np.ascontiguousarray(X[b])), torch.from_numpy(meta[b])
        src, tgt, ctx = batch_to(xb, mb, ph=0)
        canvas, need = make_canvas(tgt)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            colour, mlog = net(src, canvas, ctx)
        mse = ((colour.float() - tgt) ** 2).flatten(1).mean(1)
        base = ((src - tgt) ** 2).flatten(1).mean(1)
        acc = ((mlog.float() > 0).float() == need).float().flatten(1).mean(1)
        for k, si in enumerate(mb[:, 1].tolist()):
            res[styles[si]][0].append(mse[k].item())
            res[styles[si]][1].append(base[k].item())
            res[styles[si]][2].append(acc[k].item())
    for s, (m, bse, a) in res.items():
        if m:
            print(f"  [val] {s:9s} policy PSNR {10 * np.log10(1 / np.mean(m)):.2f} dB | copy-source baseline "
                  f"{10 * np.log10(1 / np.mean(bse)):.2f} dB | paint-mask acc {np.mean(a) * 100:.1f}%", flush=True)
    net.train()


if __name__ == "__main__":
    main()
