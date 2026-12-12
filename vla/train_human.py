"""Fine-tune the VLA paint policy to paint the way humans do, stage by stage.

Batches mix:
  * human demonstrations - stage transitions from real painting videos
    (vla.human_process): target = finished painting, observation = canvas at stage k,
    action = the painter's canvas at stage k+1 (+ mask of what they changed)
  * photo transitions - the corpus photos taken through the same rough-to-fine
    progression measured from those videos (human_model.json blur_curve), so the
    behaviour transfers from paintings to photographs
  * the original instruction-style data (sharp / poster / loose / portrait), so those
    behaviours are kept

    python -m vla.train_human [--steps 8000]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import threading
import queue
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .policy import FiLMUNet
from .train_policy import DATA, MASK_THR, SHARP, grad_l1, make_canvas

HUMAN_PHRASES = [
    "paint it like a human painter, stage by stage",
    "paint like an artist: block in big shapes first, then refine",
    "human painting process, rough to detailed",
    "start loose with big brushes and finish with the details",
    "paint it the way a real painter would",
    "build the painting up in layers like a person",
]
STAGES = "out/human_videos/stages"
CROP = 128


def load_human_pairs():
    names = sorted({os.path.basename(p).rsplit("_s", 1)[0] for p in glob.glob(os.path.join(STAGES, "*_s0.png"))})
    seqs = []
    for n in names:
        st = [cv2.cvtColor(cv2.imread(os.path.join(STAGES, f"{n}_s{k}.png")), cv2.COLOR_BGR2RGB) for k in range(8)]
        if min(st[0].shape[:2]) < CROP:
            continue
        # keep only clean demonstrations: the canvas must move steadily toward the
        # finished painting (drops videos where the "canvas" crop is mostly a room,
        # audience or camera moves)
        d = np.array([np.abs(x.astype(np.float32) - st[-1].astype(np.float32)).mean() for x in st])
        steady = np.mean(np.diff(d) <= 1.0)
        if d[0] > 12 and steady >= 0.85 and d[3] < 0.8 * d[0]:
            seqs.append(np.stack(st))
    return seqs


def gaussian(x, sigma):
    """Per-sample Gaussian blur, x (B,3,H,W), sigma (B,) in px."""
    out = torch.empty_like(x)
    for i, s in enumerate(sigma.tolist()):
        if s < 0.3:
            out[i] = x[i]
            continue
        k = int(2 * round(3 * s) + 1)
        g = torch.exp(-((torch.arange(k, device=x.device) - k // 2) ** 2) / (2 * s * s))
        g = (g / g.sum()).view(1, 1, 1, -1).repeat(3, 1, 1, 1)
        y = F.conv2d(F.pad(x[i:i + 1], (k // 2, k // 2, 0, 0), mode="replicate"), g, groups=3)
        out[i] = F.conv2d(F.pad(y, (0, 0, k // 2, k // 2), mode="replicate"), g.transpose(2, 3), groups=3)[0]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--init", default="out/vla_policy.pt")
    ap.add_argument("--out", default="out/vla_policy_human.pt")
    args = ap.parse_args()
    dev = "cuda"
    torch.backends.cudnn.benchmark = True
    hm = json.load(open("out/human_model.json"))
    prog = np.array(hm["stage_progress"])
    blur_rel = np.array(hm["blur_curve"])  # sigma / canvas long side at each stage

    from .vlm_encoder import VLMEncoder
    enc = VLMEncoder(dev)
    H_txt = enc.encode_instructions(HUMAN_PHRASES).float()  # (P, 960)
    seqs = load_human_pairs()
    H_img = torch.cat([enc.encode_images([s[-1] for s in seqs[i:i + 16]]) for i in range(0, len(seqs), 16)]).float()
    del enc
    torch.cuda.empty_cache()
    print(f"{len(seqs)} human painting sequences; stage blur (rel) {np.round(blur_rel, 4).tolist()}")

    X = np.load(os.path.join(DATA, "crops.npy"), mmap_mode="r")
    meta = np.load(os.path.join(DATA, "meta.npy"))
    E = torch.from_numpy(np.load(os.path.join(DATA, "vlm_emb.npy")).astype(np.float32)).to(dev)
    n_ph = E.shape[2]
    q: queue.Queue = queue.Queue(maxsize=6)
    B = 32

    def loader():
        r = np.random.default_rng(threading.get_ident() % 1000)
        while True:
            b = np.sort(r.choice(len(meta), B, replace=False))
            q.put((torch.from_numpy(np.ascontiguousarray(X[b])), torch.from_numpy(meta[b])))

    for _ in range(3):
        threading.Thread(target=loader, daemon=True).start()
    rng = np.random.default_rng(0)

    def human_batch(n):
        t, c, o = [], [], []
        ids = []
        for _ in range(n):
            i = rng.integers(len(seqs))
            s = seqs[i]
            k = rng.integers(0, 7)
            h, w = s.shape[1:3]
            y, x = rng.integers(0, h - CROP + 1), rng.integers(0, w - CROP + 1)
            crop = s[:, y:y + CROP, x:x + CROP]
            t.append(crop[-1]); c.append(crop[k]); o.append(crop[k + 1]); ids.append(i)
        f = lambda a: torch.from_numpy(np.stack(a)).to(dev).permute(0, 3, 1, 2).float().div(255)
        ctx = torch.cat([H_img[ids], H_txt[torch.randint(0, len(HUMAN_PHRASES), (n,))]], 1)
        return f(t), f(c), f(o), ctx

    def photo_batch(xb, mb):
        xb = xb.to(dev).permute(0, 3, 1, 2).float().div(255)
        src = xb[:, :3]
        n = len(src)
        k = torch.randint(0, 7, (n,))
        S = 768.0  # crops come from images resized to 768px long side
        sig_now = torch.tensor(blur_rel[k.numpy()] * S, dtype=torch.float32)
        sig_next = torch.tensor(blur_rel[k.numpy() + 1] * S, dtype=torch.float32)
        canvas = gaussian(src, sig_now)
        canvas[k == 0] = 1.0  # stage 0 = blank canvas
        nxt = gaussian(src, sig_next)
        ctx = torch.cat([E[mb[:, 0].to(dev), mb[:, 1].to(dev), 0, :576], H_txt[torch.randint(0, len(HUMAN_PHRASES), (n,))]], 1)
        return src, canvas, nxt, ctx

    def style_batch(xb, mb):
        xb = xb.to(dev).permute(0, 3, 1, 2).float().div(255)
        src, tgt = xb[:, :3], xb[:, 3:]
        tgt = torch.where((mb[:, 1] == SHARP).to(dev)[:, None, None, None], src, tgt)
        ctx = E[mb[:, 0].to(dev), mb[:, 1].to(dev), torch.randint(0, n_ph, (len(mb),), device=dev)]
        canvas, need = make_canvas(tgt)
        return src, canvas, tgt, ctx, need

    net = FiLMUNet().to(dev).to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(args.init, map_location=dev)["state_dict"])
    opt = torch.optim.AdamW(net.parameters(), 2e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=args.steps, pct_start=0.05)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        xb, mb = q.get()
        s_src, s_can, s_tgt, s_ctx, s_need = style_batch(xb[:12], mb[:12])
        p_src, p_can, p_tgt, p_ctx = photo_batch(xb[12:22], mb[12:22])
        h_src, h_can, h_tgt, h_ctx = human_batch(10)
        src = torch.cat([s_src, p_src, h_src])
        can = torch.cat([s_can, p_can, h_can])
        tgt = torch.cat([s_tgt, p_tgt, h_tgt])
        ctx = torch.cat([s_ctx, p_ctx, h_ctx])
        need = torch.cat([s_need, ((p_can - p_tgt).abs().amax(1, keepdim=True) > MASK_THR).float(),
                          ((h_can - h_tgt).abs().amax(1, keepdim=True) > MASK_THR).float()])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            colour, mlog = net(src, can, ctx)
        colour = colour.float()
        loss = F.l1_loss(colour, tgt) + 0.5 * grad_l1(colour, tgt) + \
            0.3 * F.binary_cross_entropy_with_logits(mlog.float(), need)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0:
            with torch.no_grad():
                hl = F.l1_loss(colour[22:], tgt[22:]).item()
                base = F.l1_loss(h_can, h_tgt).item()  # "change nothing" baseline on human data
            print(f"step {step}: loss {loss.item():.4f} | human-stage L1 {hl:.4f} vs no-change {base:.4f}  "
                  f"{time.time() - t0:.0f}s", flush=True)
    torch.save({"state_dict": net.state_dict(), "step": args.steps, "human_phrases": HUMAN_PHRASES}, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
