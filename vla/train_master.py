"""Fine-tune the human-trained VLA to paint in the old-master layers (vla.master).

Batches mix:
  * master transitions on corpus photos: canvas after layer k -> canvas after the next
    layer (imprimatura -> umber underpainting -> colour underpainting -> glazes), with
    the master instructions (vla.master.MASTER_PHRASES)
  * human painting-video stage transitions (vla.human_process), now including the CC
    old-master / glazing portrait videos (out/human_videos/master)
  * the original instruction-style data, so sharp / poster / loose / portrait are kept

    python -m vla.train_master [--steps 6000]
"""
from __future__ import annotations

import argparse
import os
import queue
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

from .master import MASTER_PHRASES, stage_image
from .policy import FiLMUNet
from .train_human import HUMAN_PHRASES, load_human_pairs
from .train_policy import DATA, MASK_THR, SHARP, grad_l1, make_canvas

# distinct canvas states of the layer recipe (scumbles share their glaze's look)
LEVELS = [-1, 0, 1, 2, 3, 5, 7]
SIDE = 768  # corpus crops come from images resized to 768px long side


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--init", default="out/vla_policy_human.pt")
    ap.add_argument("--out", default="out/vla_policy_master.pt")
    args = ap.parse_args()
    dev = "cuda"
    torch.backends.cudnn.benchmark = True

    from .vlm_encoder import VLMEncoder
    enc = VLMEncoder(dev)
    M_txt = enc.encode_instructions(MASTER_PHRASES).float()
    H_txt = enc.encode_instructions(HUMAN_PHRASES).float()
    seqs = load_human_pairs()
    H_img = torch.cat([enc.encode_images([s[-1] for s in seqs[i:i + 16]]) for i in range(0, len(seqs), 16)]).float()
    del enc
    torch.cuda.empty_cache()
    print(f"{len(seqs)} human painting sequences", flush=True)

    X = np.load(os.path.join(DATA, "crops.npy"), mmap_mode="r")
    meta = np.load(os.path.join(DATA, "meta.npy"))
    E = torch.from_numpy(np.load(os.path.join(DATA, "vlm_emb.npy")).astype(np.float32)).to(dev)
    n_ph = E.shape[2]
    q: queue.Queue = queue.Queue(maxsize=3)
    B = 32

    def loader():
        r = np.random.default_rng(threading.get_ident() % 1000)
        while True:
            b = np.sort(r.choice(len(meta), B, replace=False))
            xb = np.ascontiguousarray(X[b])
            # master transitions are built on the CPU in the loader threads
            ks = r.integers(0, len(LEVELS) - 1, B)
            can = np.stack([stage_image(x[..., :3], LEVELS[k], SIDE) for x, k in zip(xb, ks)])
            nxt = np.stack([stage_image(x[..., :3], LEVELS[k + 1], SIDE) for x, k in zip(xb, ks)])
            q.put((torch.from_numpy(xb), torch.from_numpy(meta[b]), torch.from_numpy(can), torch.from_numpy(nxt)))

    for _ in range(2):
        threading.Thread(target=loader, daemon=True).start()
    rng = np.random.default_rng(0)
    to_t = lambda a: a.to(dev).permute(0, 3, 1, 2).float().div(255)

    def human_batch(n):
        t, c, o, ids = [], [], [], []
        for _ in range(n):
            i = rng.integers(len(seqs))
            s = seqs[i]
            k = rng.integers(0, 7)
            h, w = s.shape[1:3]
            y, x = rng.integers(0, h - 128 + 1), rng.integers(0, w - 128 + 1)
            crop = s[:, y:y + 128, x:x + 128]
            t.append(crop[-1]); c.append(crop[k]); o.append(crop[k + 1]); ids.append(i)
        f = lambda a: to_t(torch.from_numpy(np.stack(a)))
        ctx = torch.cat([H_img[ids], H_txt[torch.randint(0, len(HUMAN_PHRASES), (n,))]], 1)
        return f(t), f(c), f(o), ctx

    net = FiLMUNet().to(dev).to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(args.init, map_location=dev)["state_dict"])
    opt = torch.optim.AdamW(net.parameters(), 2e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=args.steps, pct_start=0.05)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        xb, mb, can_m, nxt_m = q.get()
        # style data (keeps the original behaviours)
        sx = to_t(xb[:10])
        s_src, s_tgt = sx[:, :3], sx[:, 3:]
        s_tgt = torch.where((mb[:10, 1] == SHARP).to(dev)[:, None, None, None], s_src, s_tgt)
        s_ctx = E[mb[:10, 0].to(dev), mb[:10, 1].to(dev), torch.randint(0, n_ph, (10,), device=dev)]
        s_can, s_need = make_canvas(s_tgt)
        # master layer transitions
        m_src = to_t(xb[10:22])[:, :3]
        m_can, m_tgt = to_t(can_m[10:22].float()), to_t(nxt_m[10:22].float())
        m_ctx = torch.cat([E[mb[10:22, 0].to(dev), mb[10:22, 1].to(dev), 0, :576],
                           M_txt[torch.randint(0, len(MASTER_PHRASES), (12,))]], 1)
        # human video transitions
        h_src, h_can, h_tgt, h_ctx = human_batch(10)
        src = torch.cat([s_src, m_src, h_src])
        can = torch.cat([s_can, m_can, h_can])
        tgt = torch.cat([s_tgt, m_tgt, h_tgt])
        ctx = torch.cat([s_ctx, m_ctx, h_ctx])
        # the policy must not key on which training photo it is (1,200 image embeddings are
        # an ID it can memorise): shuffle half the image embeddings across the batch and
        # jitter the rest, so it reads the target / canvas pixels and the instruction
        n = len(ctx)
        perm = torch.randperm(n, device=dev)
        swap = (torch.rand(n, 1, device=dev) < 0.5)
        img_e = torch.where(swap, ctx[perm, :576], ctx[:, :576])
        ctx = torch.cat([img_e + 0.3 * img_e.std() * torch.randn_like(img_e), ctx[:, 576:]], 1)
        need = torch.cat([s_need, ((m_can - m_tgt).abs().amax(1, keepdim=True) > MASK_THR).float(),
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
                ml = F.l1_loss(colour[10:22], tgt[10:22]).item()
                base = F.l1_loss(m_can, m_tgt).item()
            print(f"step {step}: loss {loss.item():.4f} | master-layer L1 {ml:.4f} vs no-change {base:.4f}  "
                  f"{time.time() - t0:.0f}s", flush=True)
        if step % 1000 == 0:
            torch.save({"state_dict": net.state_dict(), "step": step, "master_phrases": MASTER_PHRASES}, args.out)
    torch.save({"state_dict": net.state_dict(), "step": args.steps, "master_phrases": MASTER_PHRASES}, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
