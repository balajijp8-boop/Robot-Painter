"""Optimizes N strokes' parameters directly against a target image via
gradient descent (Adam) through the differentiable renderer — this is the
actual mechanism that can move toward photorealistic reproduction, unlike
stroke_plan/generator.py's one-shot greedy placement.

Raw parameters are unconstrained reals; sigmoid/softplus map them into
valid ranges (position in canvas, width positive, color/opacity in [0,1])
so Adam can optimize freely without manual clamping breaking gradients at
the boundary.

    python -m neural_paint.optimize <image> [--strokes 150] [--iters 1000] [--size 128]
"""
from __future__ import annotations

import argparse
import os
import time

import cv2
import numpy as np
import torch

from .renderer import bezier_points, render_strokes

MIN_WIDTH = 0.6
# Sigmoid edge-falloff sharpness, annealed low->high over the run: soft early
# (wide gradient support lets strokes relocate freely without getting stuck),
# sharp by the end (confirmed directly — the fixed EDGE_SHARPNESS=3.0 this
# replaced left every stroke, including few-px pupils/mouth lines, with a
# visibly blurred ~1.5px falloff band that was a large fraction of the
# stroke's own size; this showed up as "out of focus" detail even with a low
# reconstruction loss, since blurred-but-correctly-placed strokes still score
# well on a pixel MSE).
EDGE_SHARPNESS_START = 3.0
EDGE_SHARPNESS_END = 25.0


def logit(p: torch.Tensor) -> torch.Tensor:
    p = p.clamp(1e-4, 1 - 1e-4)
    return torch.log(p / (1 - p))


def init_strokes(
    target: torch.Tensor, n_strokes: int, canvas_h: int, canvas_w: int, device: str,
    dark_seed_frac: float = 0.0, dark_seed_percentile: float = 0.15,
):
    """target: (H, W, 3) in [0,1]. Colors are seeded from the target image
    at each stroke's initial position — converges much faster than random
    color init, since strokes start roughly the right hue immediately.

    `dark_seed_frac` biases that many strokes' starting position toward the
    image's darkest pixels (clustered into a short dab, not a long random
    stroke) instead of a uniform-random canvas position. Confirmed directly
    this was needed, not just the edge-weighted loss alone: a tiny high-
    contrast feature like a pupil covers so few pixels that even with
    edge-weighting, pure gradient descent from a uniform-random init rarely
    discovers that placing a stroke exactly there helps - plain bad luck of
    where strokes start outweighs the gradient signal once they're already
    somewhere else. Seeding some strokes directly at the darkest pixels
    (pupils, outlines - the exact features this project keeps losing) gives
    gradient descent a head start at the right place instead of hoping it
    wanders there from a random one.
    """
    n_dark = int(n_strokes * dark_seed_frac)
    luminance = target.mean(dim=-1)
    dark_coords = None
    if n_dark > 0:
        threshold = torch.quantile(luminance.flatten(), dark_seed_percentile)
        dark_coords = torch.nonzero(luminance <= threshold)  # (M, 2) as (y, x)
        if dark_coords.shape[0] == 0:
            n_dark = 0  # flat/bright image with nothing dark enough to seed on

    n_random = n_strokes - n_dark
    xs_r = torch.rand(n_random, 3, device=device) * canvas_w
    ys_r = torch.rand(n_random, 3, device=device) * canvas_h

    if n_dark > 0:
        idx = torch.randint(0, dark_coords.shape[0], (n_dark,), device=device)
        centers = dark_coords[idx].to(target.dtype)  # (n_dark, 2) as (y, x)
        jitter = 2.0  # px — keeps the 3 control points close to the seed (a short dab), not a long random stroke
        xs_d = (centers[:, 1:2] + (torch.rand(n_dark, 3, device=device) - 0.5) * 2 * jitter).clamp(0, canvas_w - 1)
        ys_d = (centers[:, 0:1] + (torch.rand(n_dark, 3, device=device) - 0.5) * 2 * jitter).clamp(0, canvas_h - 1)
        xs = torch.cat([xs_r, xs_d], dim=0)
        ys = torch.cat([ys_r, ys_d], dim=0)
    else:
        xs, ys = xs_r, ys_r

    cp_raw = torch.stack([logit(xs / canvas_w), logit(ys / canvas_h)], dim=-1)  # (N, 3, 2), unconstrained

    center_x = (xs[:, 1] / canvas_w).clamp(0, 1)
    center_y = (ys[:, 1] / canvas_h).clamp(0, 1)
    px = (center_x * (canvas_w - 1)).long()
    py = (center_y * (canvas_h - 1)).long()
    seed_colors = target[py, px]  # (N, 3)
    color_raw = logit(seed_colors.clamp(0.02, 0.98))

    width_raw = torch.full((n_strokes,), 1.0, device=device)  # softplus(1.0)+MIN_WIDTH =~ 1.9px
    opacity_raw = logit(torch.full((n_strokes,), 0.85, device=device))

    for t in (cp_raw, width_raw, color_raw, opacity_raw):
        t.requires_grad_(True)
    return cp_raw, width_raw, color_raw, opacity_raw


def materialize(cp_raw, width_raw, color_raw, opacity_raw, canvas_h, canvas_w):
    cp_x = torch.sigmoid(cp_raw[..., 0]) * canvas_w
    cp_y = torch.sigmoid(cp_raw[..., 1]) * canvas_h
    control_points = torch.stack([cp_x, cp_y], dim=-1)
    widths = torch.nn.functional.softplus(width_raw) + MIN_WIDTH
    colors = torch.sigmoid(color_raw)
    opacities = torch.sigmoid(opacity_raw)
    return control_points, widths, colors, opacities


def load_target(image_path: str, size: int, device: str) -> torch.Tensor:
    bgr = cv2.imread(image_path)
    h, w = bgr.shape[:2]
    scale = size / max(h, w)
    bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.tensor(rgb, device=device)


def compute_edge_weight(target: torch.Tensor, strength: float, device: str) -> torch.Tensor:
    """A plain per-pixel MSE barely feels a tiny high-contrast feature like a
    pupil - confirmed directly on a real run: outline edges got crisp once
    EDGE_SHARPNESS was annealed up, but the eyes themselves stayed a pale
    blob, because a 2-3px pupil's share of total squared error is too small
    to pull a stroke toward it against competing pressure from the much
    larger flat regions. This mirrors the exact bug already fixed once in
    stroke_plan/generator.py's patch-trigger logic (mean error drowns out a
    single standout pixel) - same root cause, different pipeline.

    Returns an (H, W) weight map, 1.0 in flat regions and >1.0 near strong
    local gradients in the target (dilated a couple px so it covers a small
    feature's interior, not just its boundary ring), so the loss below can
    multiply it in and give edge/detail pixels outsized pull on the strokes
    that land there.
    """
    gray = cv2.cvtColor((target.cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx**2 + gy**2)
    mag = cv2.dilate(mag, np.ones((3, 3), np.uint8))
    mag = mag / (mag.max() + 1e-6)
    weight = 1.0 + strength * mag
    return torch.tensor(weight, device=device, dtype=target.dtype)


def main() -> None:
    parser = argparse.ArgumentParser(description="Differentiable stroke optimization against a target image.")
    parser.add_argument("image")
    parser.add_argument("--out", default="out/neural_paint_result.png")
    parser.add_argument("--strokes", type=int, default=150)
    parser.add_argument("--iters", type=int, default=1000)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--length-penalty", type=float, default=0.0,
                         help="penalizes mean Bezier arc length — without it the optimizer finds long, thin, "
                              "softly-overlapping curves (confirmed: mean length/width ratio 51x on the overnight "
                              "run) that only look right in this renderer's own soft blending, not realistic "
                              "brush dabs and not transferable to the hard-edged cv2 renderer used elsewhere.")
    parser.add_argument("--edge-weight", type=float, default=6.0,
                         help="up-weights the reconstruction loss near strong local gradients in the target "
                              "(eyes, mouth lines, outlines) so small high-contrast features actually pull "
                              "strokes toward them instead of being averaged away by flat regions. 0 disables it.")
    parser.add_argument("--dark-seed-frac", type=float, default=0.35,
                         help="fraction of strokes initialized as a short dab centered on one of the image's "
                              "darkest pixels (outlines, pupils) instead of a uniform-random canvas position, "
                              "so gradient descent doesn't have to get lucky to find small high-contrast detail.")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--snapshot-every", type=int, default=500, help="numbered progress image + param checkpoint")
    parser.add_argument("--snapshot-dir", default="out/neural_paint_snapshots")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}", flush=True)

    target = load_target(args.image, args.size, device)
    canvas_h, canvas_w = target.shape[0], target.shape[1]
    print(f"target: {canvas_w}x{canvas_h}  strokes: {args.strokes}  iters: {args.iters}", flush=True)

    edge_weight_map = compute_edge_weight(target, args.edge_weight, device) if args.edge_weight > 0 else None

    cp_raw, width_raw, color_raw, opacity_raw = init_strokes(
        target, args.strokes, canvas_h, canvas_w, device, dark_seed_frac=args.dark_seed_frac,
    )
    optimizer = torch.optim.Adam([cp_raw, width_raw, color_raw, opacity_raw], lr=args.lr)

    out_dir = os.path.dirname(args.out) or "."
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(args.snapshot_dir, exist_ok=True)
    loss_log_path = os.path.join(args.snapshot_dir, "loss.csv")
    with open(loss_log_path, "w") as f:
        f.write("iter,loss,recon_loss,elapsed_s\n")

    t0 = time.time()
    for it in range(args.iters):
        optimizer.zero_grad()
        progress = it / max(1, args.iters - 1)
        edge_sharpness = EDGE_SHARPNESS_START * (EDGE_SHARPNESS_END / EDGE_SHARPNESS_START) ** progress
        control_points, widths, colors, opacities = materialize(cp_raw, width_raw, color_raw, opacity_raw, canvas_h, canvas_w)
        rendered = render_strokes(control_points, widths, colors, opacities, canvas_h, canvas_w, edge_sharpness=edge_sharpness)
        sq_err = (rendered - target) ** 2
        recon_loss = torch.mean(sq_err)  # unweighted, kept for logging so runs stay comparable
        if edge_weight_map is not None:
            loss = torch.mean(sq_err.mean(dim=-1) * edge_weight_map)
        else:
            loss = recon_loss
        if args.length_penalty > 0:
            bpts = bezier_points(control_points)
            arc_length = torch.diff(bpts, dim=1).norm(dim=-1).sum(dim=1)  # (N,)
            loss = loss + args.length_penalty * arc_length.mean()
        loss.backward()
        optimizer.step()

        if it % args.log_every == 0 or it == args.iters - 1:
            elapsed = time.time() - t0
            print(f"iter {it:5d}  loss {loss.item():.6f}  recon {recon_loss.item():.6f}  sharpness {edge_sharpness:.1f}  elapsed {elapsed:.1f}s", flush=True)
            with open(loss_log_path, "a") as f:
                f.write(f"{it},{loss.item():.6f},{recon_loss.item():.6f},{elapsed:.1f}\n")
            img = (rendered.detach().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            cv2.imwrite(args.out, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

        if it % args.snapshot_every == 0 or it == args.iters - 1:
            img = (rendered.detach().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            cv2.imwrite(os.path.join(args.snapshot_dir, f"iter_{it:06d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            torch.save(
                {"cp_raw": cp_raw, "width_raw": width_raw, "color_raw": color_raw, "opacity_raw": opacity_raw,
                 "iter": it, "canvas_h": canvas_h, "canvas_w": canvas_w},
                os.path.join(args.snapshot_dir, "checkpoint.pt"),
            )

    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
