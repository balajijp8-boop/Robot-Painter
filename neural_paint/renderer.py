"""Differentiable stroke renderer (PyTorch) — the actual mechanism needed
to move toward photorealistic reproduction: instead of a greedy heuristic
placing strokes once (stroke_plan/generator.py), strokes here are
parametric (quadratic Bezier control points + width + color + opacity)
and rendered in a fully differentiable way, so gradient descent can
directly optimize stroke placement/color against a target image. This is
the "differentiable stroke-based rendering" approach referenced in
docs/RESOURCES.md (Compositional Neural Painter) — the generator.py
gradient-following-blob approach cannot converge to this regardless of
how many layers it's given (verified: 25x more strokes barely moved the
fidelity metric).

Each stroke is a soft-edged shape: sample K points along its Bezier
curve, and for every canvas pixel take a sigmoid falloff of the distance
to the nearest sampled point vs. the stroke's width — this is what makes
it differentiable (a hard raster mask is not).
"""
from __future__ import annotations

import torch
import torch.utils.checkpoint

N_BEZIER_SAMPLES = 16
EDGE_SHARPNESS = 3.0  # default/legacy value; optimize.py now anneals this per-iteration instead


def bezier_points(control_points: torch.Tensor, n_samples: int = N_BEZIER_SAMPLES) -> torch.Tensor:
    """control_points: (N, 3, 2) in pixel coords (p0, p1, p2). Returns (N, n_samples, 2)."""
    t = torch.linspace(0, 1, n_samples, device=control_points.device, dtype=control_points.dtype)
    t = t.view(1, n_samples, 1)
    p0, p1, p2 = control_points[:, 0:1], control_points[:, 1:2], control_points[:, 2:3]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t**2 * p2


def render_strokes(
    control_points: torch.Tensor,  # (N, 3, 2) pixel coords
    widths: torch.Tensor,  # (N,) pixel radius
    colors: torch.Tensor,  # (N, 3) in [0, 1]
    opacities: torch.Tensor,  # (N,) in [0, 1]
    canvas_h: int,
    canvas_w: int,
    background: tuple[float, float, float] = (1.0, 1.0, 1.0),
    chunk_size: int = 128,
    use_checkpointing: bool = True,
    edge_sharpness: float = EDGE_SHARPNESS,
) -> torch.Tensor:
    """Composites strokes in order (index 0 first / bottom, last on top).
    Returns (H, W, 3) in [0, 1]. Fully differentiable w.r.t. every input.

    The expensive part (distance from every pixel to every stroke's
    sampled Bezier points) is batched across up to `chunk_size` strokes
    per torch.cdist call instead of one call per stroke — one Python-loop
    iteration per stroke was dominated by per-call kernel-launch overhead,
    not actual compute (confirmed: batching gave a large wall-clock
    speedup on the same GPU, same result).

    Compositing is an ordered per-chunk loop (alpha blending is inherently
    sequential), and autograd normally retains every chunk's intermediate
    canvas state for backward — confirmed directly (real CUDA OOM, not
    just a large-tensor guess) that this blows past 8GB VRAM around
    300-350 strokes at 512px. `use_checkpointing` wraps each chunk in
    torch.utils.checkpoint: only the chunk's inputs are kept, and the
    forward is recomputed during backward instead of stored — trades
    ~1.3-1.5x more compute for a large memory reduction, worth it for an
    optimization run with many strokes and time to spare, not worth it
    for a quick single render (e.g. sim/paint_stroke-style one-shot use).
    """
    device, dtype = control_points.device, control_points.dtype
    ys, xs = torch.meshgrid(
        torch.arange(canvas_h, device=device, dtype=dtype),
        torch.arange(canvas_w, device=device, dtype=dtype),
        indexing="ij",
    )
    pixel_grid = torch.stack([xs, ys], dim=-1).reshape(-1, 2)  # (H*W, 2), (x, y)

    canvas = torch.tensor(background, device=device, dtype=dtype).view(1, 1, 3).expand(canvas_h, canvas_w, 3).clone()

    n = control_points.shape[0]
    bpts = bezier_points(control_points)  # (N, K, 2)
    k = bpts.shape[1]

    def process_chunk(canvas_in, chunk_bpts, chunk_widths, chunk_colors, chunk_opacities):
        chunk_n = chunk_widths.shape[0]
        dists = torch.cdist(pixel_grid, chunk_bpts.reshape(-1, 2))  # (H*W, chunk*K)
        dists = dists.view(canvas_h * canvas_w, chunk_n, k)
        min_dist = dists.min(dim=2).values  # (H*W, chunk)
        alpha = torch.sigmoid((chunk_widths.view(1, -1) - min_dist) * edge_sharpness)
        alpha = alpha * chunk_opacities.view(1, -1)
        alpha = alpha.view(canvas_h, canvas_w, chunk_n)

        c = canvas_in
        for j in range(chunk_n):
            a = alpha[:, :, j : j + 1]
            c = c * (1 - a) + chunk_colors[j].view(1, 1, 3) * a
        return c

    for chunk_start in range(0, n, chunk_size):
        chunk_end = min(chunk_start + chunk_size, n)
        args = (
            canvas,
            bpts[chunk_start:chunk_end],
            widths[chunk_start:chunk_end],
            colors[chunk_start:chunk_end],
            opacities[chunk_start:chunk_end],
        )
        if use_checkpointing:
            canvas = torch.utils.checkpoint.checkpoint(process_chunk, *args, use_reentrant=False)
        else:
            canvas = process_chunk(*args)

    return canvas
