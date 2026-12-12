"""VLA paint policy (CLIPort-style dense action maps).

observation : target image tile + current canvas tile (what the camera sees)
language    : instruction, encoded with the frozen SmolVLM backbone (vla.vlm_encoder)
action      : per-pixel paint map = colour to lay at each pixel + where paint is needed

The action maps go through the stroke compiler (stroke_plan.vector_paint.plan_from_labels)
to become robot brush strokes. The network is fully convolutional, so it trains on
128px tiles and runs on a whole canvas at once. Closed loop: after the robot paints,
the rendered canvas is fed back as the observation and the policy outputs the
correction paint map (mask = only where the canvas is still wrong).
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

CTX_DIM = 1536


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU())


class FiLMUNet(nn.Module):
    def __init__(self, ch=(32, 64, 128, 256), ctx_dim=CTX_DIM):
        super().__init__()
        self.inc = block(6, ch[0])
        self.downs = nn.ModuleList([nn.Sequential(nn.Conv2d(ch[i], ch[i], 3, 2, 1), block(ch[i], ch[i + 1]))
                                    for i in range(len(ch) - 1)])
        self.ups = nn.ModuleList([block(ch[i + 1] + ch[i], ch[i]) for i in reversed(range(len(ch) - 1))])
        film_ch = [ch[-1]] + [ch[i] for i in reversed(range(len(ch) - 1))]
        self.film_ch = film_ch
        self.ctx = nn.Sequential(nn.Linear(ctx_dim, 512), nn.SiLU(), nn.Linear(512, 2 * sum(film_ch)))
        self.head = nn.Conv2d(ch[0], 4, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def _film(self, x, gb):
        g, b = gb.chunk(2, 1)
        return x * (1 + g[..., None, None]) + b[..., None, None]

    def forward(self, target, canvas, ctx):
        """target, canvas: (B,3,H,W) in [0,1]; ctx: (B,CTX_DIM). H, W multiples of 8.
        Returns colour map (B,3,H,W) in [0,1] and paint-mask logits (B,1,H,W)."""
        films = self.ctx(ctx.float()).split([2 * c for c in self.film_ch], 1)
        x = self.inc(torch.cat([target, canvas], 1) * 2 - 1)
        skips = [x]
        for d in self.downs:
            x = d(x)
            skips.append(x)
        x = self._film(x, films[0])
        skips.pop()
        for k, up in enumerate(self.ups):
            s = skips.pop()
            x = F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False)
            x = self._film(up(torch.cat([x, s], 1)), films[k + 1])
        out = self.head(x)
        colour = (target + out[:, :3]).clamp(0, 1)  # residual on the target: "copy" is the easy default
        return colour, out[:, 3:]


@torch.no_grad()
def run_full(policy: FiLMUNet, target, canvas, ctx, device="cuda"):
    """Whole-canvas inference. target/canvas: HxWx3 uint8 numpy; ctx: (CTX_DIM,) numpy.
    Returns colour map HxWx3 uint8 and paint mask HxW bool."""
    import numpy as np
    h, w = target.shape[:2]
    ph, pw = (-h) % 8, (-w) % 8
    t = torch.from_numpy(target).permute(2, 0, 1)[None].float().div(255)
    c = torch.from_numpy(canvas).permute(2, 0, 1)[None].float().div(255)
    t = F.pad(t, (0, pw, 0, ph), mode="replicate").to(device)
    c = F.pad(c, (0, pw, 0, ph), mode="replicate").to(device)
    k = torch.from_numpy(np.asarray(ctx, np.float32))[None].to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
        colour, mask = policy(t, c, k)
    colour = (colour[0, :, :h, :w].float().permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    return colour, (mask[0, 0, :h, :w].float() > 0).cpu().numpy()
