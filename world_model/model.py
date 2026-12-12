"""Learned world model of the painting robot: predicts what the simulated arm will
actually paint for a planned stroke, without running the physics.

state  = brush tip xy before the stroke (the arm's joint configuration is a function of
         it: IK with a fixed rest-posture null-space term)
action = planned stroke (start xy, end xy, width), canvas-metric (meters)
output = the executed brush-contact path, as K points resampled along it (offsets
         from the planned segment, in 0.1mm units), plus log(physics steps) the
         stroke takes (-> wall-clock estimate)

Trained on the per-stroke logs sim/paint_4k.py writes (out/_<tag>_chunks/*.pkl):
every stroke ever executed there is a (state, action, outcome) sample. Rendering a
predicted path onto the canvas is the same stamp() the sim uses, so a whole
painting can be "imagined" in seconds instead of the sim's 20-40 minutes.

    python -m world_model.train          # train on all logged runs
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from sim.paint_4k import CANVAS_HALF, CANVAS_POS

K = 16  # resampled contact-path points
OFF_SCALE = 1e-4  # offsets predicted in 0.1mm units
MAX_OFF_M = 3e-4
CANVAS_W_M = 2 * CANVAS_HALF[0]


def px_to_m(p, w):
    """Canvas pixel coords -> meters from the canvas centre (scale-free across plan resolutions)."""
    p = np.asarray(p, np.float64)
    return (p - np.array([w / 2, w * CANVAS_HALF[1] / CANVAS_HALF[0]])) * (CANVAS_W_M / w)


def m_to_px(m, w):
    return np.asarray(m) / (CANVAS_W_M / w) + np.array([w / 2, w * CANVAS_HALF[1] / CANVAS_HALF[0]])


def stroke_features(p0_m, p1_m, width_m, tip_prev_m):
    """(N,2),(N,2),(N,),(N,2) -> (N, 11) float32 feature matrix."""
    d = p1_m - p0_m
    length = np.linalg.norm(d, axis=1, keepdims=True)
    travel = p0_m - tip_prev_m
    return np.concatenate([
        p0_m * 10, p1_m * 10, d * 100, length * 100, width_m[:, None] * 1000,
        travel * 10, np.linalg.norm(travel, axis=1, keepdims=True) * 10,
    ], axis=1).astype(np.float32)


def planned_points(p0_m, p1_m):
    t = np.linspace(0, 1, K)[None, :, None]
    return p0_m[:, None] + t * (p1_m - p0_m)[:, None]  # (N,K,2)


def resample_path(pts: np.ndarray) -> np.ndarray:
    """Arc-length resample an executed contact path to K points."""
    if len(pts) == 1:
        return np.repeat(pts, K, axis=0)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] < 1e-12:
        return np.repeat(pts[:1], K, axis=0)
    t = np.linspace(0, s[-1], K)
    return np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], axis=1)


class StrokeWorldModel(nn.Module):
    def __init__(self, n_in: int = 11, hidden: int = 512):
        super().__init__()
        self.register_buffer("mu", torch.zeros(n_in))
        self.register_buffer("sd", torch.ones(n_in))
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, K * 2 + 1),
        )

    def forward(self, x):
        out = self.net((x - self.mu) / self.sd)
        return out[:, : K * 2].view(-1, K, 2), out[:, K * 2]


class WorldModel:
    """Inference wrapper: imagine a whole stroke plan's execution."""

    def __init__(self, path: str = "out/world_model.pt", device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.net = StrokeWorldModel().to(self.device)
        self.net.load_state_dict(ckpt["state_dict"])
        self.net.eval()
        self.meta = ckpt.get("meta", {})

    @torch.no_grad()
    def imagine(self, plan: dict):
        """Returns (per-stroke predicted contact paths in plan px, predicted total seconds of
        sim time). Each stroke's start state is the previous stroke's planned end."""
        w, _ = plan["canvas_size"]
        S = plan["strokes"]
        p0 = px_to_m([s["path"][0] for s in S], w)
        p1 = px_to_m([s["path"][-1] for s in S], w)
        width = np.array([s["width"] for s in S]) * (CANVAS_W_M / w)
        tip_prev = np.vstack([np.zeros((1, 2)), p1[:-1]])
        feats = stroke_features(p0, p1, width, tip_prev)
        offs, logsteps = [], []
        for i in range(0, len(S), 65536):
            o, ls = self.net(torch.from_numpy(feats[i:i + 65536]).to(self.device))
            offs.append(o.cpu().numpy())
            logsteps.append(ls.cpu().numpy())
        off = np.concatenate(offs) * OFF_SCALE
        # Outside the training distribution (e.g. angled strokes when it only saw horizontal
        # rows) the MLP can extrapolate to centimetre offsets; executed contact deviations
        # never exceed ~0.2mm in any logged run, so cap at 0.3mm.
        mag = np.linalg.norm(off, axis=2, keepdims=True)
        off = off * np.minimum(1.0, MAX_OFF_M / np.maximum(mag, 1e-12))
        paths_m = planned_points(p0, p1) + off
        steps = np.expm1(np.concatenate(logsteps)).clip(min=1)
        paths_px = [m_to_px(p, w).astype(np.float32) for p in paths_m]
        return paths_px, float(steps.sum() * 0.002)
