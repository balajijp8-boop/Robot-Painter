"""Spline-smoothed, velocity-limited trajectories between stroke waypoints
(architecture plan, Layer 4) — the piece sim/paint_stroke.py originally
flagged as missing (README: "No spline smoothing or velocity limiting
yet"). Fits a cubic spline through the waypoints parameterized by chord
length, then resamples evenly in true arc length so consecutive output
points are a constant Cartesian distance apart — equivalent to holding a
constant max Cartesian speed under a fixed per-step dt, instead of the
original piecewise-linear jump straight from one classical-CV path point
to the next.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline


def smooth_trajectory(waypoints: list[np.ndarray], max_speed: float = 0.15, dt: float = 0.05) -> list[np.ndarray]:
    pts = np.asarray(waypoints, dtype=np.float64)

    # CubicSpline needs a strictly increasing chord-length axis — drop
    # consecutive points closer than this, or a run of near-duplicates
    # (e.g. from a near-zero-length Bezier stroke, neural_paint's
    # length-penalized output) makes two consecutive chord values equal
    # and CubicSpline raises. Confirmed this actually happens, not just
    # theoretically possible: hit it directly running neural_paint output
    # through this function.
    if len(pts) > 1:
        keep = [0]
        for i in range(1, len(pts)):
            if np.linalg.norm(pts[i] - pts[keep[-1]]) > 1e-6:
                keep.append(i)
        pts = pts[keep]

    if len(pts) < 3:
        return [p.copy() for p in pts]

    chord = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    if chord[-1] < 1e-9:
        return [p.copy() for p in pts]
    spline = CubicSpline(chord, pts, axis=0)

    fine_s = np.linspace(0, chord[-1], max(200, len(pts) * 20))
    fine_pts = spline(fine_s)
    seg_len = np.linalg.norm(np.diff(fine_pts, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg_len)])
    total_arc = arc[-1]

    step = max_speed * dt
    n_steps = max(2, int(np.ceil(total_arc / step)) + 1)
    target_arc = np.linspace(0, total_arc, n_steps)
    target_s = np.interp(target_arc, arc, fine_s)
    return [row for row in spline(target_s)]
