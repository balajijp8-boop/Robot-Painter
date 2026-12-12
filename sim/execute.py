"""Shared core of sim/paint_stroke.py, extracted so sim/paint_canvas.py (many
strokes, one continuous session) can reuse the exact same warm-started-IK +
physics-stepped-actuator execution instead of duplicating it.
"""
from __future__ import annotations

from typing import Callable

import mujoco
import numpy as np

from .ik import solve_ik


def world_to_canvas_px(pos: np.ndarray, canvas_pos, canvas_half_extents, canvas_w: int, canvas_h: int) -> tuple[int, int]:
    """Inverse of sim.paint_stroke.pixel_to_world — table-mounted canvas,
    world (x, y) maps back to pixel (u, v)."""
    x_min, x_max = canvas_pos[0] - canvas_half_extents[0], canvas_pos[0] + canvas_half_extents[0]
    y_min, y_max = canvas_pos[1] - canvas_half_extents[1], canvas_pos[1] + canvas_half_extents[1]
    u = (x_max - pos[0]) / (x_max - x_min)
    v = (pos[1] - y_min) / (y_max - y_min)
    return int(round(u * canvas_w)), int(round(v * canvas_h))


def execute_waypoints(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    tip_id: int,
    tip_geom_id: int,
    canvas_geom_id: int,
    q_rest: np.ndarray,
    hold_quat: np.ndarray,
    world_path: list[np.ndarray],
    pre_position_steps: int,
    substeps_per_waypoint: int,
    canvas_pos,
    canvas_half_extents,
    canvas_w: int,
    canvas_h: int,
    on_waypoint: Callable[[int, int], None] | None = None,
) -> tuple[list[tuple[int, int]], list[float]]:
    """Drives the arm through world_path starting from data's *current*
    state (caller controls reset/continuity between calls, so multiple
    strokes can be executed back to back in one continuous session).
    Returns (contact_points_in_canvas_px, per_waypoint_tracking_error_m).
    """
    contact_points: list[tuple[int, int]] = []
    tracking_errors: list[float] = []

    for wp_idx, target_pos in enumerate(world_path):
        # solve_ik mutates data.qpos directly during its own iteration —
        # save/restore the real dynamic state before driving through physics.
        saved_qpos = data.qpos.copy()
        saved_qvel = data.qvel.copy()

        solve_ik(model, data, tip_id, target_pos, target_quat=hold_quat, q_rest=q_rest[: model.nv])
        target_qpos = data.qpos[: model.nv].copy()

        data.qpos[:] = saved_qpos
        data.qvel[:] = saved_qvel
        mujoco.mj_forward(model, data)

        start_qpos = data.qpos[: model.nv].copy()
        touched = False
        n_substeps = pre_position_steps if (wp_idx == 0 and pre_position_steps) else substeps_per_waypoint
        # Ramp ctrl smoothly from the current position to the target over
        # the first third of the dwell, instead of jumping ctrl to the full
        # target instantly. An instant jump demands a large one-shot PD
        # correction (proportional to the whole position error at once),
        # which was saturating actuators even on modest, well within-range
        # targets — confirmed directly (joint2/joint6 pinned at 100% of
        # their torque limit) on canvas-bottom-edge waypoints. This is the
        # same "don't move the reference in one discontinuous jump"
        # principle already applied at the waypoint level via
        # sim.trajectory's spline, just one level down.
        ramp_steps = max(1, n_substeps // 3)
        for step_i in range(n_substeps):
            alpha = min(1.0, (step_i + 1) / ramp_steps)
            data.ctrl[: model.nv] = start_qpos + alpha * (target_qpos - start_qpos)
            # Gravity/Coriolis compensation: cancel qfrc_bias (one-step
            # lagged) so the position PD controllers only have to fight
            # contact forces and reference error, not hold the arm's own
            # weight against gravity too.
            data.qfrc_applied[:] = data.qfrc_bias
            mujoco.mj_step(model, data)
            for c in range(data.ncon):
                con = data.contact[c]
                if {con.geom1, con.geom2} == {tip_geom_id, canvas_geom_id}:
                    touched = True

        reached = data.site_xpos[tip_id].copy()
        tracking_errors.append(float(np.linalg.norm(reached - target_pos)))
        if touched:
            contact_points.append(world_to_canvas_px(reached, canvas_pos, canvas_half_extents, canvas_w, canvas_h))
        if on_waypoint:
            on_waypoint(wp_idx, len(world_path))

    return contact_points, tracking_errors
