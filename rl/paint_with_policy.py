"""Physically paints multiple strokes using the trained contact-control
policy (rl/env.py's action space: pressure/speed/angle) to choose each
waypoint's execution parameters, instead of sim.paint_canvas's fixed
heuristic constants (press=1mm, substeps=150, tilt=0) — the actual
payoff of Phase 4's training, applied to real multi-stroke painting
instead of just the 8-waypoint training/eval task.

Inter-stroke travel (the first waypoint of each stroke, potentially a
large jump) still uses the fixed heuristic: the policy was trained on
small within-stroke waypoint-to-waypoint moves, not large travel jumps,
so using it there would be out-of-distribution. Within a stroke, every
waypoint after the first uses the policy.

    python -m rl.paint_with_policy [n_strokes] [model_path] [plan_filename]
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import mujoco
import numpy as np
from stable_baselines3 import PPO

from rl.env import MAX_PRESS, MAX_TILT, SUBSTEP_RANGE
from sim.build_scene import BRUSH_TIP_RADIUS, CANVAS_HALF_EXTENTS, CANVAS_POS, DOWN_QUAT, build_spec
from sim.execute import world_to_canvas_px
from sim.ik import solve_ik
from sim.paint_stroke import pixel_to_world
from sim.trajectory import smooth_trajectory

TRAJ_MAX_SPEED = 0.1
TRAJ_DT = 0.05
HEURISTIC_PRESS = 0.001
HEURISTIC_SUBSTEPS = 150


def tilted_quat(hold_quat: np.ndarray, tilt: float) -> np.ndarray:
    if tilt == 0.0:
        return hold_quat
    delta = np.zeros(4)
    mujoco.mju_axisAngle2Quat(delta, np.array([0.0, 1.0, 0.0]), tilt)
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, hold_quat, delta)
    return out


def drive_to(model, data, tip_id, tip_geom_id, canvas_geom_id, q_rest, hold_quat, canvas_top_z,
             target_pos, press, substeps, tilt):
    saved_qpos = data.qpos.copy()
    saved_qvel = data.qvel.copy()

    target = target_pos.copy()
    target[2] = canvas_top_z - BRUSH_TIP_RADIUS + press
    target_quat = tilted_quat(hold_quat, tilt)
    solve_ik(model, data, tip_id, target, target_quat=target_quat, q_rest=q_rest[: model.nv])
    target_qpos = data.qpos[: model.nv].copy()

    data.qpos[:] = saved_qpos
    data.qvel[:] = saved_qvel
    mujoco.mj_forward(model, data)

    data.ctrl[: model.nv] = target_qpos
    touched = False
    for _ in range(substeps):
        data.qfrc_applied[:] = data.qfrc_bias
        mujoco.mj_step(model, data)
        for c in range(data.ncon):
            con = data.contact[c]
            if {con.geom1, con.geom2} == {tip_geom_id, canvas_geom_id}:
                touched = True

    reached = data.site_xpos[tip_id].copy()
    return float(np.linalg.norm(reached - target_pos)), touched


def main() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(repo_root, "out")
    n_strokes = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    model_path = sys.argv[2] if len(sys.argv) > 2 else "out/contact_policy_ppo.zip"
    plan_filename = sys.argv[3] if len(sys.argv) > 3 else "stroke_plan.json"

    policy = PPO.load(os.path.join(repo_root, model_path))
    plan = json.load(open(os.path.join(out_dir, plan_filename)))
    strokes = plan["strokes"][:n_strokes]
    canvas_w, canvas_h = plan["canvas_size"]

    spec = build_spec()
    model = spec.compile()
    data = mujoco.MjData(model)
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "brush_tip")
    tip_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "brush_tip_geom")
    canvas_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "canvas")
    canvas_top_z = CANVAS_POS[2] + CANVAS_HALF_EXTENTS[2]

    mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)
    q_rest = data.qpos.copy()
    hold_quat = np.array(DOWN_QUAT)

    canvas_img = np.full((canvas_h, canvas_w, 3), 255, dtype=np.float32)
    total_wp, total_touch, all_errs = 0, 0, []

    for i, stroke in enumerate(strokes):
        raw_path = [pixel_to_world(px, py, canvas_w, canvas_h) for px, py in stroke["path"]]
        world_path = smooth_trajectory(raw_path, max_speed=TRAJ_MAX_SPEED, dt=TRAJ_DT)

        jump_dist = float(np.linalg.norm(data.site_xpos[tip_id] - world_path[0])) if i > 0 else 0.12
        pre_position = int(np.clip(3000 * jump_dist / 0.12, 500, 4000)) if i > 0 else 3000

        contact_points = []
        errs = []
        last_action = np.zeros(3, dtype=np.float32)

        for wp_idx, target_pos in enumerate(world_path):
            if wp_idx == 0:
                err, touched = drive_to(model, data, tip_id, tip_geom_id, canvas_geom_id, q_rest, hold_quat,
                                         canvas_top_z, target_pos, HEURISTIC_PRESS, pre_position, 0.0)
            else:
                delta = target_pos - data.site_xpos[tip_id]
                obs = np.concatenate([delta, [wp_idx / len(world_path)], last_action]).astype(np.float32)
                action, _ = policy.predict(obs, deterministic=True)
                action = np.clip(action, -1.0, 1.0).astype(np.float32)
                press = (action[0] + 1) / 2 * MAX_PRESS
                substeps = int(SUBSTEP_RANGE[0] + (action[1] + 1) / 2 * (SUBSTEP_RANGE[1] - SUBSTEP_RANGE[0]))
                tilt = action[2] * MAX_TILT
                err, touched = drive_to(model, data, tip_id, tip_geom_id, canvas_geom_id, q_rest, hold_quat,
                                         canvas_top_z, target_pos, press, substeps, tilt)
                last_action = action

            errs.append(err)
            if touched:
                contact_points.append(world_to_canvas_px(data.site_xpos[tip_id], CANVAS_POS, CANVAS_HALF_EXTENTS, canvas_w, canvas_h))

        total_wp += len(world_path)
        total_touch += len(contact_points)
        all_errs.extend(errs)

        color = np.array(stroke["color"], dtype=np.float32)
        path_px = np.array(stroke["path"], dtype=np.float32)
        intended_length = float(np.linalg.norm(np.diff(path_px, axis=0), axis=1).sum()) if len(path_px) >= 2 else 0.0
        is_dab = intended_length < stroke["width"] * 0.5

        mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        if len(contact_points) >= 2 and not is_dab:
            # A real dragged stroke: connect actual contact points — tracking noise is
            # small relative to the intended path length, so this traces the real stroke.
            pts = np.array(contact_points, dtype=np.int32)
            cv2.polylines(mask, [pts], False, 255, thickness=max(1, int(stroke["width"])), lineType=cv2.LINE_AA)
        elif len(contact_points) >= 1:
            # A dab (intended length << width) or single touch: connecting contact points
            # with a line draws tracking noise, not the stroke — a brush dab has a footprint,
            # not a direction, so stamp a circle at each contact point instead.
            for pt in contact_points:
                cv2.circle(mask, pt, max(1, int(stroke["width"]) // 2), 255, -1, lineType=cv2.LINE_AA)
        if len(contact_points) >= 1:
            alpha = (mask.astype(np.float32) / 255.0 * stroke["opacity"])[..., None]
            canvas_img = canvas_img * (1 - alpha) + color * alpha

        print(f"stroke {i+1}/{len(strokes)} (#{stroke['id']}): {len(contact_points)}/{len(world_path)} contact, "
              f"mean err {np.mean(errs):.4f}m")

    print(f"\ntotals: {len(strokes)} strokes, {total_touch}/{total_wp} waypoints made contact "
          f"({100*total_touch/total_wp:.0f}%), overall mean tracking err {np.mean(all_errs):.4f}m")

    result_path = os.path.join(out_dir, "paint_with_policy_result.png")
    cv2.imwrite(result_path, cv2.cvtColor(canvas_img.astype(np.uint8), cv2.COLOR_RGB2BGR))
    print(f"wrote {result_path}")


if __name__ == "__main__":
    main()
