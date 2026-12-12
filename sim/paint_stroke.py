"""First real end-to-end slice: take one actual stroke from Phase 1's
stroke_plan.json, map its pixel path onto the physical canvas face (a
placeholder for Phase 0 calibration — simple linear scaling, not a real
camera/robot calibration), and drive the arm through it via warm-started
IK + physics-stepped position actuators (not a qpos teleport). Contact
with the canvas is checked at every physics step, so the "painted" output
image is built from what the sim actually touched, not from the intended
path.

    python -m sim.paint_stroke [stroke_index]
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import mujoco
import numpy as np

from .build_scene import BRUSH_TIP_RADIUS, CANVAS_HALF_EXTENTS, CANVAS_POS, DOWN_QUAT, build_spec
from .execute import execute_waypoints
from .trajectory import smooth_trajectory

SUBSTEPS_PER_WAYPOINT = 60
PRE_POSITION_STEPS = 3000  # settle time for the first (large travel) move only
PRESS_DEPTH = 0.001  # how far past "just touching" to press the tip, in meters
TRAJ_MAX_SPEED = 0.1  # m/s, spline velocity limit along the stroke
TRAJ_DT = 0.05  # s, nominal time per smoothed sub-waypoint


def pixel_to_world(px: float, py: float, canvas_w: int, canvas_h: int) -> np.ndarray:
    """Placeholder Phase-0 calibration: linear map from stroke_plan pixel
    space onto the (now horizontal, table-mounted) canvas top face. Image
    v grows downward; world y grows the same direction here (arbitrary but
    consistent choice — there's no real camera calibration to match yet).
    Targets the brush-tip *sphere surface* at the canvas top plus a small
    press depth — targeting the sphere's center at the surface (the naive
    choice) commands a full-radius penetration, which generates enough
    contact force to overpower joint torque limits and drags the arm off
    the intended path (this was diagnosed on the original wall-mounted
    version; the geometry changed since but the sphere-surface-vs-center
    reasoning still applies).
    """
    u = px / canvas_w
    v = py / canvas_h
    x_min, x_max = CANVAS_POS[0] - CANVAS_HALF_EXTENTS[0], CANVAS_POS[0] + CANVAS_HALF_EXTENTS[0]
    y_min, y_max = CANVAS_POS[1] - CANVAS_HALF_EXTENTS[1], CANVAS_POS[1] + CANVAS_HALF_EXTENTS[1]
    x = x_max - u * (x_max - x_min)
    y = y_min + v * (y_max - y_min)
    canvas_top_z = CANVAS_POS[2] + CANVAS_HALF_EXTENTS[2]
    z = canvas_top_z - BRUSH_TIP_RADIUS + PRESS_DEPTH
    return np.array([x, y, z])


def main() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(repo_root, "out")
    plan = json.load(open(os.path.join(out_dir, "stroke_plan.json")))
    stroke_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    stroke = plan["strokes"][stroke_idx]
    canvas_w, canvas_h = plan["canvas_size"]
    color = np.array(stroke["color"], dtype=np.float32)
    print(f"stroke {stroke_idx}: {len(stroke['path'])} points, color={stroke['color']}, width={stroke['width']}")

    spec = build_spec()
    model = spec.compile()
    data = mujoco.MjData(model)
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "brush_tip")
    tip_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "brush_tip_geom")
    canvas_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "canvas")

    mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)
    q_rest = data.qpos.copy()
    hold_quat = np.array(DOWN_QUAT)

    renderer = mujoco.Renderer(model, height=480, width=640)
    cam = mujoco.MjvCamera()
    cam.lookat = [0.3, 0, 0.25]
    cam.distance = 1.0
    cam.azimuth = 130
    cam.elevation = -30

    raw_path = [pixel_to_world(px, py, canvas_w, canvas_h) for px, py in stroke["path"]]
    world_path = smooth_trajectory(raw_path, max_speed=TRAJ_MAX_SPEED, dt=TRAJ_DT)
    print(f"trajectory: {len(raw_path)} classical-CV points -> {len(world_path)} spline-smoothed, "
          f"velocity-limited sub-waypoints ({TRAJ_MAX_SPEED} m/s)")

    frames_dir_written = []

    mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)

    def on_waypoint(wp_idx: int, n_total: int) -> None:
        if wp_idx in (0, n_total // 2, n_total - 1):
            fname = f"paint_frame_{wp_idx:02d}.png"
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=cam)
            img = renderer.render()
            cv2.imwrite(os.path.join(out_dir, fname), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            frames_dir_written.append(fname)

    contact_points, tracking_errors = execute_waypoints(
        model, data, tip_id, tip_geom_id, canvas_geom_id, q_rest, hold_quat, world_path,
        PRE_POSITION_STEPS, SUBSTEPS_PER_WAYPOINT, CANVAS_POS, CANVAS_HALF_EXTENTS, canvas_w, canvas_h,
        on_waypoint=on_waypoint,
    )

    n_touch = len(contact_points)
    print(f"waypoints: {len(world_path)}  contact made at: {n_touch}  "
          f"mean tracking err: {np.mean(tracking_errors):.5f} m  max: {np.max(tracking_errors):.5f} m")
    for f in frames_dir_written:
        print(f"wrote {os.path.join(out_dir, f)}")

    # Derived "what actually got painted" image, from real contact points only.
    canvas_img = np.full((canvas_h, canvas_w, 3), 255, dtype=np.float32)
    if n_touch >= 2:
        pts = np.array(contact_points, dtype=np.int32)
        mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        cv2.polylines(mask, [pts], False, 255, thickness=max(1, int(stroke["width"])), lineType=cv2.LINE_AA)
        alpha = (mask.astype(np.float32) / 255.0 * stroke["opacity"])[..., None]
        canvas_img = canvas_img * (1 - alpha) + color * alpha
    elif n_touch == 1:
        cv2.circle(canvas_img, contact_points[0], int(stroke["width"]) // 2, tuple(int(c) for c in color), -1)

    result_path = os.path.join(out_dir, "paint_result_actual_contact.png")
    cv2.imwrite(result_path, cv2.cvtColor(canvas_img.astype(np.uint8), cv2.COLOR_RGB2BGR))
    print(f"wrote {result_path}  ({n_touch}/{len(world_path)} waypoints made verified physical contact)")


if __name__ == "__main__":
    main()
