"""Phase 5 (first slice) — paint several real strokes from Phase 1's
stroke_plan.json in one continuous session: the arm is never reset between
strokes, so this is a genuine multi-stroke painting run, not N independent
single-stroke demos. Reuses sim.execute (the same physics-stepped-actuator
execution as sim.paint_stroke) and sim.trajectory (spline smoothing) for
every stroke; the canvas image accumulates stroke over stroke, composited
only from waypoints that made verified contact, exactly like the
single-stroke version.

Default N is small (15) because wall-clock time is real here: each stroke
is ~35-40 physics-stepped waypoints, so this is a few minutes, not a
demo of painting the full ~870-stroke plan (which would take hours at
this execution rate — a real constraint to flag, not hide).

    python -m sim.paint_canvas [n_strokes] [plan_filename]

plan_filename defaults to stroke_plan.json but accepts any file in out/
that conforms to the Stroke/StrokePlan schema — e.g. stencil_stroke_plan.json
(stroke_plan/stencil_strokes.py's zigzag-fill conversion of the bold
stencil-style regions) works unmodified since it's the same schema.
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import mujoco
import numpy as np

from .build_scene import CANVAS_HALF_EXTENTS, CANVAS_POS, DOWN_QUAT, build_spec
from .execute import execute_waypoints
from .paint_stroke import pixel_to_world
from .trajectory import smooth_trajectory

SUBSTEPS_PER_WAYPOINT = 60
PRE_POSITION_STEPS = 3000
TRAJ_MAX_SPEED = 0.1
TRAJ_DT = 0.05


def main() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(repo_root, "out")
    n_strokes = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    plan_filename = sys.argv[2] if len(sys.argv) > 2 else "stroke_plan.json"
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

    mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)
    q_rest = data.qpos.copy()
    hold_quat = np.array(DOWN_QUAT)

    canvas_img = np.full((canvas_h, canvas_w, 3), 255, dtype=np.float32)
    total_wp, total_touch, all_errs = 0, 0, []

    for i, stroke in enumerate(strokes):
        raw_path = [pixel_to_world(px, py, canvas_w, canvas_h) for px, py in stroke["path"]]
        world_path = smooth_trajectory(raw_path, max_speed=TRAJ_MAX_SPEED, dt=TRAJ_DT)

        # The gap between strokes can be as large as the initial home->canvas
        # jump (Phase 1's strokes aren't spatially sorted) or tiny — scale
        # settle time with actual distance instead of guessing a fixed
        # number. 3000 steps was verified enough for a ~0.12m jump earlier.
        jump_dist = float(np.linalg.norm(data.site_xpos[tip_id] - world_path[0])) if i > 0 else 0.12
        pre_position = int(np.clip(3000 * jump_dist / 0.12, 500, 4000))

        contact_points, errs = execute_waypoints(
            model, data, tip_id, tip_geom_id, canvas_geom_id, q_rest, hold_quat, world_path,
            pre_position, SUBSTEPS_PER_WAYPOINT, CANVAS_POS, CANVAS_HALF_EXTENTS, canvas_w, canvas_h,
        )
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

    result_path = os.path.join(out_dir, "paint_canvas_multi_stroke.png")
    cv2.imwrite(result_path, cv2.cvtColor(canvas_img.astype(np.uint8), cv2.COLOR_RGB2BGR))
    print(f"wrote {result_path}")

    renderer = mujoco.Renderer(model, height=480, width=640)
    cam = mujoco.MjvCamera()
    cam.lookat = [0.3, 0, 0.25]
    cam.distance = 1.0
    cam.azimuth = 130
    cam.elevation = -30
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera=cam)
    img = renderer.render()
    final_scene_path = os.path.join(out_dir, "paint_canvas_final_scene.png")
    cv2.imwrite(final_scene_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print(f"wrote {final_scene_path}")


if __name__ == "__main__":
    main()
