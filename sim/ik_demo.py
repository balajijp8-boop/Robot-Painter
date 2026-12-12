"""Phase 3 verification demo: solve IK for a couple of brush-tip targets on
the canvas face, starting from the home keyframe, and render before/after
screenshots. Confirms the world (sim/build_scene.py) and the IK solver
(sim/ik.py) actually work together, not just in isolation.

    python -m sim.ik_demo
"""
from __future__ import annotations

import os

import cv2
import mujoco
import numpy as np

from .build_scene import CANVAS_HALF_EXTENTS, CANVAS_POS, DOWN_QUAT, build_spec
from .ik import solve_ik


def main() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(repo_root, "out")
    os.makedirs(out_dir, exist_ok=True)

    spec = build_spec()
    model = spec.compile()
    data = mujoco.MjData(model)
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "brush_tip")

    renderer = mujoco.Renderer(model, height=480, width=640)
    cam = mujoco.MjvCamera()
    cam.lookat = [0.3, 0, 0.25]
    cam.distance = 1.0
    cam.azimuth = 130
    cam.elevation = -30

    def snapshot(name: str) -> None:
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=cam)
        img = renderer.render()
        cv2.imwrite(os.path.join(out_dir, name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        print(f"wrote {os.path.join(out_dir, name)}")

    mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)
    q_rest = data.qpos.copy()
    hold_quat = np.array(DOWN_QUAT)
    snapshot("ik_1_home.png")

    canvas_top_z = CANVAS_POS[2] + CANVAS_HALF_EXTENTS[2]
    targets = {
        "ik_2_canvas_center.png": np.array([CANVAS_POS[0], 0.0, canvas_top_z]),
        "ik_3_canvas_corner.png": np.array(
            [CANVAS_POS[0] + CANVAS_HALF_EXTENTS[0] * 0.7, CANVAS_HALF_EXTENTS[1] * 0.8, canvas_top_z]
        ),
    }
    for filename, target_pos in targets.items():
        ok, iters, err = solve_ik(model, data, tip_id, target_pos, target_quat=hold_quat, q_rest=q_rest[: model.nv])
        print(f"{filename}: converged={ok} iters={iters} pos_err={err:.6f} reached={data.site_xpos[tip_id]}")
        snapshot(filename)


if __name__ == "__main__":
    main()
