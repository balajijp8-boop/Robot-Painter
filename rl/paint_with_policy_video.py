"""Same physical-execution loop as rl.paint_with_policy (trained
contact-control policy driving every within-stroke waypoint), but
captures a video frame after every stroke instead of just the final
image - the 3D MuJoCo scene (the arm actually moving) side by side with
the 2D "what's been painted so far" canvas composite, so the video shows
both that a real robot is doing this and the picture forming stroke by
stroke. Reuses drive_to/tilted_quat from rl.paint_with_policy rather than
reimplementing the physics; the per-stroke rendering (dab-vs-drag circle
stamping) is duplicated from there since it's tightly coupled to the loop,
matching how sim/paint_canvas.py and rl/paint_with_policy.py already
duplicate similar structure rather than force a shared abstraction.

    python -m rl.paint_with_policy_video [n_strokes] [model_path] [plan_filename] [out_video] [fps]
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import cv2
import mujoco
import numpy as np
from stable_baselines3 import PPO

from rl.env import MAX_PRESS, MAX_TILT, SUBSTEP_RANGE
from rl.paint_with_policy import HEURISTIC_PRESS, TRAJ_DT, TRAJ_MAX_SPEED, drive_to
from sim.build_scene import CANVAS_HALF_EXTENTS, CANVAS_POS, DOWN_QUAT, build_spec, push_canvas_texture
from sim.execute import world_to_canvas_px
from sim.paint_stroke import pixel_to_world
from sim.trajectory import smooth_trajectory

SCENE_H = 480
SCENE_W = 640


def main() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(repo_root, "out")
    n_strokes = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    model_path = sys.argv[2] if len(sys.argv) > 2 else "out/contact_policy_ppo.zip"
    plan_filename = sys.argv[3] if len(sys.argv) > 3 else "stroke_plan.json"
    out_video_arg = sys.argv[4] if len(sys.argv) > 4 else "out/painting_video.mp4"
    fps = int(sys.argv[5]) if len(sys.argv) > 5 else 24
    out_video = out_video_arg if os.path.isabs(out_video_arg) else os.path.join(repo_root, out_video_arg)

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

    renderer = mujoco.Renderer(model, height=SCENE_H, width=SCENE_W)
    cam = mujoco.MjvCamera()
    cam.lookat = [0.3, 0, 0.25]
    cam.distance = 1.0
    cam.azimuth = 130
    cam.elevation = -30

    panel_w = max(1, round(SCENE_H * canvas_w / canvas_h))
    os.makedirs(os.path.dirname(out_video), exist_ok=True)
    writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (SCENE_W + panel_w, SCENE_H))
    if not writer.isOpened():
        raise RuntimeError(f"cv2.VideoWriter failed to open {out_video}")

    def capture_frame():
        mujoco.mj_forward(model, data)
        push_canvas_texture(model, renderer, canvas_img)
        renderer.update_scene(data, camera=cam)
        scene = renderer.render()
        panel = cv2.resize(canvas_img.astype(np.uint8), (panel_w, SCENE_H), interpolation=cv2.INTER_NEAREST)
        frame = np.concatenate([scene, panel], axis=1)
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    capture_frame()  # blank canvas, starting pose - a clean "before" frame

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
                contact_points.append(
                    world_to_canvas_px(data.site_xpos[tip_id], CANVAS_POS, CANVAS_HALF_EXTENTS, canvas_w, canvas_h))

        total_wp += len(world_path)
        total_touch += len(contact_points)
        all_errs.extend(errs)

        color = np.array(stroke["color"], dtype=np.float32)
        path_px = np.array(stroke["path"], dtype=np.float32)
        intended_length = float(np.linalg.norm(np.diff(path_px, axis=0), axis=1).sum()) if len(path_px) >= 2 else 0.0
        is_dab = intended_length < stroke["width"] * 0.5

        mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        if len(contact_points) >= 2 and not is_dab:
            pts = np.array(contact_points, dtype=np.int32)
            cv2.polylines(mask, [pts], False, 255, thickness=max(1, int(stroke["width"])), lineType=cv2.LINE_AA)
        elif len(contact_points) >= 1:
            for pt in contact_points:
                cv2.circle(mask, pt, max(1, int(stroke["width"]) // 2), 255, -1, lineType=cv2.LINE_AA)
        if len(contact_points) >= 1:
            alpha = (mask.astype(np.float32) / 255.0 * stroke["opacity"])[..., None]
            canvas_img = canvas_img * (1 - alpha) + color * alpha

        capture_frame()

        if (i + 1) % 50 == 0 or i == len(strokes) - 1:
            print(f"stroke {i+1}/{len(strokes)}: {len(contact_points)}/{len(world_path)} contact, "
                  f"mean err {np.mean(errs):.4f}m", flush=True)

    for _ in range(fps):  # hold the final frame ~1s so the video doesn't cut off mid-motion
        capture_frame()
    writer.release()

    print(f"\ntotals: {len(strokes)} strokes, {total_touch}/{total_wp} waypoints made contact "
          f"({100*total_touch/total_wp:.0f}%), overall mean tracking err {np.mean(all_errs):.4f}m")
    n_frames = len(strokes) + 1 + fps
    print(f"wrote {out_video} ({n_frames} frames @ {fps}fps = {n_frames/fps:.1f}s)")

    # cv2's mp4v codec is the only one this OpenCV build can actually write (its H.264
    # backend needs an openh264 DLL that isn't present, confirmed directly - avc1/H264
    # fourccs "open" but silently fail to encode) but mp4v is ~5x larger than H.264 for the
    # same content (33.7MB vs 7.0MB on the first full run) - re-encode with the ffmpeg
    # imageio-ffmpeg bundles rather than ship the oversized original.
    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        h264_path = out_video[:-4] + "_h264.mp4"
        # -movflags +faststart moves the moov atom (the index ffmpeg writes after
        # encoding everything else) to the front of the file - without it, confirmed
        # directly by reading the file's raw bytes, moov landed at the very end (byte
        # 133395 of 134694, 99% through) while mdat (the actual video data) starts at
        # byte 44. cv2.VideoCapture doesn't care since it reads the whole local file
        # regardless, but this is the textbook reason a browser's <video> element can
        # fail to play a file that's otherwise completely valid - it wants to read the
        # index before the data, and moov-last forces reading the whole file first.
        subprocess.run(
            [ffmpeg_exe, "-y", "-i", out_video, "-c:v", "libx264", "-crf", "23",
             "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", h264_path],
            check=True, capture_output=True,
        )
        print(f"re-encoded to {h264_path} ({os.path.getsize(h264_path) / 1e6:.1f}MB, "
              f"was {os.path.getsize(out_video) / 1e6:.1f}MB)")
    except Exception as exc:
        print(f"H.264 re-encode skipped ({exc}) - {out_video} is still valid, just larger")


if __name__ == "__main__":
    main()
