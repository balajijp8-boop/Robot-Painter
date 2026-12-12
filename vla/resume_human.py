"""Resume an interrupted human-style run (vla.paint.run_human) from its last finished stage.

    python -m vla.resume_human <tag> [--workers 6]

Repaints the first stage whose canvas is missing (its plan is already saved), any later
human stages, then the sharp detail pass, and concatenates all stage videos.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import cv2

from .paint import OUT, REPO, VLA, compile_strokes, concat_videos, robot_paint


def paint_saved_plan(tag, init_canvas, seconds, workers):
    cmd = [sys.executable, "-u", "-m", "sim.paint_4k", os.path.join(OUT, f"{tag}_plan.json"), "--tag", tag,
           "--seconds", str(seconds), "--workers", str(workers)]
    if init_canvas:
        cmd += ["--init-canvas", init_canvas]
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError((r.stdout + r.stderr)[-1500:])
    return next((l for l in r.stdout.splitlines() if l.startswith("strokes with contact")), "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--instruction", default="paint it with sharp detail, maximum clarity")
    a = ap.parse_args()
    t0 = time.time()
    stages = [k for k in (1, 2, 3) if os.path.exists(os.path.join(OUT, f"{a.tag}_s{k}_plan.json"))]
    state, videos = "", []
    for k in stages:
        st = f"{a.tag}_s{k}"
        if not os.path.exists(os.path.join(OUT, f"{st}_canvas.png")):
            print(f"stage {k}: repainting the saved plan from the stage {k - 1} canvas", flush=True)
            print(f"stage {k} painted by the robot: {paint_saved_plan(st, state, 20 + 5 * (k - 1), a.workers)}",
                  flush=True)
        state = os.path.join(OUT, f"{st}_paint_state.npz")
        videos.append(os.path.join(OUT, f"{st}_painting_h264.mp4"))
    plan_meta = json.load(open(os.path.join(OUT, f"{a.tag}_s{stages[-1]}_plan.json")))
    src_path, (w, h) = plan_meta["source_image"], plan_meta["canvas_size"]
    img = cv2.resize(cv2.cvtColor(cv2.imread(src_path), cv2.COLOR_BGR2RGB), (w, h), interpolation=cv2.INTER_AREA)
    obs = cv2.cvtColor(cv2.imread(os.path.join(OUT, f"{a.tag}_s{stages[-1]}_albedo.png")), cv2.COLOR_BGR2RGB)

    vla = VLA(os.path.join(OUT, "vla_policy_human.pt"))
    colour, mask = vla.act(img, obs, vla.context(img, a.instruction))
    del vla
    plan, _ = compile_strokes(colour, mask, src_path, orient_from=img)
    print(f"detail pass: VLA flags {mask.mean():.0%} of the canvas -> {len(plan.strokes):,} strokes", flush=True)
    canvas, v, st = robot_paint(plan, f"{a.tag}_detail", init_canvas=state, seconds=40, workers=a.workers)
    videos.append(v)
    obs = cv2.cvtColor(cv2.imread(os.path.join(OUT, f"{a.tag}_detail_albedo.png")), cv2.COLOR_BGR2RGB)
    print(f"detail pass painted by the robot: {st}", flush=True)
    video = concat_videos(videos, os.path.join(OUT, f"{a.tag}_painting.mp4"))
    print(f"done in {(time.time() - t0) / 60:.1f} min. Final canvas vs source {cv2.PSNR(obs, img):.2f} dB", flush=True)
    print(json.dumps({"canvas": canvas, "video": video}), flush=True)


if __name__ == "__main__":
    main()
