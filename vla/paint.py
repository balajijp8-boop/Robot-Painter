"""Closed-loop VLA painting on the simulated robot.

  image + instruction
    -> VLA policy (SmolVLM backbone + trained action head): paint maps for a blank canvas
    -> stroke compiler -> world model preview (seconds) -> robot paints it in MuJoCo
    -> VLA observes the painted canvas -> correction paint maps (only where still wrong)
    -> robot paints the corrections on top

    python -m vla.paint <image> "<instruction>" [--tag name] [--budget 200000]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np
import torch

from stroke_plan.vector_paint import MEDIAN_K, _snap, orientation_field, plan_from_labels, quantize
from stroke_plan.painterly import outline_strokes, painterly_order
from .policy import FiLMUNet, run_full

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "out")
SIDES = (3840, 2560, 1920, 1280, 960)


class VLA:
    def __init__(self, ckpt=os.path.join(OUT, "vla_policy.pt"), device="cuda"):
        from .vlm_encoder import VLMEncoder
        self.device = device
        self.enc = VLMEncoder(device)
        self.policy = FiLMUNet().to(device).eval()
        self.policy.load_state_dict(torch.load(ckpt, map_location=device)["state_dict"])

    def context(self, img, instruction):
        s = 768 / max(img.shape[:2])
        small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        return self.enc.encode([small], [instruction])[0]

    def act(self, target, canvas, ctx):
        """-> (colour map, paint mask): the policy's dense action at canvas resolution."""
        return run_full(self.policy, target, canvas, ctx, self.device)


def compile_strokes(colour, mask, source, k=192, orient_from=None):
    """Paint maps -> robot stroke plan (palette from the predicted colours, median clean-up
    so tiny prediction noise doesn't fragment flat regions into 1px strokes). With
    orient_from (the target image), regions are brushed along the image's structure."""
    n_col = len(np.unique(colour.reshape(-1, 3), axis=0))
    _, pal = quantize(colour, min(k, max(2, n_col)))  # 200k-sample, 4-attempt fit (same as the 1:1 planner)
    labels = _snap(cv2.medianBlur(pal[_snap(colour, pal)[0]], MEDIAN_K), pal)[0]
    orient = orientation_field(orient_from) if orient_from is not None else None
    return plan_from_labels(labels, pal, source, paint_mask=mask, verbose=False, orient=orient), pal[labels]


def robot_paint(plan, tag, init_canvas="", seconds=60, workers=None):
    path = os.path.join(OUT, f"{tag}_plan.json")
    json.dump(plan.to_dict(), open(path, "w"))
    cmd = [sys.executable, "-u", "-m", "sim.paint_4k", path, "--tag", tag, "--seconds", str(seconds),
           "--workers", str(workers or int(os.environ.get("PAINT_WORKERS", max(1, (os.cpu_count() or 4) - 2))))]
    if init_canvas:
        cmd += ["--init-canvas", init_canvas]
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError((r.stdout + r.stderr)[-1500:])
    stats = next((l for l in r.stdout.splitlines() if l.startswith("strokes with contact")), "")
    # canvas.png = the lit painting; albedo.png = paint colour as a cross-polarised camera
    # sees it (the VLA's observation); paint_state.npz = full paint state for the next pass
    canvas_png = os.path.join(OUT, f"{tag}_canvas.png")
    return canvas_png, os.path.join(OUT, f"{tag}_painting_h264.mp4"), stats


def imagine(plan, wm, canvas=None):
    """World-model preview of what the robot will paint (predicted contact paths through
    the same paint model and palette-dip schedule the sim uses), + predicted sim seconds."""
    from sim.paint_model import PaintCanvas, dip_schedule
    w, h = plan.canvas_size
    pc = PaintCanvas(w, h)
    d = plan.to_dict()
    paths, secs = wm.imagine(d)
    for s, p, (well, load) in zip(d["strokes"], paths, dip_schedule(d["strokes"], w)):
        if well >= 0:
            pc.dip(s["color"])
        pc.stroke(s, p, load)
    return pc.render(), secs


def choose_side(vla, img, ctx, budget):
    """Largest canvas whose first-pass plan fits the stroke budget (probe at 960, ~side^1.3)."""
    s = SIDES[-1] / max(img.shape[:2])
    probe = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    colour, mask = vla.act(probe, np.full_like(probe, 255), ctx)
    n = len(compile_strokes(colour, mask, "probe")[0].strokes)
    return next((side for side in SIDES if n * (side / SIDES[-1]) ** 1.3 <= budget), SIDES[-1])


def concat_videos(paths, out):
    import imageio_ffmpeg
    lst = out + ".txt"
    with open(lst, "w") as f:
        f.writelines(f"file '{os.path.abspath(p)}'\n" for p in paths if os.path.exists(p))
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                    "-movflags", "+faststart", out], check=True, capture_output=True)
    os.remove(lst)
    return out


def run(image_path, instruction, tag, budget=200_000, vla=None, log=print):
    from world_model.model import WorldModel
    t0 = time.time()
    vla = vla or VLA()
    wm = WorldModel(os.path.join(OUT, "world_model.pt"))
    src = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
    ctx = vla.context(src, instruction)
    side = choose_side(vla, src, ctx, budget)
    s = side / max(src.shape[:2])
    img = cv2.resize(src, None, fx=s, fy=s, interpolation=cv2.INTER_LANCZOS4 if s > 1 else cv2.INTER_AREA)
    h, w = img.shape[:2]
    log(f"VLA: instruction '{instruction}', canvas {w}x{h}")

    # pass 1: blank canvas
    blank = np.full_like(img, 255)
    colour, mask = vla.act(img, blank, ctx)
    plan1, intended = compile_strokes(colour, mask, os.path.abspath(image_path), orient_from=img)
    preview, secs = imagine(plan1, wm)
    cv2.imwrite(os.path.join(OUT, f"{tag}_vla_target.png"), cv2.cvtColor(intended, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(OUT, f"{tag}_wm_preview.png"), cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))
    log(f"pass 1: {len(plan1.strokes):,} strokes; world model predicts {secs / 3600:.1f}h sim time "
        f"(~{secs / 250 / 60:.0f} min wall)")
    c1_png, v1, st1 = robot_paint(plan1, f"{tag}_p1")
    log(f"pass 1 painted by the robot: {st1}")

    # pass 2: observe the painted canvas, paint corrections
    canvas1 = cv2.cvtColor(cv2.imread(os.path.join(OUT, f"{tag}_p1_albedo.png")), cv2.COLOR_BGR2RGB)
    colour2, mask2 = vla.act(img, canvas1, ctx)
    videos, final_png = [v1], c1_png
    if mask2.sum() > 0:
        plan2, _ = compile_strokes(colour2, mask2, os.path.abspath(image_path), orient_from=img)
        log(f"pass 2 (closed loop): VLA flags {mask2.mean() * 100:.2f}% of the canvas -> {len(plan2.strokes):,} strokes")
        if plan2.strokes:
            final_png, v2, st2 = robot_paint(plan2, f"{tag}_p2", seconds=20,
                                             init_canvas=os.path.join(OUT, f"{tag}_p1_paint_state.npz"))
            videos.append(v2)
            log(f"pass 2 painted by the robot: {st2}")
    video = concat_videos(videos, os.path.join(OUT, f"{tag}_painting.mp4"))
    final = cv2.cvtColor(cv2.imread(final_png.replace("_canvas.png", "_albedo.png")), cv2.COLOR_BGR2RGB)
    psnr_intent = cv2.PSNR(final, intended)
    psnr_src = cv2.PSNR(final, img)
    log(f"done in {(time.time() - t0) / 60:.1f} min. Final canvas vs VLA intent {psnr_intent:.2f} dB, "
        f"vs source image {psnr_src:.2f} dB")
    return {"canvas": final_png, "video": video, "preview": os.path.join(OUT, f"{tag}_wm_preview.png"),
            "intent": os.path.join(OUT, f"{tag}_vla_target.png"), "size": (w, h)}



HUMAN_INSTRUCTION = "paint it like a human painter, stage by stage"


def human_stage_params(hm, canvas_side, n_stages=3):
    """Per robot stage: palette size, smallest brush, stroke-length cap and colour order,
    derived from the human painting model fitted on real painting videos. Brush size
    follows the measured rough-to-fine curve (blur of the canvas vs the finished painting
    at that progress); per-mark stroke width is not resolvable in time-lapse video."""
    prog = [0.25, 0.55, 0.85][:n_stages]
    sig = [float(np.interp(p, hm["stage_progress"], hm["blur_curve"])) for p in prog]
    lum = np.array(hm["lum_curve"], float)
    dark_first = bool(np.nanmean(lum[:3]) < np.nanmean(lum[-3:]))
    return [{"progress": p, "k": k, "min_r": int(np.clip(round(0.35 * sg * canvas_side), 1, 20)),
             "max_aspect": float(hm["aspect_q"]["0.9"]), "dark_first": dark_first}
            for p, k, sg in zip(prog, (12, 40, 128), sig)]


def run_human(image_path, tag, budget=230_000, vla=None, log=print, ckpt=os.path.join(OUT, "vla_policy_human.pt"),
              final_instruction="paint it with sharp detail, maximum clarity"):
    """Paint like the human painters in the training videos: block-in -> build-up ->
    refine, each stage planned by the human-trained VLA from the robot's real canvas,
    then a sharp closed-loop correction pass for clarity."""
    from world_model.model import WorldModel
    t0 = time.time()
    vla = vla or VLA(ckpt)
    hm = json.load(open(os.path.join(OUT, "human_model.json")))
    src = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
    ctx_h = vla.context(src, HUMAN_INSTRUCTION)
    ctx_s = vla.context(src, final_instruction)
    side = choose_side(vla, src, ctx_s, budget)
    s = side / max(src.shape[:2])
    img = cv2.resize(src, None, fx=s, fy=s, interpolation=cv2.INTER_LANCZOS4 if s > 1 else cv2.INTER_AREA)
    h, w = img.shape[:2]
    params = human_stage_params(hm, max(h, w))
    orient = orientation_field(img)
    log(f"human-style painting, canvas {w}x{h}; stages from the human model: "
        + ", ".join(f"{p['progress']:.0%}: {p['k']} colours, brush>={2 * p['min_r'] + 1}px" for p in params)
        + f"; {'dark' if params[0]['dark_first'] else 'light'} paint first")
    obs = np.full_like(img, 255)
    state, videos, final_png = "", [], None
    steps_done = 0
    for si, (p, steps) in enumerate(zip(params, (3, 5, 7))):
        # the policy steps through the human stage sequence (7 transitions in the training
        # videos) from the robot's real canvas; each robot stage paints where it got to
        imagined = obs
        for _ in range(steps - steps_done):
            imagined, _m = vla.act(img, imagined, ctx_h)
        steps_done = steps
        r = p["min_r"]
        # smooth to this stage's brush scale so the map forms masses a painter blocks in,
        # not fragments a big brush cannot fit into
        sm = cv2.GaussianBlur(imagined, (0, 0), r) if r > 2 else imagined
        pal_labels, pal = quantize(sm, p["k"])
        labels = _snap(cv2.medianBlur(pal[pal_labels], min(2 * r + 1, 31) if r > 2 else 5), pal)[0]
        need = np.abs(obs.astype(int) - pal[labels].astype(int)).max(2) > 10
        plan = plan_from_labels(labels, pal, os.path.abspath(image_path), paint_mask=need, verbose=False,
                                orient=(orient[0], orient[1]), min_r=max(1, r // 2), max_aspect=p["max_aspect"],
                                dark_first=p["dark_first"])
        plan.strokes = painterly_order(plan.strokes, w, h, img, seed=si)
        cv2.imwrite(os.path.join(OUT, f"{tag}_stage{si + 1}_target.png"), cv2.cvtColor(pal[labels], cv2.COLOR_RGB2BGR))
        log(f"stage {si + 1} ({p['progress']:.0%}): VLA plans {len(plan.strokes):,} strokes on {need.mean():.0%} of the canvas")
        if not plan.strokes:
            continue
        final_png, v, st = robot_paint(plan, f"{tag}_s{si + 1}", init_canvas=state, seconds=20 + 5 * si)
        videos.append(v)
        state = os.path.join(OUT, f"{tag}_s{si + 1}_paint_state.npz")
        obs = cv2.cvtColor(cv2.imread(os.path.join(OUT, f"{tag}_s{si + 1}_albedo.png")), cv2.COLOR_BGR2RGB)
        log(f"stage {si + 1} painted by the robot: {st}")
    # final: sharp detail, closed loop on the real canvas
    colour, mask = vla.act(img, obs, ctx_s)
    if mask.any():
        plan, _ = compile_strokes(colour, mask, os.path.abspath(image_path), orient_from=img)
        plan.strokes = painterly_order(plan.strokes, w, h, img, seed=99)
        log(f"detail pass: VLA flags {mask.mean():.0%} of the canvas -> {len(plan.strokes):,} strokes")
        final_png, v, st = robot_paint(plan, f"{tag}_detail", init_canvas=state, seconds=40)
        videos.append(v)
        obs = cv2.cvtColor(cv2.imread(os.path.join(OUT, f"{tag}_detail_albedo.png")), cv2.COLOR_BGR2RGB)
        log(f"detail pass painted by the robot: {st}")
    video = concat_videos(videos, os.path.join(OUT, f"{tag}_painting.mp4"))
    log(f"done in {(time.time() - t0) / 60:.1f} min. Final canvas vs source {cv2.PSNR(obs, img):.2f} dB")
    return {"canvas": final_png, "video": video, "size": (w, h)}


def run_master(image_path, tag, side=960, vla=None, log=print, ckpt=os.path.join(OUT, "vla_policy_master2.pt"),
               instruction="paint it like Leonardo da Vinci, layer by layer",
               final_instruction="paint it with sharp detail, maximum clarity", resume=False):
    """Old-master layered painting (vla.master): imprimatura -> umber underpainting ->
    colour underpainting -> glaze/scumble x2 -> dark glazes, each layer predicted by the
    master-trained VLA from the robot's real canvas; glazes are laid as thin transparent
    paint, scumbles only lighten, dark glazes only deepen. Then a sharp closed-loop pass."""
    from .master import STAGES, region_mask
    t0 = time.time()
    vla = vla or VLA(ckpt)
    src = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
    s = side / max(src.shape[:2])
    img = cv2.resize(src, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    ctx_m = vla.context(src, instruction)
    ctx_s = vla.context(src, final_instruction)
    orient = orientation_field(img)
    log(f"old-master layered painting, canvas {w}x{h}: " + " -> ".join(st[0] for st in STAGES))
    obs = np.full_like(img, 255)
    state, videos, final_png, target = "", [], None, None
    for si, (name, blur, k, op, region) in enumerate(STAGES):
        done = os.path.join(OUT, f"{tag}_s{si + 1}_paint_state.npz")
        if resume and os.path.exists(done):  # layer already painted by an earlier, interrupted run
            state = done
            for t in (f"s{si + 1}",) + (("draw",) if name == "imprimatura" else ()):
                if os.path.exists(os.path.join(OUT, f"{tag}_{t}_paint_state.npz")):
                    state = os.path.join(OUT, f"{tag}_{t}_paint_state.npz")
                    videos.append(os.path.join(OUT, f"{tag}_{t}_painting_h264.mp4"))
                    final_png = os.path.join(OUT, f"{tag}_{t}_canvas.png")
                    obs = cv2.cvtColor(cv2.imread(os.path.join(OUT, f"{tag}_{t}_albedo.png")), cv2.COLOR_BGR2RGB)
            tp = os.path.join(OUT, f"{tag}_stage{si + 1}_target.png")
            target = cv2.cvtColor(cv2.imread(tp), cv2.COLOR_BGR2RGB) if os.path.exists(tp) else target
            log(f"stage {si + 1} ({name}): already painted, resuming after it")
            continue
        if region == "all" or target is None:  # a scumble / dark glaze re-uses the layer's target
            target, _m = vla.act(img, obs, ctx_m)
        r = int(np.clip(round(0.35 * blur * side), 1, 20)) if blur > 0 else 1
        if name == "imprimatura":
            r = 20
        # colour to load so a layer of opacity `op` over the current canvas lands on the target
        want = (target.astype(np.float32) - (1 - op) * obs.astype(np.float32)) / op
        want = np.clip(want, 0, 255).astype(np.uint8)
        sm = cv2.GaussianBlur(want, (0, 0), r) if r > 2 else want
        pal_labels, pal = quantize(sm, k) if k > 1 else (np.zeros(img.shape[:2], int), sm.reshape(-1, 3).mean(0, keepdims=True).astype(np.uint8))
        labels = pal_labels if k == 1 else _snap(cv2.medianBlur(pal[pal_labels], min(2 * r + 1, 31) if r > 2 else 3), pal)[0]
        need = np.ones(img.shape[:2], bool) if name == "imprimatura" else region_mask(obs, target, region)
        plan = plan_from_labels(labels, pal, os.path.abspath(image_path), paint_mask=need, verbose=False,
                                orient=(orient[0], orient[1]), min_r=max(1, r // 2), max_aspect=7.0)
        for st in plan.strokes:
            st.opacity = op
        plan.strokes = painterly_order(plan.strokes, w, h, img, seed=si)
        cv2.imwrite(os.path.join(OUT, f"{tag}_stage{si + 1}_target.png"), cv2.cvtColor(target, cv2.COLOR_RGB2BGR))
        log(f"stage {si + 1} ({name}): VLA plans {len(plan.strokes):,} strokes on {need.mean():.0%} of the canvas, "
            f"opacity {op}")
        if not plan.strokes:
            continue
        final_png, v, st = robot_paint(plan, f"{tag}_s{si + 1}", init_canvas=state, seconds=12 + 3 * si)
        videos.append(v)
        state = os.path.join(OUT, f"{tag}_s{si + 1}_paint_state.npz")
        obs = cv2.cvtColor(cv2.imread(os.path.join(OUT, f"{tag}_s{si + 1}_albedo.png")), cv2.COLOR_BGR2RGB)
        log(f"stage {si + 1} painted by the robot: {st}")
        if name == "imprimatura":
            # the drawing: contours in thin umber on the ground, before any underpainting
            from stroke_plan.schema import StrokePlan
            dp = StrokePlan(os.path.abspath(image_path), (w, h), outline_strokes(img, width=max(2.0, side / 400)))
            log(f"drawing: {len(dp.strokes):,} outline strokes")
            final_png, v, st = robot_paint(dp, f"{tag}_draw", init_canvas=state, seconds=12)
            videos.append(v)
            state = os.path.join(OUT, f"{tag}_draw_paint_state.npz")
            obs = cv2.cvtColor(cv2.imread(os.path.join(OUT, f"{tag}_draw_albedo.png")), cv2.COLOR_BGR2RGB)
            log(f"drawing painted by the robot: {st}")
    colour, mask = vla.act(img, obs, ctx_s)
    if mask.any():
        plan, _ = compile_strokes(colour, mask, os.path.abspath(image_path), orient_from=img)
        plan.strokes = painterly_order(plan.strokes, w, h, img, seed=99)
        log(f"detail pass: VLA flags {mask.mean():.0%} of the canvas -> {len(plan.strokes):,} strokes")
        final_png, v, st = robot_paint(plan, f"{tag}_detail", init_canvas=state, seconds=30)
        videos.append(v)
        obs = cv2.cvtColor(cv2.imread(os.path.join(OUT, f"{tag}_detail_albedo.png")), cv2.COLOR_BGR2RGB)
        log(f"detail pass painted by the robot: {st}")
    video = concat_videos(videos, os.path.join(OUT, f"{tag}_painting.mp4"))
    log(f"done in {(time.time() - t0) / 60:.1f} min. Final canvas vs source {cv2.PSNR(obs, img):.2f} dB")
    return {"canvas": final_png, "video": video, "size": (w, h)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("instruction")
    ap.add_argument("--tag", default="vla_run")
    ap.add_argument("--budget", type=int, default=200_000)
    ap.add_argument("--human", action="store_true", help="paint in human stages (human-trained policy)")
    ap.add_argument("--master", action="store_true", help="old-master layers: underpainting, glazes, sfumato")
    ap.add_argument("--side", type=int, default=960)
    ap.add_argument("--resume", action="store_true", help="master: skip layers an interrupted run already painted")
    a = ap.parse_args()
    if a.master:
        print(json.dumps(run_master(a.image, a.tag, side=a.side, final_instruction=a.instruction, resume=a.resume), indent=1))
    elif a.human:
        print(json.dumps(run_human(a.image, a.tag, a.budget, final_instruction=a.instruction), indent=1))
    else:
        print(json.dumps(run(a.image, a.instruction, a.tag, a.budget), indent=1))


if __name__ == "__main__":
    main()
