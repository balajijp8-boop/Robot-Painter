"""Paint a full-resolution StrokePlan (e.g. stroke_plan/vector_paint.py output,
3840x2160) with the simulated Panda onto a 16:9 canvas whose 3D texture is the
plan's native resolution.

Every stroke is physically executed: hover-travel to the stroke start, press the
brush down, drag through 1mm waypoints, lift. The arm also travels to a palette of
paint wells beside the canvas and dips the brush on every colour change and whenever
the brush runs low (sim.paint_model.dip_schedule). Paint is laid ONLY along the
brush-tip positions measured at physics steps where the tip is in contact with the
canvas, never at the intended path, and is deposited by the physical-paint model
(sim.paint_model: bristle streaks, paint load / dry-brush, wet pick-up, impasto). The plan is split into consecutive chunks run by
parallel worker processes (identical sims, each starting from the home pose);
results are composited in plan order.

    python -m sim.paint_4k [plan.json] [--workers 12] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import time
from multiprocessing import Pool

import cv2
import mujoco
import numpy as np

from .build_scene import BRUSH_TIP_RADIUS, CANVAS_POS, DOWN_QUAT, TABLE_TOP_Z, build_spec, push_canvas_texture
from .ik import solve_ik
from .paint_model import PaintCanvas, dip_schedule

CANVAS_HALF = (0.09, 0.050625, 0.005)  # 18 x 10.125 cm, 16:9
CANVAS_TOP_Z = CANVAS_POS[2] + CANVAS_HALF[2]
HOVER = 0.006
STEP_MM = 0.001  # drag waypoint spacing
TOL = 1e-5  # settle tolerance (xy), 0.01mm ~ 0.2px at 4K on 18cm
# palette board with paint wells, on the table in front of the canvas
N_WELLS = 8
PALETTE_Y = -0.098
PALETTE_TOP_Z = TABLE_TOP_Z + 0.004
WELL_X = [CANVAS_POS[0] + (i - (N_WELLS - 1) / 2) * 0.027 for i in range(N_WELLS)]
BRUSH_PAINT_GEOMS = ("brush_bristle_2", "brush_bristle_3", "brush_tip_geom")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "out")


def px_to_world(px, py, w, h, z):
    x = CANVAS_POS[0] + CANVAS_HALF[0] - px / w * 2 * CANVAS_HALF[0]
    y = CANVAS_POS[1] - CANVAS_HALF[1] + py / h * 2 * CANVAS_HALF[1]
    return np.array([x, y, z])


def world_to_px(p, w, h):
    return ((CANVAS_POS[0] + CANVAS_HALF[0] - p[0]) / (2 * CANVAS_HALF[0]) * w,
            (p[1] - CANVAS_POS[1] + CANVAS_HALF[1]) / (2 * CANVAS_HALF[1]) * h)


class Arm:
    def __init__(self, tex_size=(16, 9)):
        spec = build_spec(CANVAS_HALF, tex_size)
        spec.geom("canvas").friction = [0.05, 0.005, 0.0001]  # wet paint: brush glides
        # matte canvas + lighting grid-searched so the rendered canvas matches the
        # texture's true colours (mean abs diff 6.9/255 top-down) instead of washing out
        mat = spec.material("canvas_mat")
        mat.specular, mat.shininess, mat.reflectance = 0, 0, 0
        # overhead fill (no shadow, so the arm never darkens the canvas) + a low, shadow-
        # casting key light from the front-right that grounds the arm and table on the floor
        top = spec.light("painter_light")
        top.diffuse, top.castshadow = [0.2] * 3, False
        sun_pos = np.array([1.2, -0.8, 0.8])
        sun_dir = np.array([CANVAS_POS[0], 0.0, 0.0]) - sun_pos
        spec.worldbody.add_light(name="sun", pos=list(sun_pos), dir=list(sun_dir / np.linalg.norm(sun_dir)),
                                 diffuse=[0.25] * 3, castshadow=True)
        # palette: white ceramic board, wells holding the paint the robot dips into (visual only)
        board = spec.worldbody.add_body(name="palette", pos=[CANVAS_POS[0], PALETTE_Y, PALETTE_TOP_Z - 0.002])
        board.add_geom(name="palette_board", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.115, 0.022, 0.002],
                       rgba=[0.93, 0.93, 0.9, 1], contype=0, conaffinity=0)
        for i, x in enumerate(WELL_X):
            board.add_geom(name=f"well_{i}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[x - CANVAS_POS[0], 0, 0.003],
                           size=[0.0105, 0.0015, 0], rgba=[0.82, 0.82, 0.8, 1], contype=0, conaffinity=0)
            board.add_geom(name=f"paint_{i}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[x - CANVAS_POS[0], 0, 0.0045],
                           size=[0.0085, 0.0006, 0], rgba=[0.82, 0.82, 0.8, 1], contype=0, conaffinity=0)
        self.model = spec.compile()
        self.model.vis.headlight.diffuse = [0.0] * 3
        self.model.vis.headlight.ambient = [0.2] * 3
        self.model.vis.headlight.specular = [0.0] * 3
        self.data = mujoco.MjData(self.model)
        m = self.model
        mujoco.mj_resetDataKeyframe(m, self.data, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "home"))
        mujoco.mj_forward(m, self.data)
        self.q_rest = self.data.qpos.copy()
        self.tip = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "brush_tip")
        self.tip_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "brush_tip_geom")
        self.canvas_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "canvas")
        self.quat = np.array(DOWN_QUAT)
        self.steps = 0
        self.ik_data = mujoco.MjData(m)

    def touching(self):
        d = self.data
        for c in range(d.ncon):
            g = {d.contact[c].geom1, d.contact[c].geom2}
            if self.tip_geom in g and self.canvas_geom in g:
                return True
        return False

    def ik(self, target):
        m, ik = self.model, self.ik_data
        ik.qpos[:] = self.data.qpos
        solve_ik(m, ik, self.tip, target, target_quat=self.quat, q_rest=self.q_rest[: m.nv], tol=1e-7, max_iters=50)
        # the null-space pull toward q_rest biases the damped solution ~0.1mm; finish without it
        solve_ik(m, ik, self.tip, target, target_quat=self.quat, q_rest=None, tol=1e-8, max_iters=50)
        return ik.qpos[: m.nv].copy()

    def move_to(self, target, tol, max_steps=1500, record=None, w=0, h=0):
        """Drive the tip to target. Contact friction / press deflect the arm, so the
        xy error actually measured after settling is fed back into the IK target
        (up to 4 corrections) until the real tip is within tol."""
        m, d = self.model, self.data
        aim = np.array(target, float)
        for _ in range(5):
            q_goal = self.ik(aim)
            q0 = d.qpos[: m.nv].copy()
            dist = float(np.linalg.norm(d.site_xpos[self.tip] - aim))
            ramp = max(1, int(dist / 0.0002))  # <=0.1 m/s reference speed
            for i in range(max_steps):
                a = min(1.0, (i + 1) / ramp)
                d.ctrl[: m.nv] = q0 + a * (q_goal - q0)
                d.qfrc_applied[:] = d.qfrc_bias
                mujoco.mj_step(m, d)
                self.steps += 1
                if record is not None and self.touching():
                    record.append(world_to_px(d.site_xpos[self.tip], w, h))
                if a >= 1.0 and i > ramp + 10 and np.abs(d.qvel[: m.nv]).max() < 1e-3:
                    break
            err = (d.site_xpos[self.tip] - target)[:2]
            if np.linalg.norm(err) < tol:
                return
            aim[:2] -= err


def paint_chunk(args):
    strokes, w, h, press, out_path = args
    arm = Arm()
    z_paint = CANVAS_TOP_Z - press
    z_hover = CANVAS_TOP_Z + HOVER
    results = []
    for s in strokes:
        dip = None
        if s.get("_dip", -1) >= 0:  # go to the palette and load the brush
            t0 = arm.steps
            cur = arm.data.site_xpos[arm.tip].copy()
            if cur[2] < z_hover - 0.001:
                arm.move_to(np.array([cur[0], cur[1], z_hover]), 2e-4)
                cur = arm.data.site_xpos[arm.tip].copy()
            above = np.array([WELL_X[s["_dip"]], PALETTE_Y, z_hover + 0.004])
            n_hop = max(1, int(np.linalg.norm(above - cur) / 0.02))
            for k in range(1, n_hop + 1):
                arm.move_to(cur + (above - cur) * k / n_hop, 5e-4)
            q_hover = arm.data.qpos.copy()
            arm.move_to(np.array([above[0], above[1], PALETTE_TOP_Z + 0.003]), 5e-4)
            q_dip = arm.data.qpos.copy()
            arm.move_to(above, 5e-4)
            dip = (q_hover, q_dip, arm.steps - t0)
        t0 = arm.steps
        p0 = np.array(s["path"][0], float)
        p1 = np.array(s["path"][-1], float)
        start_air = px_to_world(*p0, w, h, z_hover)
        cur = arm.data.site_xpos[arm.tip].copy()
        if cur[2] < z_hover - 0.001:  # lift straight up first
            arm.move_to(np.array([cur[0], cur[1], z_hover]), 2e-4)
            cur = arm.data.site_xpos[arm.tip].copy()
        n_hop = max(1, int(np.linalg.norm(start_air - cur) / 0.02))
        for k in range(1, n_hop + 1):
            arm.move_to(cur + (start_air - cur) * k / n_hop, 2e-4 if k == n_hop else 2e-3)
        contact = []
        arm.move_to(px_to_world(*p0, w, h, z_paint), TOL, record=contact, w=w, h=h)
        length_m = np.linalg.norm(p1 - p0) / w * 2 * CANVAS_HALF[0]
        n = max(1, int(np.ceil(length_m / STEP_MM)))
        for k in range(1, n + 1) if length_m > 0 else []:
            arm.move_to(px_to_world(*(p0 + (p1 - p0) * k / n), w, h, z_paint), TOL, record=contact, w=w, h=h)
        q_mid = arm.data.qpos.copy()
        results.append((s["id"], np.array(contact, np.float32), q_mid, arm.steps - t0, dip))
    with open(out_path, "wb") as f:
        pickle.dump(results, f)
    return out_path


def stamp(canvas, stroke, pts):
    if len(pts) == 0:
        return
    col = tuple(int(c) for c in stroke["color"])
    wpx = int(stroke["width"])
    # keep points that moved >= 0.25px, as a sub-pixel-precise polyline (shift=4)
    keep = [0]
    for i in range(1, len(pts)):
        if np.abs(pts[i] - pts[keep[-1]]).max() >= 0.25:
            keep.append(i)
    p = np.round(pts[keep] * 16).astype(np.int32)
    if len(p) == 1:
        cv2.circle(canvas, tuple(p[0]), wpx * 8, col, -1, cv2.LINE_8, 4) if wpx > 1 else \
            cv2.line(canvas, tuple(p[0]), tuple(p[0]), col, 1, cv2.LINE_8, 4)
    else:
        cv2.polylines(canvas, [p], False, col, wpx, cv2.LINE_8, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", nargs="?", default="out/vector_plan.json")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--press", type=float, default=0.0003)
    ap.add_argument("--tag", default="sim4k")
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--render-only", action="store_true", help="reuse saved sim chunks, only re-render")
    ap.add_argument("--init-canvas", default="", help="paint state (.npz) or PNG the canvas already shows "
                                                      "(closed-loop correction pass)")
    args = ap.parse_args()
    plan = json.load(open(args.plan))
    w, h = plan["canvas_size"]
    strokes = plan["strokes"][: args.limit or None]
    work = os.path.join(OUT, f"_{args.tag}_chunks")
    os.makedirs(work, exist_ok=True)

    for s, (well, load) in zip(strokes, dip_schedule(strokes, w, N_WELLS)):
        s["_dip"], s["_load"] = well, load
    t = time.time()
    chunks = np.array_split(np.arange(len(strokes)), args.workers * 4)
    jobs = [([strokes[i] for i in c], w, h, args.press, os.path.join(work, f"{j:03d}.pkl")) for j, c in enumerate(chunks)]
    if not args.render_only:
        with Pool(args.workers) as pool:
            for k, _ in enumerate(pool.imap(paint_chunk, jobs)):
                print(f"chunk {k + 1}/{len(jobs)} done  {time.time() - t:.0f}s", flush=True)
    results = []
    for j in jobs:
        results += pickle.load(open(j[4], "rb"))

    # accuracy: distance of each contact point from the intended stroke segment (px)
    errs, touched = [], 0
    for s, r in zip(strokes, results):
        pts = r[1]
        if len(pts):
            touched += 1
            a, b = np.array(s["path"][0]), np.array(s["path"][-1])
            ab = b - a
            tt = np.clip(((pts - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
            errs.append(np.linalg.norm(pts - (a + tt[:, None] * ab), axis=1))
    errs = np.concatenate(errs)
    print(f"strokes with contact {touched}/{len(strokes)}; contact-point error px: mean {errs.mean():.3f} "
          f"p99 {np.percentile(errs, 99):.3f} max {errs.max():.3f}; sim time {sum(r[3] + (r[4][2] if len(r) > 4 and r[4] else 0) for r in results) * 0.002 / 3600:.2f} h; "
          f"palette dips {sum(1 for r in results if len(r) > 4 and r[4])}")

    render_video(strokes, results, w, h, args)
    print(f"total {time.time() - t:.0f}s")


def render_video(strokes, results, w, h, args):
    arm = Arm(tex_size=(w, h))
    m, d = arm.model, arm.data
    m.vis.global_.offwidth, m.vis.global_.offheight = max(w, 1920), max(h, 1080)
    r_main = mujoco.Renderer(m, 1080, 1920)
    cam = mujoco.MjvCamera()
    cam.lookat = [CANVAS_POS[0], -0.02, CANVAS_TOP_Z]
    cam.distance, cam.azimuth, cam.elevation = 0.27, 90, -55
    wide = mujoco.MjvCamera()
    wide.lookat, wide.distance, wide.azimuth, wide.elevation = [0.3, 0, 0.25], 1.0, 130, -30
    gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
    brush_geoms = [gid(n) for n in BRUSH_PAINT_GEOMS]
    bristle_rgba = m.geom_rgba[brush_geoms[0]].copy()
    paint_geoms = [gid(f"paint_{i}") for i in range(N_WELLS)]

    if args.init_canvas.endswith(".npz"):
        pc = PaintCanvas.load_state(args.init_canvas)
    else:
        pc = PaintCanvas(w, h)
        if args.init_canvas:
            pc.albedo[:] = cv2.cvtColor(cv2.imread(args.init_canvas), cv2.COLOR_BGR2RGB)
    fps = 30
    n_frames = int(args.seconds * fps)
    t_cum = np.cumsum([r[3] for r in results]).astype(float)
    frame_at = np.searchsorted(t_cum, np.linspace(0, t_cum[-1], n_frames))
    vid = os.path.join(OUT, f"{args.tag}_painting.mp4")
    vw = cv2.VideoWriter(vid, cv2.VideoWriter_fourcc(*"mp4v"), fps, (1920, 1080))

    def set_brush(colour, load):
        c = np.append(np.asarray(colour, np.float32) / 255, 1)
        for k, g in enumerate(brush_geoms):
            mix = (0.55, 0.85, 0.95)[k] * (0.4 + 0.6 * load)
            m.geom_rgba[g] = (1 - mix) * bristle_rgba + mix * c

    def frame(q, texture=None):
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        push_canvas_texture(m, r_main, pc.render() if texture is None else texture)
        m.light_castshadow[:] = 0  # close-up: the arm's shadow would hide the paint
        r_main.update_scene(d, camera=cam)
        img = r_main.render().copy()
        m.light_castshadow[:] = 1  # wide inset: shadows ground the arm and table on the floor
        r_main.update_scene(d, camera=wide)
        inset = cv2.resize(r_main.render(), (480, 270), interpolation=cv2.INTER_AREA)
        img[20:290, 20:500] = inset
        cv2.rectangle(img, (20, 20), (500, 290), (255, 255, 255), 2)
        vw.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    f, prev_col = 0, None
    for i, (s, r) in enumerate(zip(strokes, results)):
        dip = r[4] if len(r) > 4 else None
        load = s.get("_load", 1.0)
        if dip is not None:
            col = tuple(s["color"])
            m.geom_rgba[paint_geoms[s["_dip"]]] = np.append(np.asarray(col, np.float32) / 255, 1)
            tex = pc.render()
            if col != prev_col:  # colour change: show the trip to the palette and the dip
                set_brush(prev_col or (230, 230, 230), 0.1)
                frame(dip[0], tex)
                set_brush(col, 1.0)
                frame(dip[1], tex)
                frame(dip[0], tex)
            else:  # reload with the same colour
                set_brush(col, 1.0)
                frame(dip[1], tex)
            pc.dip(col)
            prev_col = col
        pc.stroke(s, r[1], load)
        set_brush(s["color"], pc.load)
        while f < n_frames and frame_at[f] <= i:
            frame(r[2])
            f += 1
    for _ in range(fps * 3):
        frame(arm.q_rest)
    vw.release()

    lit = pc.render()
    cv2.imwrite(os.path.join(OUT, f"{args.tag}_canvas.png"), cv2.cvtColor(lit, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(OUT, f"{args.tag}_albedo.png"), cv2.cvtColor(pc.albedo_u8(), cv2.COLOR_RGB2BGR))
    pc.save(os.path.join(OUT, f"{args.tag}_paint_state.npz"))
    # top-down photo of the finished canvas inside the sim, at native resolution
    d.qpos[:] = arm.q_rest
    mujoco.mj_forward(m, d)
    r_big = mujoco.Renderer(m, h, w)
    push_canvas_texture(m, r_big, lit)
    top = mujoco.MjvCamera()
    top.lookat = [CANVAS_POS[0], CANVAS_POS[1], CANVAS_TOP_Z]
    top.azimuth, top.elevation = 90, -90  # verified: renders the texture upright, unflipped
    top.distance = CANVAS_HALF[1] / np.tan(np.radians(m.vis.global_.fovy / 2))
    r_big.update_scene(d, camera=top)
    cv2.imwrite(os.path.join(OUT, f"{args.tag}_scene_topdown.png"), cv2.cvtColor(r_big.render(), cv2.COLOR_RGB2BGR))

    import imageio_ffmpeg
    h264 = vid[:-4] + "_h264.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", vid, "-c:v", "libx264", "-crf", "20", "-pix_fmt",
                    "yuv420p", "-movflags", "+faststart", h264], check=True, capture_output=True)
    print(f"wrote {h264}, {args.tag}_canvas.png, {args.tag}_albedo.png, {args.tag}_scene_topdown.png")


if __name__ == "__main__":
    main()
