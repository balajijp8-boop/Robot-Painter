"""Phase 3 — compose the MuJoCo "world": the validated Panda arm (no stock
gripper) from mujoco_menagerie, a brush end-effector rigidly mounted at its
flange attachment site, and a canvas lying flat on a table. Built with
MuJoCo's MjSpec editing API directly against panda_nohand.xml (see
docs/RESOURCES.md) rather than hand-authoring the arm.

The canvas is table-mounted (horizontal), not wall-mounted (vertical) —
changed after the vertical version kept saturating actuators on some
targets no amount of controller tuning (gravity comp, ctrl ramping, reward
reweighting) fully fixed. A vertical easel makes the arm reach forward and
hold position against gravity at an extended, awkward angle; a table lets
it reach down and press, which is both the mechanically natural direction
for this arm and how real robot-painting setups (FRIDA, e-David) are
actually built. Verified this fixed it: max actuator load across 5 test
points dropped from 100% (pinned) to 68%, and the 5-stroke paint_canvas.py
contact rate went from 71% to 100% — see README for the full comparison.

The brush is styled after a real da Vinci (Germany) round synthetic
watercolor brush: matte black handle, silver ferrule, dark tapered
bristles. All of it past the ferrule is visual only (contype=0); the
collision geometry is still just the tip sphere, unchanged.

This script is the source of truth (re-run it to regenerate the model
deterministically). It also dumps painter_scene.xml alongside it for
human inspection, but that dump references mesh assets by the same
relative path panda_nohand.xml uses ("assets/..."), which only resolves
from within the cached mujoco_menagerie checkout — don't try to load the
dumped XML from a different working directory, use this script instead.

    python -m sim.build_scene
"""
from __future__ import annotations

import os

import cv2
import mujoco
import numpy as np
from robot_descriptions import panda_mj_description

TABLE_TOP_Z = 0.20  # table surface height, world z
TABLE_HALF_EXTENTS = (0.15, 0.15, 0.01)  # 30x30cm top, 2cm thick
CANVAS_POS = (0.42, 0.0, TABLE_TOP_Z + 0.005)  # sits directly on the table surface
CANVAS_HALF_EXTENTS = (0.09, 0.09, 0.005)  # 18x18cm face, thin in Z (was thin in X when wall-mounted)
CANVAS_TEX_RES = 256  # square, matches the square physical canvas; see push_canvas_texture()
# Kept small deliberately: a larger panel this close to the base gives the
# IK solver (which has no collision awareness) room to swing the forearm
# into the panel while only optimizing brush-tip pose — observed directly
# when this was 0.15 (wall-mounted version): joint2 saturated at its 87 N.m
# limit and the arm stalled because an elbow/forearm collision geom had
# wedged into the canvas.
BRUSH_SHAFT_LEN = 0.10
BRUSH_TIP_RADIUS = 0.003  # thinned from 0.008 for finer strokes — see README for what this does and doesn't fix
# Brush points straight down (local +Z -> world -Z): a 180 deg rotation
# about the X axis. Verified empirically in sim/ik_demo.py, not just by
# hand — a target_quat is only as good as its actual measured effect.
DOWN_QUAT = (0.0, 1.0, 0.0, 0.0)


def build_spec(canvas_half_extents=CANVAS_HALF_EXTENTS, tex_size=(CANVAS_TEX_RES, CANVAS_TEX_RES)) -> mujoco.MjSpec:
    """tex_size is (width, height); pass a non-square canvas_half_extents with a matching
    tex_size aspect for non-square images (sim/paint_4k.py uses 16:9 at 3840x2160)."""
    nohand_path = os.path.join(panda_mj_description.PACKAGE_PATH, "panda_nohand.xml")
    spec = mujoco.MjSpec.from_file(nohand_path)
    spec.modelname = "painter_scene"

    # --- brush end-effector, rigidly mounted at the flange attachment site ---
    # Looks like an actual paintbrush (wood handle / metal ferrule / tapered
    # bristle tuft), not a plain stick — stacked cylinders of decreasing
    # radius fake a cone, since MuJoCo has no native tapered primitive.
    # All of this is visual only (contype=0, conaffinity=0); the collision
    # geometry is still just the tip sphere below, unchanged, so none of
    # the tuned contact physics or the BRUSH_SHAFT_LEN/BRUSH_TIP_RADIUS
    # reach/press-depth math elsewhere in the codebase is affected.
    attachment = spec.body("attachment")
    brush = attachment.add_body(name="brush")

    # Modeled after a real da Vinci (Germany) round synthetic watercolor
    # brush: matte black lacquered handle, silver ferrule, dark bristles
    # tapering to a point.
    handle_len, ferrule_len = 0.055, 0.014
    bristle_len = BRUSH_SHAFT_LEN - handle_len - ferrule_len
    z = 0.0
    brush.add_geom(
        name="brush_handle", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0, 0, z + handle_len / 2], size=[0.007, handle_len / 2, 0],
        rgba=[0.07, 0.07, 0.08, 1], contype=0, conaffinity=0,
    )
    z += handle_len
    brush.add_geom(
        name="brush_ferrule", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0, 0, z + ferrule_len / 2], size=[0.0095, ferrule_len / 2, 0],
        rgba=[0.75, 0.76, 0.78, 1], contype=0, conaffinity=0,
    )
    z += ferrule_len
    # Taper toward BRUSH_TIP_RADIUS — the last segment has to end exactly
    # there since that sphere is the actual collision geometry.
    bristle_segments = [(0.009, 0.40), (0.0065, 0.30), (0.0045, 0.18), (BRUSH_TIP_RADIUS, 0.12)]
    for i, (radius, frac) in enumerate(bristle_segments):
        seg_len = bristle_len * frac
        brush.add_geom(
            name=f"brush_bristle_{i}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0, 0, z + seg_len / 2], size=[radius, seg_len / 2, 0],
            rgba=[0.22, 0.20, 0.19, 1], contype=0, conaffinity=0,
        )
        z += seg_len

    tip = brush.add_body(name="brush_tip_body", pos=[0, 0, BRUSH_SHAFT_LEN])
    tip.add_geom(
        name="brush_tip_geom", type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[BRUSH_TIP_RADIUS, 0, 0], rgba=[0.22, 0.20, 0.19, 1],
        condim=3, friction=[1.0, 0.005, 0.0001],
        solref=[0.01, 1], solimp=[0.9, 0.95, 0.001, 0.5, 2],
    )
    tip.add_site(name="brush_tip", pos=[0, 0, BRUSH_TIP_RADIUS])

    # --- world dressing: floor, light, table, canvas lying flat on it ---
    wb = spec.worldbody
    # Checker floor: a flat untextured plane gave no ground reference, so the arm and
    # table read as floating in renders even though both stand on z=0.
    spec.add_texture(name="floor_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     width=512, height=512, rgb1=[0.42, 0.45, 0.48], rgb2=[0.33, 0.36, 0.39])
    floor_mat = spec.add_material(name="floor_mat", texrepeat=[8, 8], reflectance=0.05)
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_tex"
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material="floor_mat")
    wb.add_light(name="painter_light", pos=[0.3, 0, 1.6], dir=[0, 0, -1])

    table_pos = [CANVAS_POS[0], CANVAS_POS[1], TABLE_TOP_Z - TABLE_HALF_EXTENTS[2]]
    table = wb.add_body(name="table", pos=table_pos)
    table.add_geom(
        name="table_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(TABLE_HALF_EXTENTS),
        rgba=[0.4, 0.28, 0.18, 1],
    )
    leg_half_len = (TABLE_TOP_Z - 2 * TABLE_HALF_EXTENTS[2]) / 2
    leg = table.add_body(name="table_leg", pos=[0, 0, -TABLE_HALF_EXTENTS[2] - leg_half_len])
    # four visual corner legs so the table visibly stands on the floor
    for i, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
        leg.add_geom(
            name=f"table_corner_leg_{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[sx * (TABLE_HALF_EXTENTS[0] - 0.015), sy * (TABLE_HALF_EXTENTS[1] - 0.015), 0],
            size=[0.012, 0.012, leg_half_len], rgba=[0.3, 0.2, 0.12, 1], contype=0, conaffinity=0,
        )
    leg.add_geom(
        name="table_leg_geom", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.03, leg_half_len, 0], rgba=[0.2, 0.2, 0.2, 1],
    )

    # Live-updatable texture so the actual painted result becomes visible on the 3D
    # canvas geom, not just in a separate 2D composite - the 3D render used to show a
    # blank canvas for the entire session regardless of how much had actually been
    # painted (only the 2D "what got painted" image was ever updated), which read as
    # "the robot isn't really painting" even though contact/tracking were real and
    # correct the whole time. Fixed resolution (square, matching the square physical
    # canvas) rather than tied to any one stroke plan's canvas_size, since different
    # plans use different pixel resolutions - see push_canvas_texture() in this module
    # for how a live composite gets resized and written into it.
    tex_w, tex_h = tex_size
    tex = spec.add_texture(name="canvas_tex", type=mujoco.mjtTexture.mjTEXTURE_2D,
                            width=tex_w, height=tex_h, nchannel=3)
    tex.data = bytes([255]) * (tex_w * tex_h * 3)
    canvas_mat = spec.add_material(name="canvas_mat")
    canvas_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "canvas_tex"

    canvas_body = wb.add_body(name="canvas_body", pos=list(CANVAS_POS))
    canvas_body.add_geom(
        name="canvas", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(canvas_half_extents),
        material="canvas_mat", condim=3, friction=[0.5, 0.005, 0.0001],
        solref=[0.01, 1], solimp=[0.9, 0.95, 0.001, 0.5, 2],
    )

    return spec


def push_canvas_texture(model, renderer, canvas_img: np.ndarray) -> None:
    """Write a live 2D canvas composite (any HxWx3 uint8 RGB array - typically the same
    `canvas_img` the 2D output PNGs are built from) onto the 3D canvas geom's texture and
    upload it to the GPU, so the next renderer.render() call actually shows it. Verified
    the texture's row/col orientation empirically (rendered a corner-marked test texture
    from directly above and read back the actual pixel colors, not assumed): texture row 0
    -> top of the geom, col 0 -> left, no flip needed for a standard top-down image array.
    `renderer` must be the same mujoco.Renderer used for subsequent render() calls - texture
    upload needs its GL context, which mujoco.Renderer doesn't expose publicly, so this
    reaches into its private `_mjr_context` attribute (confirmed present by inspecting a
    real Renderer instance's __dict__, not guessed from documentation)."""
    tex_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, "canvas_tex")
    tw, th = int(model.tex_width[tex_id]), int(model.tex_height[tex_id])
    img = canvas_img.astype(np.uint8)
    resized = img if img.shape[:2] == (th, tw) else cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
    adr = model.tex_adr[tex_id]
    size = tw * th * model.tex_nchannel[tex_id]
    model.tex_data[adr: adr + size] = resized.reshape(-1)
    mujoco.mjr_uploadTexture(model, renderer._mjr_context, tex_id)


def main() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sim_dir = os.path.join(repo_root, "sim")
    out_dir = os.path.join(repo_root, "out")
    os.makedirs(out_dir, exist_ok=True)

    spec = build_spec()
    model = spec.compile()
    spec.to_file(os.path.join(sim_dir, "painter_scene.xml"))

    data = mujoco.MjData(model)

    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if key_id >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)

    for _ in range(200):
        mujoco.mj_step(model, data)
    if not np.all(np.isfinite(data.qpos)):
        raise RuntimeError("Simulation went unstable (non-finite qpos) — check contact/solver params.")

    tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "brush_tip")
    print(f"bodies: {model.nbody}  joints: {model.njnt}  dof: {model.nv}")
    print(f"brush_tip site world pos after 200 settle steps: {data.site_xpos[tip_id]}")
    print(f"wrote {os.path.join(sim_dir, 'painter_scene.xml')}")

    try:
        renderer = mujoco.Renderer(model, height=480, width=640)
        cam = mujoco.MjvCamera()
        cam.lookat = [0.3, 0, 0.25]
        cam.distance = 1.1
        cam.azimuth = 130
        cam.elevation = -30
        renderer.update_scene(data, camera=cam)
        img = renderer.render()
        preview_path = os.path.join(out_dir, "scene_preview.png")
        cv2.imwrite(preview_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        print(f"wrote {preview_path}")
    except Exception as exc:  # noqa: BLE001 — rendering is a nice-to-have verification step
        print(f"physics OK, but offscreen render failed ({exc!r}) — no GL context available here.")


if __name__ == "__main__":
    main()
