"""Phase 4 — RL contact-control policy environment. The plan specifies the
policy's job as choosing pressure/speed/angle to execute a stroke well;
this covers all three as a 3D continuous action per waypoint, on top of
the same warm-started-IK + physics-stepped-actuator execution built for
Phase 3's sim.paint_stroke.

This directly targets the two failure modes diagnosed while building
Phase 3: pressing too deep saturates the wrist joints and derails
tracking (sim/build_scene.py's canvas-size fix and sim/paint_stroke.py's
press-depth fix both describe the same underlying problem) — here, instead
of a fixed heuristic press depth and dwell time, the policy is rewarded
for finding values that track well without saturating any actuator.
"""
from __future__ import annotations

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from sim.build_scene import BRUSH_TIP_RADIUS, CANVAS_HALF_EXTENTS, CANVAS_POS, DOWN_QUAT, build_spec
from sim.ik import solve_ik

MAX_PRESS = BRUSH_TIP_RADIUS * 0.5  # meters, beyond "just touching"
# Was a hardcoded 0.004 (4mm) - fine when BRUSH_TIP_RADIUS was 8mm (half the
# tip), physically absurd once the tip was thinned to 3mm (4mm of press is
# MORE than the entire tip radius - the sphere would be commanded fully
# through the canvas and out the other side). Confirmed directly this was
# the real root cause of a policy that looked great on the training eval
# task but got 14-18% contact on real strokes: the policy converged to
# always output max press (a reasonable strategy give the reward structure
# rewards firm contact) which was fine at 8mm but catastrophic at 3mm,
# triggering the same joint-saturation failure mode found earlier this
# session on canvas-edge targets. Scaling with the tip radius instead of a
# fixed constant means this can't happen again if the tip size changes.
SUBSTEP_RANGE = (30, 150)
MAX_TILT = 0.2  # radians (~11.5 deg), brush tilt about its local Y axis


class PainterStrokeEnv(gym.Env):
    """One episode = tracking a sequence of world-space waypoints on the
    canvas. Action = [pressure, speed, angle] in [-1, 1], each waypoint.

    `waypoints_world` can be a fixed list (every episode identical - what
    the first thin-tip training run used) or a zero-arg callable returning
    a fresh list each reset(). Training on one fixed stroke let the policy
    overfit to that exact geometry instead of learning a general
    within-stroke strategy - harmless with the old, forgiving thick brush
    tip, but confirmed directly to break generalization once the tip was
    thinned (contact rate collapsed 100%->18% on real strokes despite
    excellent accuracy on the ones it did hit) since the thinner tip
    leaves far less margin for a slightly-off learned press value.
    """

    def __init__(self, waypoints_world):
        super().__init__()
        self._waypoints_source = waypoints_world
        self.waypoints = waypoints_world if isinstance(waypoints_world, list) else waypoints_world()
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-2.0, high=2.0, shape=(7,), dtype=np.float32)

        spec = build_spec()
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        self.tip_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "brush_tip")
        self.tip_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "brush_tip_geom")
        self.canvas_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "canvas")
        self.canvas_top_z = CANVAS_POS[2] + CANVAS_HALF_EXTENTS[2]
        self.q_rest = None
        self.hold_quat = None
        self.wp_idx = 0
        self._last_action = np.zeros(3, dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if not isinstance(self._waypoints_source, list):
            self.waypoints = self._waypoints_source()
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.key_id)
        mujoco.mj_forward(self.model, self.data)
        self.q_rest = self.data.qpos.copy()
        self.hold_quat = np.array(DOWN_QUAT)
        self.wp_idx = 0
        self._last_action = np.zeros(3, dtype=np.float32)

        # Travel to the first waypoint with a fixed, generous heuristic —
        # not policy-controlled, mirrors sim.paint_stroke's pre-position phase.
        self._drive_to(self.waypoints[0], press=0.001, substeps=800, tilt=0.0)
        return self._obs(), {}

    def _tilted_quat(self, tilt: float) -> np.ndarray:
        if tilt == 0.0:
            return self.hold_quat
        delta = np.zeros(4)
        mujoco.mju_axisAngle2Quat(delta, np.array([0.0, 1.0, 0.0]), tilt)
        target_quat = np.zeros(4)
        mujoco.mju_mulQuat(target_quat, self.hold_quat, delta)  # rotate in the brush's local frame
        return target_quat

    def _drive_to(self, target_pos: np.ndarray, press: float, substeps: int, tilt: float) -> tuple[float, bool, bool]:
        saved_qpos = self.data.qpos.copy()
        saved_qvel = self.data.qvel.copy()

        target = target_pos.copy()
        target[2] = self.canvas_top_z - BRUSH_TIP_RADIUS + press
        target_quat = self._tilted_quat(tilt)
        solve_ik(self.model, self.data, self.tip_id, target, target_quat=target_quat, q_rest=self.q_rest[: self.model.nv])
        target_qpos = self.data.qpos[: self.model.nv].copy()

        self.data.qpos[:] = saved_qpos
        self.data.qvel[:] = saved_qvel
        mujoco.mj_forward(self.model, self.data)

        self.data.ctrl[: self.model.nv] = target_qpos
        touched = False
        saturated = False
        force_limit = 0.95 * self.model.actuator_forcerange[:, 1]
        for _ in range(substeps):
            mujoco.mj_step(self.model, self.data)
            for c in range(self.data.ncon):
                con = self.data.contact[c]
                if {con.geom1, con.geom2} == {self.tip_geom_id, self.canvas_geom_id}:
                    touched = True
            if np.any(np.abs(self.data.actuator_force) >= force_limit):
                saturated = True

        reached = self.data.site_xpos[self.tip_id].copy()
        return float(np.linalg.norm(reached - target_pos)), touched, saturated

    def step(self, action: np.ndarray):
        action = np.clip(action, -1.0, 1.0).astype(np.float32)
        press = (action[0] + 1) / 2 * MAX_PRESS
        substeps = int(SUBSTEP_RANGE[0] + (action[1] + 1) / 2 * (SUBSTEP_RANGE[1] - SUBSTEP_RANGE[0]))
        tilt = action[2] * MAX_TILT

        target = self.waypoints[self.wp_idx]
        err, touched, saturated = self._drive_to(target, press, substeps, tilt)

        # Reweighted after the first pass: with err*10 and substeps*0.001,
        # both terms landed in a similar 0.03-0.3 range, so the policy
        # learned to trade tracking accuracy for fewer substeps instead of
        # prioritizing accuracy — confirmed directly (reward improved,
        # mean tracking error got *worse* than the fixed heuristic).
        # err*30 vs substeps*0.0002 makes accuracy dominate by ~10x.
        reward = -err * 30.0
        reward += 0.5 if touched else -0.2
        reward -= 3.0 if saturated else 0.0
        reward -= 0.0002 * substeps
        reward -= 0.05 * float(np.linalg.norm(action - self._last_action))
        self._last_action = action

        self.wp_idx += 1
        terminated = self.wp_idx >= len(self.waypoints)
        info = {"tracking_err": err, "touched": touched, "saturated": saturated}
        return self._obs(), reward, terminated, False, info

    def _obs(self) -> np.ndarray:
        if self.wp_idx < len(self.waypoints):
            delta = self.waypoints[self.wp_idx] - self.data.site_xpos[self.tip_id]
        else:
            delta = np.zeros(3)
        progress = self.wp_idx / max(1, len(self.waypoints))
        return np.concatenate([delta, [progress], self._last_action]).astype(np.float32)
