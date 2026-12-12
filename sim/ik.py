"""Numerical inverse kinematics with null-space resolution (Phase 3, layer 4
of the architecture plan): damped least-squares on the 6D site Jacobian
(position + orientation) tracks the brush tip to a target pose, while the
redundant 7th DOF is pulled toward a rest posture through the task
null-space instead of being left undetermined.
"""
from __future__ import annotations

import mujoco
import numpy as np


def solve_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    site_id: int,
    target_pos: np.ndarray,
    target_quat: np.ndarray | None = None,
    q_rest: np.ndarray | None = None,
    max_iters: int = 200,
    tol: float = 1e-4,
    damping: float = 1e-2,
    step_scale: float = 1.0,
    null_gain: float = 0.3,
) -> tuple[bool, int, float]:
    """Solves in place: mutates data.qpos (and calls mj_forward) starting
    from its current value. Returns (converged, iterations_used, final_pos_error).
    """
    nv = model.nv
    jacp = np.zeros((3, nv))
    jacr = np.zeros((3, nv))
    site_quat = np.zeros(4)
    err_quat = np.zeros(4)
    neg_quat = np.zeros(4)
    rot_err = np.zeros(3)

    for it in range(max_iters):
        mujoco.mj_forward(model, data)
        pos_err = target_pos - data.site_xpos[site_id]

        if target_quat is None:
            mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
            J = jacp
            err = pos_err
        else:
            mujoco.mju_mat2Quat(site_quat, data.site_xmat[site_id])
            mujoco.mju_negQuat(neg_quat, site_quat)
            mujoco.mju_mulQuat(err_quat, target_quat, neg_quat)
            mujoco.mju_quat2Vel(rot_err, err_quat, 1.0)
            mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
            J = np.vstack([jacp, jacr])
            err = np.concatenate([pos_err, rot_err])

        if np.linalg.norm(pos_err) < tol:
            return True, it, float(np.linalg.norm(pos_err))

        JJt = J @ J.T
        lam = damping * damping * np.eye(JJt.shape[0])
        dq = J.T @ np.linalg.solve(JJt + lam, err)

        if q_rest is not None:
            JtJ_reg = J.T @ np.linalg.solve(JJt + lam, J)
            null_proj = np.eye(nv) - JtJ_reg
            dq = dq + null_proj @ (null_gain * (q_rest - data.qpos[:nv]))

        data.qpos[:nv] = data.qpos[:nv] + step_scale * dq

    mujoco.mj_forward(model, data)
    final_err = float(np.linalg.norm(target_pos - data.site_xpos[site_id]))
    return final_err < tol, max_iters, final_err
