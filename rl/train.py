"""Train the Phase 4 contact-control policy (PPO, stable-baselines3).

Samples a *different random stroke* from stroke_plan.json each episode
(8 waypoints from it) rather than always the same fixed stroke #15 - the
original fixed-stroke version let the policy overfit to one specific
waypoint geometry, which was harmless with the old forgiving thick brush
tip but confirmed directly to break generalization once the tip was
thinned (100%->18% contact on real strokes despite great accuracy on the
few it hit). Randomizing the training task is the fix.

    python -m rl.train [total_timesteps]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from rl.env import PainterStrokeEnv
from sim.paint_stroke import pixel_to_world
from sim.trajectory import smooth_trajectory

TRAJ_MAX_SPEED = 0.1  # must match rl/paint_with_policy.py exactly - see _load_dab_waypoints
TRAJ_DT = 0.05


def _load_candidate_strokes(min_points: int = 6) -> tuple[list, tuple[int, int]]:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    plan = json.load(open(os.path.join(repo_root, "out", "stroke_plan.json")))
    strokes = [s for s in plan["strokes"] if len(s["path"]) >= min_points]
    return strokes, tuple(plan["canvas_size"])


def _load_dab_waypoints(plan_filename: str = "neural_paint_final_plan.json") -> list[list]:
    """Real neural_paint dab strokes, smoothed exactly like deployment
    (rl.paint_with_policy) does it - most collapse to just 2 waypoints
    since their intended arc length is near-zero, a completely different
    regime from stroke_plan.json's longer strokes this env was exclusively
    trained on before. Confirmed root cause of the policy mistracking real
    dabs (1.28-1.31cm mean vs. the fixed heuristic's 0.28cm on the
    identical waypoints): the policy had simply never seen a near-zero
    delta-to-target observation during training. Training on the real
    thing (not a synthetic short-stroke approximation) closes that gap
    directly. Returns [] if the plan file doesn't exist yet (e.g. a fresh
    checkout with no neural_paint run behind it) - make_env() falls back
    to classical-only sampling in that case.
    """
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(repo_root, "out", plan_filename)
    if not os.path.exists(path):
        return []
    plan = json.load(open(path))
    canvas_w, canvas_h = plan["canvas_size"]
    dab_paths = []
    for s in plan["strokes"]:
        raw_path = [pixel_to_world(px, py, canvas_w, canvas_h) for px, py in s["path"]]
        world_path = smooth_trajectory(raw_path, max_speed=TRAJ_MAX_SPEED, dt=TRAJ_DT)
        if len(world_path) >= 2:
            dab_paths.append(world_path)
    return dab_paths


def make_env(dab_fraction: float = 0.5) -> Monitor:
    strokes, (canvas_w, canvas_h) = _load_candidate_strokes()
    dab_waypoints = _load_dab_waypoints()
    rng = np.random.default_rng()
    if dab_waypoints:
        print(f"training mix: {len(strokes)} classical strokes, {len(dab_waypoints)} real dab strokes "
              f"({dab_fraction:.0%} of episodes sampled from dabs)")
    else:
        print("no neural_paint dab plan found - training on classical strokes only")

    def sample_waypoints() -> list[np.ndarray]:
        if dab_waypoints and rng.random() < dab_fraction:
            return dab_waypoints[rng.integers(len(dab_waypoints))]
        stroke = strokes[rng.integers(len(strokes))]
        path = stroke["path"]
        idxs = np.linspace(0, len(path) - 1, 8).astype(int)
        return [pixel_to_world(path[i][0], path[i][1], canvas_w, canvas_h) for i in idxs]

    return Monitor(PainterStrokeEnv(sample_waypoints))


def make_eval_env(stroke_idx: int = 15) -> Monitor:
    """Fixed (non-random) single-stroke env for fair heuristic-vs-policy
    comparison in rl/evaluate.py — make_env() above is intentionally
    randomized for training diversity, which would make two separate
    make_env() calls land on different strokes and break the "identical
    waypoints" comparison rl/evaluate.py depends on.
    """
    strokes, (canvas_w, canvas_h) = _load_candidate_strokes(min_points=1)
    path = strokes[stroke_idx]["path"]
    idxs = np.linspace(0, len(path) - 1, 8).astype(int)
    waypoints = [pixel_to_world(path[i][0], path[i][1], canvas_w, canvas_h) for i in idxs]
    return Monitor(PainterStrokeEnv(waypoints))


def main() -> None:
    total_timesteps = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(repo_root, "out")
    os.makedirs(out_dir, exist_ok=True)

    # The actual bottleneck in this env is MuJoCo physics stepping (single
    # env, CPU-only — MJX would parallelize this on GPU, but its CUDA
    # wheels aren't reliably installable on native Windows without WSL2;
    # tried it, jax/jaxlib versions conflicted, reverted). What *does* run
    # on the GPU here is genuine: the policy/value network itself, sized up
    # from SB3's default 64x64 to 256x256 so there's real work to put there.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"training on device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    env = make_env()
    model = PPO(
        "MlpPolicy", env, verbose=1, n_steps=64, batch_size=32,
        policy_kwargs={"net_arch": [256, 256]},
        tensorboard_log=None, device=device,
    )
    model.learn(total_timesteps=total_timesteps, progress_bar=False)
    model_path = os.path.join(out_dir, "contact_policy_ppo.zip")
    model.save(model_path)
    print(f"wrote {model_path}")

    ep_rewards = env.get_episode_rewards()
    if ep_rewards:
        n = min(10, len(ep_rewards))
        print(f"episodes: {len(ep_rewards)}  first {n} mean: {np.mean(ep_rewards[:n]):.3f}  "
              f"last {n} mean: {np.mean(ep_rewards[-n:]):.3f}")


if __name__ == "__main__":
    main()
