"""Compares a trained contact-control policy against the fixed heuristic
baseline (constant press=1mm, substeps=150, no tilt — what sim/paint_stroke.py
uses) on the exact same waypoints and env, so the comparison is apples to
apples rather than across different strokes or execution paths. Targets
models trained on the current 3-action [pressure, speed, angle] env
(rl/env.py) — a model trained before angle control was added won't load
against this env's observation/action shapes.

    python -m rl.evaluate [model_path]
"""
from __future__ import annotations

import sys

import numpy as np
from stable_baselines3 import PPO

from rl.env import MAX_PRESS, SUBSTEP_RANGE
from rl.train import make_eval_env


def action_for(press: float, substeps: int, tilt_normalized: float) -> np.ndarray:
    a0 = 2 * (press / MAX_PRESS) - 1
    a1 = 2 * (substeps - SUBSTEP_RANGE[0]) / (SUBSTEP_RANGE[1] - SUBSTEP_RANGE[0]) - 1
    return np.array([a0, a1, tilt_normalized], dtype=np.float32)


def run(env, get_action) -> dict:
    obs, _ = env.reset()
    total_r, errs, touches, sats = 0.0, [], 0, 0
    done = False
    while not done:
        action = get_action(obs)
        obs, r, term, trunc, info = env.step(action)
        total_r += r
        errs.append(info["tracking_err"])
        touches += int(info["touched"])
        sats += int(info["saturated"])
        done = term or trunc
    return {"reward": total_r, "mean_err": float(np.mean(errs)), "touches": touches, "saturations": sats}


def main() -> None:
    model_path = sys.argv[1] if len(sys.argv) > 1 else "out/contact_policy_ppo.zip"
    model = PPO.load(model_path)
    print(f"loaded {model_path}")

    env = make_eval_env()
    heuristic = run(env, lambda obs: action_for(0.001, 150, 0.0))
    print(f"fixed heuristic (press=1mm, substeps=150, tilt=0): {heuristic}")

    env = make_eval_env()
    policy = run(env, lambda obs: model.predict(obs, deterministic=True)[0])
    print(f"trained policy:                                    {policy}")

    print(f"\ntracking error: heuristic {heuristic['mean_err']:.4f}m -> policy {policy['mean_err']:.4f}m "
          f"({'better' if policy['mean_err'] < heuristic['mean_err'] else 'worse'})")
    print(f"saturations:    heuristic {heuristic['saturations']} -> policy {policy['saturations']} "
          f"({'better' if policy['saturations'] < heuristic['saturations'] else 'worse or equal'})")


if __name__ == "__main__":
    main()
