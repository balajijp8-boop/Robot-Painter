# Open-Source Resources

Found while scoping Phases 2-6. Not yet integrated into the code — reference for when we get there.

## Robot arm models (Phase 3+) — use, don't hand-build

**[mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie)** (Google DeepMind) — curated, physically-validated MJCF models. 7-DOF arms: Panda & FR3 (Franka Robotics), iiwa14 (KUKA), Sawyer (Rethink), xarm7 (UFACTORY), ARX L5, PiPER (AgileX). Panda is BSD-3-Clause and MJX-compatible (fast parallel RL on GPU).

Load via the [`robot_descriptions`](https://github.com/robot-descriptions/robot_descriptions.py) package instead of vendoring files — confirmed working on this machine:

```python
from robot_descriptions import panda_mj_description
import mujoco
model = mujoco.MjModel.from_xml_path(panda_mj_description.MJCF_PATH)
```

7 arm joints (`joint1`-`joint7`) + 2-finger parallel gripper (`finger_joint1/2`). Cached at `~/.cache/robot_descriptions/`. The stock gripper will need swapping for a brush mount — a small end-effector edit to the MJCF, not a from-scratch arm build. If Panda's mount geometry is awkward for that, `xarm7` or `fr3` are drop-in alternatives in the same collection.

**[Isaac Lab](https://github.com/isaac-sim/IsaacLab)** / **[Isaac Sim](https://github.com/isaac-sim/IsaacSim)** — both fully open source now. Isaac Lab ships sim-ready robot assets for Phase 6 GPU-parallel RL/validation, on the platform the plan already targets.

## Directly relevant prior art

**[FRIDA (CMU)](https://github.com/cmubig/Frida)** — open-source robot painter out of CMU's Robotics Institute (Peter Schaldenbrand, Jean Oh, Jim McCann). Finalist, Best Paper in Deployed Systems, ICRA 2023. Text or image prompt → brush strokes → real arm, on **xArm, Franka Emika, or Rethink Sawyer** — all three are also in mujoco_menagerie above. Optimizes strokes against CLIP features, L2 distance, style/sketch/emotion matching. This overlaps heavily with Phases 2-4 of our plan (VLA-ish planning + stroke execution) — worth reading closely before building those phases from scratch, and possibly reusing its stroke-optimization or CLIP-guidance code directly. Related: **[CoFRIDA](https://pschaldenbrand.github.io/cofrida/)** (ICRA 2024 Best Paper in HRI, human-robot co-painting fine-tuning).

**[AniPainter](https://github.com/pschaldenbrand/AniPainter)** — same lab, stroke-based rendering of video frames for a TinkerKit Braccio arm. Relevant to the classical bootstrap pipeline (Phase 1 — already built here in `stroke_plan/`) and to animating a painting sequence over time.

**[Compositional Neural Painter](https://github.com/sjtuplayer/Compositional_Neural_Painter)** / **[ndrwmlnk/stroke-rendering](https://github.com/ndrwmlnk/stroke-rendering)** — differentiable stroke-based rendering ("learning to paint"). Relevant to Phase 4/5: a differentiable renderer gives gradient signal from rendered-stroke-vs-target error, instead of only a black-box RL reward — directly addresses the plan's flagged "hardest engineering piece" (fidelity metric / reward design, section 6).

**[gizatt/robot_painting](https://github.com/gizatt/robot_painting)** — MPC + probabilistic program learning + deep learning mixture for robot painting. Different approach, worth a skim for the MPC angle on stroke execution (overlaps with the Phase 3/4 IK + contact-control split).

## VLA models (Phase 2)

**[OpenVLA](https://github.com/openvla/openvla)** — open-source 7B VLA, trained on Open X-Embodiment (970k robot episodes). Outputs low-level robot actions directly, not stroke-level plans — this is a mismatch with the plan's own recommendation (section 5: stroke-level waypoints over end-to-end joint actions). More useful as reference architecture than a drop-in component here; a strong general VLM used with structured/JSON output (few-shot prompted, per the plan's open design question in section 5) is probably the better fit for the stroke-plan JSON this system actually needs.
