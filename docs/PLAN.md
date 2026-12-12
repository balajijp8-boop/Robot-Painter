# Robotic Painting System — VLA/VLM + RL Architecture Plan

*Transcribed from `robot painter plan.pdf` for in-repo reference.*

## 1. Overview

A 7-DOF robotic arm holds a brush and paints images uploaded through a web interface. A Vision-Language(-Action) model (VLM/VLA) interprets the image and produces a semantic stroke plan; a reinforcement-learned control policy executes each stroke with realistic brush-canvas contact dynamics. The system is prototyped in MuJoCo and validated/deployed via Isaac Sim.

**Core design principle:** the VLA decides *what* to paint and in what style/order; the RL policy decides *how* to physically execute a stroke well (pressure, speed, angle). Splitting responsibility this way avoids forcing either model to do the job the other is better at.

## 2. System Architecture

```
┌─────────────┐     ┌──────────────────┐     ┌────────────────────┐
│  Frontend   │────▶│  VLM/VLA Planner │────▶│  RL Contact Policy │
│(upload, UI) │     │(stroke plan JSON)│     │ (pressure/speed)   │
└─────────────┘     └──────────────────┘     └────────────────────┘
                                                        │
                                                        ▼
                                        ┌───────────────────────────┐
                                        │   IK + Trajectory Layer   │
                                        │ (7DOF null-space resolve) │
                                        └───────────────────────────┘
                                                        │
                                                        ▼
                                        ┌───────────────────────────────┐
                                        │  Simulation (MuJoCo → Isaac)  │
                                        │   canvas state feedback loop  │
                                        └───────────────────────────────┘
```

### Layer 1 — Frontend
- Web app (React): image upload, style/text prompt, live preview, start/pause/replay controls.
- REST for job submission, WebSocket for live sim/robot status and canvas progress streaming.

### Layer 2 — VLM/VLA Planning (semantic core)
- Input: uploaded image + optional text style prompt.
- VLM performs semantic decomposition: subjects, regions, style intent.
- Output: structured **stroke plan** (JSON) — ordered strokes with approximate path, color, stroke type, target opacity/width.
- Because VLMs are weak at precise pixel coordinates, pair with a grounding step: VLM identifies regions/objects; a coordinate-regression head or classical CV fallback converts these into precise stroke anchor points.
- Canvas state is fed back to the VLM after each stroke (or batch of strokes) for iterative refinement — did the stroke land as intended, should the next stroke adjust?

### Layer 3 — RL Contact-Control Policy (mandatory)
- Input: target stroke spec from VLA (width, opacity, curvature) + current brush/canvas state.
- Output: pressure, speed, and angle profile for executing that stroke.
- Trained in MuJoCo (fast contact dynamics), fine-tuned/validated in Isaac Sim (domain randomization for sim-to-real).
- Reward: stroke fidelity (width/opacity error vs. target) − smear penalty − joint-limit/jerk penalty.

### Layer 4 — IK / Trajectory
- Numerical IK with null-space resolution for the 7th DOF (e.g. Pinocchio or MoveIt IK) — handles redundancy while tracking end-effector XYZ + orientation.
- Spline-smoothed trajectories between stroke waypoints, velocity-limited for contact stability.

### Layer 5 — Simulation
- **MuJoCo**: primary RL training environment — fast, parallelizable, good soft-contact approximation for brush-canvas interaction.
- **Isaac Sim**: higher-fidelity validation, photorealistic rendering, ROS2 hardware-in-the-loop, GPU-parallel training via Isaac Lab if scaling RL training.

## 3. Data & Training Pipeline

1. **Bootstrap stroke-plan data** — generate stroke plans from the classical CV pipeline (edge/contour/vectorization) on a corpus of images; use these as initial fine-tuning labels for the VLA's stroke-planning output.
2. **RL policy training** — train the contact-control policy in MuJoCo against synthetic stroke targets (width/opacity/curvature sampled across a realistic range); reward from simulated stroke-fidelity metrics.
3. **Integration loop** — VLA outputs stroke plan → RL policy executes each stroke → rendered canvas state feeds back to VLM for the next decision.
4. **Sim-to-real validation** — transfer/validate in Isaac Sim with domain randomization (brush wear, paint viscosity, lighting) before any real hardware deployment.

## 4. Phased Build Plan

| Phase | Goal | Key Deliverable |
|---|---|---|
| 0 | Calibration | Canvas pose in robot base frame; pixel↔world transform |
| 1 | Classical bootstrap pipeline | CV-based stroke plan generator (fallback + label source) |
| 2 | VLA/VLM integration | Structured stroke-plan JSON schema + VLM fine-tuning/prompting |
| 3 | IK/trajectory layer | 7DOF null-space IK + spline trajectory execution in MuJoCo |
| 4 | RL contact policy | Train pressure/speed/angle policy in MuJoCo against fidelity reward |
| 5 | Closed-loop integration | VLA + RL + IK executing full paintings in MuJoCo, with canvas feedback |
| 6 | Isaac Sim validation | Port to Isaac Sim, domain randomization, higher-fidelity checks |
| 7 | Hardware deployment (optional) | Sim-to-real transfer, real brush/canvas calibration |

## 5. Key Open Design Decisions

- **VLA output granularity**: stroke-level waypoints (recommended) vs. full end-to-end joint-level actions (harder, more training cost, less debuggable).
- **VLM fine-tuning vs. prompting**: whether to fine-tune on painting-specific stroke data or rely on few-shot prompting with a strong general VLM.
- **Reward design for RL**: need a reliable simulated fidelity metric (rendered stroke vs. target) — this is the hardest engineering piece and worth prototyping early.
- **Feedback loop frequency**: per-stroke vs. per-region VLM feedback — affects both painting quality and latency/cost.

## 6. Honest Risk Notes

- Two learned components (VLA fine-tuning + RL policy) increase project scope vs. a deterministic pipeline — budget accordingly.
- RL reward signal quality is the single biggest risk to policy quality; invest early in a good stroke-fidelity metric.
- Sim-to-real gap (paint physics, brush wear) will likely require either additional domain randomization or a residual real-world fine-tuning pass.
