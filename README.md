# Robot Painter

A simulated 7-DOF robot arm (Franka Panda, MuJoCo) that paints any image with a brush and real-looking oil paint. A **VLA** (vision-language-action policy) plans every layer from what the robot has actually painted so far. It paints the way human painters do: outline first, then building up layer by layer, including an old-master / Leonardo da Vinci mode (underpainting → glazes → sfumato).

![Robot painting Butters stage by stage in MuJoCo](docs/media/butters_demo.gif)

▶ [Demo video (45 s, sped up)](docs/media/butters_demo.mp4): human-stage mode, ~120k strokes, real palette dips

![Stages the robot painted: block-in, build-up, refine, final](docs/media/butters_layers.jpg)

```
image + instruction
  -> VLA (frozen SmolVLM-256M + MiniLM context -> FiLM U-Net): colour map + paint mask
  -> stroke compiler (palette regions -> confined brush strokes, painterly order)
  -> world model preview (predicted contact paths + sim time)
  -> MuJoCo robot paints it: IK, palette dips, bristle/paint model on a 3D canvas
  -> the VLA observes the real canvas -> plans the next layer / corrections
```

## Quick start

```bash
conda activate mirte_rl            # Python 3.10, torch + CUDA, mujoco
pip install -r requirements.txt

python app.py                      # chat frontend on http://127.0.0.1:7860
```

In the app: upload an image and type `robot paint it`. Tick **human mode** for stage-by-stage painting. Use `resume` to continue an interrupted run, and **Past paintings** to replay finished videos.

From the command line:

```bash
# old-master layers: imprimatura -> drawing -> umber -> colour -> glazes -> detail
python -m vla.paint photo.jpg "sfumato, soft edges, built up in thin layers" --tag my_run --master --side 960
python -m vla.paint photo.jpg "..." --tag my_run --master --resume   # continue after an interruption

# human-video stages: block-in -> build-up -> refine -> detail
python -m vla.paint photo.jpg "paint it with sharp detail" --tag my_run --human

# single closed-loop VLA pass + correction pass
python -m vla.paint photo.jpg "poster style" --tag my_run
```

Outputs go to `out/` (git-ignored):
- `<tag>_painting.mp4`: the robot painting it
- `<tag>_*_canvas.png`: the lit canvas after each layer
- `<tag>_*_albedo.png`: what the VLA sees

Set `PAINT_WORKERS` (in PowerShell, `$env:PAINT_WORKERS="4"`) to limit parallel sim workers on low-RAM machines.

## How it paints like a painter

| Step | What happens | Where |
|---|---|---|
| Ground | Transparent warm ochre imprimatura | `vla/master.py` (`STAGES`) |
| Drawing | Main contours as thin umber line strokes, longest (silhouette) first | `stroke_plan/painterly.py` (`outline_strokes`) |
| Underpainting | Brown value study, then muted colour layer | `vla/master.py` |
| Glazes / scumbles | Thin transparent layers (stroke opacity); scumbles only lighten, dark glazes only deepen | `vla/paint.py` (`run_master`) |
| Detail | VLA flags still-wrong pixels; closed-loop correction | `vla/paint.py` |
| Stroke order | Big brushes first, then patch by patch from the face outwards, not raster rows | `stroke_plan/painterly.py` (`painterly_order`) |

![Outline first; old raster order vs new painterly order](docs/media/butters_stroke_order.jpg)

The layer recipe follows the stratigraphy shown in "How To Paint Sfumato Like Leonardo Da Vinci" (Richard Barton Studio, CC BY).

## What the VLA learned from

- **Instruction styles** (sharp / poster / loose / portrait) on 1,200 photos: `vla/build_dataset.py`, `vla/styles.py`, `vla/train_policy.py`.
- **Human painting videos**: 97 CC-licensed time-lapses from Wikimedia Commons and CC-BY YouTube (licences checked with yt-dlp). The videos are segmented into stage sequences by `vla/human_process.py` and modelled by `vla/human_model.py`. Fine-tuning: `vla/train_human.py`.
- **Old-master layer transitions**: `vla/train_master.py`. Image embeddings are shuffled and noised so the policy reads the pixels and the instruction rather than memorising photo identity. Check it with `python -m vla.eval_master <image>`.

Checkpoints are not in git: `out/vla_policy*.pt`, `out/world_model.pt`.

## Repo layout

| Path | Contents |
|---|---|
| `vla/` | VLA policy, encoders, training, closed-loop painting (`paint.py`), human-video processing |
| `world_model/` | Learned stroke → executed-path / sim-time model used for previews |
| `stroke_plan/` | Stroke compilers: 1:1 palette fill (`vector_paint.py`), painterly ordering, classical / stencil generators |
| `sim/` | MuJoCo scene, IK, 4K parallel painting sim with paint model and palette (`paint_4k.py`, `paint_model.py`) |
| `rl/` | PPO contact-control policy (earlier pipeline) |
| `neural_paint/` | Differentiable stroke optimisation (earlier pipeline) |
| `app.py` | Gradio chat frontend |
| `docs/` | Design plan, resources, full development log (`DEVLOG.md`) |

## Status

Working end to end: the Da Vinci-layer portrait reached 34.1 dB vs source (76 min, RTX 5060 laptop).

**Remaining work** (details in [HANDOFF.md](HANDOFF.md)):
1. Da Vinci mode (`--master`) is not yet exposed in the frontend.
2. The imprimatura layer shows stripes, because its overlapping semi-transparent rows double up.
3. Scumble and dark-glaze layers change only 0–2% of the canvas; the detail pass does most of the late work.
4. 13 downloaded CC old-master videos are not yet processed into training data.
5. Isaac Sim validation and real hardware are not started.

## Credits

- Robot model: Franka Panda from [mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie) (via `robot_descriptions`).
- Encoders: SmolVLM-256M, all-MiniLM.
- Human painting videos: CC-licensed; per-video credits are in `out/human_videos/*/selected.json` and `manifest.json`.
- Prior art: [FRIDA](https://github.com/cmubig/Frida) (CMU).
