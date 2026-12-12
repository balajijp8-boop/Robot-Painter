# Handoff: Da Vinci-layer VLA painting (as of 2026-11-20)

The older neural_paint handoff (2026-10-28) is archived at `docs/HANDOFF_neural_paint_2026-10-28.md`.

## REMAINING WORK (not done yet)

1. **Da Vinci mode is not in the frontend.** `app.py` has no option for `run_master` or its `--resume` yet; it runs from the terminal only.
2. **The imprimatura is striped.** Overlapping glaze rows (opacity 0.55) double up into visible stripes.
3. **The late layers do little.** Scumbles and dark glazes change only 0–2% of the canvas, and the detail pass does most of the late work.
4. **13 CC old-master videos were never turned into stage sequences.** This is optional extra training data.
5. **Long sim runs get killed** by Claude Code's low-memory reaper on this 15 GB PC. Run them in a normal terminal.

Details and suggested fixes are under "Known weaknesses / next steps" below.

## State: working end to end

On 2026-11-20 the robot painted the portrait `out/frontend/db7644e574.png` in old-master layers. Final canvas vs source: **34.13 dB**, 76 min wall (resumed run).

| Output | Path |
|---|---|
| Full video | `out/portrait_davinci_painting.mp4` (131 MB) |
| 540p copy | `out/portrait_davinci_painting_small.mp4` |
| Final canvas | `out/portrait_davinci_detail_canvas.png` |
| Per-layer strip | `out/portrait_davinci_layers.jpg` |
| Old vs new stroke order (no robot) | `out/painterly_order_compare.jpg` |

## How it paints

`python -m vla.paint <img> "<final instruction>" --tag T --master --side 960 [--resume]`

1. **Imprimatura** (warm ochre ground, opacity 0.55).
2. **Drawing.** `stroke_plan/painterly.outline_strokes` draws Canny contours as short umber line segments, longest contour first. It is painted as its own robot pass, `T_draw_*`.
3. **Umber underpainting → colour underpainting → glaze 1 → scumble 1 → glaze 2 → scumble 2 → dark glazes.** `vla/master.STAGES` sets blur, palette size, opacity and region for each. The VLA predicts each layer from the robot's real canvas (albedo). Glazes are transparent strokes: `want = (target - (1-op)*canvas)/op`.
4. **Detail pass.** The VLA flags pixels that are still wrong, and they are repainted.

### Fixed 2026-11-20: "laser-jet printer" look

`fill_region` emits top-to-bottom boustrophedon rows, one colour at a time, and the robot executed that raw order. Now `stroke_plan/painterly.painterly_order` reorders every stage and detail plan:
- big brushes before small;
- then patches, walked nearest-neighbour from the focal point (the face);
- then one colour per patch, strokes shuffled and stroke direction randomised.

Different colours in one plan are confined to disjoint regions, so the final result does not change, only the build-up. Plan order is preserved by `sim/paint_4k` (consecutive chunks, composited in order).

## Models

| Checkpoint | Notes |
|---|---|
| `out/vla_policy_master2.pt` | Current; the default in `run_master` |
| `out/vla_policy_master.pt` | Old; inverts the umber layer on unseen images |
| `out/vla_policy_human.pt` | Human-stage policy, used by `--human` |

- **The master2 fix.** The policy had memorised the image embeddings of the 1,200 training photos. `vla/train_master.py` now shuffles half the image embeddings across the batch and adds noise.
- **master2 results.** Eval: `python -m vla.eval_master out/frontend/db7644e574.png --ckpt out/vla_policy_master2.pt`. Layer 0→1 L1 is 6.7 vs 124.8 for no change; the old checkpoint scored 119. Every other layer is also well below no change.
- **Training data.** 97 human painting stage sequences, from Wikimedia, YouTube CC-BY and 44 CC old-master/glazing videos in `out/human_videos/master/`. Licences were checked with yt-dlp. 13 of the new videos were never stage-extracted; `python -m vla.human_process` skips the ones already done.
- **Retrain.** `python -m vla.train_master --steps 5000 --init out/vla_policy_master.pt --out out/vla_policy_master2.pt` takes ~10 min on the RTX 5060 and saves every 1,000 steps.

## Memory: the main operational problem

The PC has 15.3 GB RAM and usually only 1–5 GB free. Claude Code kills its background jobs under memory pressure, even tiny file watchers. Workarounds:
- Run long paints in **the user's own PowerShell terminal**. Use `$env:PAINT_WORKERS="4"`; `set X=Y` does nothing in PowerShell.
- Or start Claude Code with `CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1`.
- Interrupted master runs: re-run with `--resume`, which skips layers whose `T_s{k}_paint_state.npz` exists. Interrupted human runs: `python -m vla.resume_human <tag>`.
- Close Firefox/Brave/qBittorrent first; that frees about 6 GB.

## Known weaknesses / next steps

1. **Striped imprimatura.** Overlapping rows at opacity 0.55 double up. Use a wider brush with row pitch ≥ width for that layer, or opacity 1 with a lighter colour.
2. **Later layers do little.** Scumbles and dark glazes touch only 0–2% of the canvas, and the detail pass does most of the late work (46.8k strokes). Lower the `region_mask` threshold, or make the stage targets differ more.
3. **Not in the frontend.** `app.py` exposes human mode (checkbox) but not `--master`. Add a "Da Vinci" option that calls `run_master`, plus resume support.
4. **Video size.** The final video is 131 MB. Compress it for sharing: `-vf scale=-2:540 -crf 31` gives ~17 MB.
5. The 13 unprocessed master videos are optional extra training data.

## Rules (from the user)

- Use CC-licensed videos only (verify with yt-dlp metadata).
- The Gemini key lives in the env var only; never commit it.
- Never send the user's email to external services.
- No "advisor" tool exists in Claude Code sessions.
- The user wants results fast, with short explanations. Don't restart a job Claude Code killed for memory without the user asking.
