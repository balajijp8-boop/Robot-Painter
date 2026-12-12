# Handoff: neural_paint face detail still not good enough

**Status as of 2026-10-28: user says the result is still bad.** Three renderer-level
bugs were found and fixed this session (below), each verified with real before/after
evidence, and each was a genuine improvement in isolation — the current
`out/southpark_final_composite.png` has visible pupils where earlier versions had none.
But the user's overall judgment on the whole image is still "bad." Don't re-litigate
the three fixes below as if they didn't work — they did, narrowly. The gap is between
"pupils are technically present under zoom" and "this looks like a good painting,"
and that gap is still open.

## Where to look

- `out/southpark_final_composite.png` — current best full result (what the user judged "still bad")
- `out/_face_band_final.png` — the face crop alone, native 292x69 resolution, before compositing
- `out/_face_band_source.png` — the ground-truth crop it's trying to match
- `neural_paint/renderer.py` — differentiable stroke renderer
- `neural_paint/optimize.py` — gradient-descent optimizer (Adam) that drives it

## The three fixes made this session (all real, all verified, none sufficient alone)

1. **Edge sharpness annealing** (`renderer.py` `edge_sharpness` param, `optimize.py`
   `EDGE_SHARPNESS_START=3.0` -> `EDGE_SHARPNESS_END=25.0`, geometric schedule over
   the run). The renderer composites strokes via a sigmoid distance falloff; it was a
   fixed soft 3.0 the whole run, which blurred every stroke edge by ~1.5px regardless
   of stroke size — large relative to a 2-3px pupil. Annealing low->high keeps early
   gradients mobile and ends with crisp edges. Confirmed: outlines (hat brims, jacket
   edges) visibly sharpened between runs.

2. **Edge-weighted reconstruction loss** (`optimize.py` `compute_edge_weight()`,
   `--edge-weight`, default 6.0). Plain per-pixel MSE barely penalizes missing a 2-3px
   pupil because its share of total squared error is tiny. Added a Sobel-gradient-based
   per-pixel weight map (dilated 3x3) so high-contrast target regions pull harder on the
   loss. Confirmed via loss curves and visual snapshots that strokes started landing
   nearer eye/mouth regions.

3. **Dark-pixel-seeded initialization** (`optimize.py` `init_strokes()`,
   `--dark-seed-frac`, default 0.35). Even with edge-weighting, gradient descent from a
   uniform-random stroke position rarely discovers a 2-3px feature on its own — nothing
   routes it there. Now 35% of strokes initialize as a short dab centered on one of the
   image's darkest pixels (bottom 15th percentile luminance) instead of a random canvas
   position. This was the biggest single jump — distinct dark pupils appeared by 25% of
   training (iter 500/2000) where previous runs had none even at full convergence.

Final run numbers (face band only, 200 strokes, 2000 iters, `--length-penalty 0.0008
--edge-weight 6.0 --dark-seed-frac 0.35`): recon loss 0.152 -> 0.008.

## Why it's still not good enough (my read, not confirmed with the user)

- **No outline vocabulary.** South Park art is built from continuous black outlines
  around every shape (eye rims, eyebrows, mouth lines, hat brims). This renderer's
  strokes are short soft "dab" blobs (Bezier curves penalized for length via
  `--length-penalty`, which exists on purpose — long thin strokes don't transfer to a
  physical brush stroke, see the comment at `optimize.py:158`). Dabs can approximate an
  outline by clustering, but don't reproduce a clean continuous line. This is probably
  the single biggest remaining gap between what this pipeline produces and what the
  user is picturing ("pencil-sharp features").
- **Stroke budget is thin.** 200 strokes across 4 characters (hat + face + eyes + mouth
  + clothes each) is ~50 strokes/character for everything. Never tested with more
  strokes on the face band specifically.
- **Full-scene background is upscaled, not re-optimized.** The whole painting was
  optimized at 256x144 (`out/southpark_neural_paint.png`), then Lanczos-upscaled to
  512x288 to match the face band's native resolution for compositing
  (`southpark_final_composite.png` build script, inline in recent turns — not yet
  saved as its own file/script). That upscale is naive interpolation, not real detail —
  the background (trees, snow) reads soft/out-of-focus next to the sharper face band.
  Re-running the full scene at higher native resolution was costed out as impractical
  this session (~4x pixels x more strokes would run into hours on this GPU — RTX 5060
  Laptop, 8GB VRAM) but wasn't actually attempted at a moderate middle ground (e.g.
  384x216).
- Possible the dark-seed/edge-weight combination is still under-tuned (percentile,
  strength, jitter radius were picked once and not swept).

## Not yet tried

- A loss term or stroke type that explicitly rewards continuous line tracing (outline
  strokes) rather than only dabs — e.g. lowering `--length-penalty` specifically for
  small/dark-seeded strokes, or a second stroke population with a different
  length-penalty regime.
- Increasing `--strokes` for the face band well beyond 200.
- Re-optimizing the full scene background at a resolution between 256x144 and 512x288
  instead of upscaling it.
- A fixed random seed in `optimize.py` so A/B parameter comparisons aren't confounded
  by random init (every comparison this session used a different random init, which
  makes small deltas hard to trust).
- Actually asking the user what "still bad" means concretely — the specific complaint
  this turn ("image is still bad") has no attached detail. Past complaints were "no
  deyail" and "too bad eyes and very out of focu" (both addressed above); whether
  the remaining complaint is about outlines, the background blur, overall painterly
  style vs. flat-cartoon style, or something else is unconfirmed.

## Physical pipeline — untouched, still pending

Nothing in this session's work has been converted to a stroke plan or run on the
MuJoCo sim. `neural_paint.to_stroke_plan` + `sim.paint_canvas` is the documented path
(see README) once the visual result is actually approved. A tool call to run
`sim.paint_canvas` was rejected once earlier in this project's history — get explicit
go-ahead before attempting it again.
