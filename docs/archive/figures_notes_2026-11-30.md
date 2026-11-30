# Figure notes and presentation kit, as of 2026-11-30 before the cleanup

## What the pruned scenes look like: `runs/<run>/renders.jpg` and `runs/<run>/images/`
`python -m easplatting.viz.strip` (written automatically after each run; GPU). **`renders.jpg`** is the overview: columns unpruned | best GA genome |
best importance-sweep genome | best opacity-sweep genome; two held-out test views (the GA genome's **worst** view and the **median** one), each with
three rows: the renders, an error map (black = identical), and a zoom (shown 4x larger) of the window where the GA genome's error is highest (yellow box, same
window in every column). The overview is a downscaled JPEG.

**`images/`** holds every picture of that overview on its own, lossless and at full resolution (8-bit PNG, not resized), with a descriptive name
`<worst|median>_view_<test image>__<method>__<kept>pct_kept__<psnr>dB[__error|__zoom4x].png` (`zoom4x` = the yellow-box window at native pixels, i.e. 1/4 of the image's width and height), and an `images/README.md` index (captions + thumbnails,
renders on GitHub) with `index.json` (the same, machine readable, incl. the zoom box). Full-resolution images are ~17 MB per run, so they always
exist in `results/<run>/images/` but are committed only when asked for (`--publish-images`, or `python -m easplatting.viz.plot_run results/<run> --images`).
**Committed now:** the four robust-setting runs (`*_4g_v32_w35`). Regenerate any run's images without rerunning the search: `python -m easplatting.viz.strip results/<run>`.

Example (`runs_halfres/garden_4g_v32_w35/`): see the strip. Earlier mean-only example (`garden_4g`): at 20.7 dB the importance/GA renders look the same as the
reference at full size, but the zoom shows broken, dithered detail along the roof edge and foliage where the opacity render (40.4 dB, 65.6% kept)
stays clean: the 21-30 dB tail is real, local damage in distant, low-importance regions.

## How to read `runs/<run>/plots.png`
A best feasible % kept vs evaluations (GA/random per seed, sweeps dashed) | B every evaluation in the (% kept, mean PSNR) plane, constraint dashed |
C best genome per run | D the same genomes re-measured: fitness views, all train views, test views, worst test view (dashed lines: mean constraint,
worst-view floor). Colors: GA blue, random orange, importance sweep aqua, other sweeps gray. Run names: `<scene>_<genes>g[_v<views>][_w<floor>]`.

## How to read `runs_halfres/<scene>_front_*/front.png`
A size-quality fronts on the fitness views, every seed (higher and further left wins) | B hypervolume of the front found so far vs evaluations |
C the best front of each method re-measured on the held-out test views | D the MAP-Elites archive (best quality per cell of kept % and importance share).
Colors: NSGA-II blue, MAP-Elites aqua, random orange, sweeps gray.

## Presentation kit
- **Story:** (1) prune pretrained 3DGS scenes with an evolved threshold genome, no retraining; (2) thresholds on opacity/scale/anisotropy
  barely beat a 1-D sweep (negative result); (3) an importance gene cuts the count by another ~25 points; (4) the mean-PSNR constraint hides
  badly damaged views, so we constrain the worst view too; (5) honest numbers: 51-66% kept at 40 dB mean / 35 dB worst; (6) negative result on the
  algorithm: the GA beats random search but not CMA-ES or a refined importance sweep (one basin), and the Pareto-front searchers (NSGA-II, MAP-Elites)
  do not beat the sweep's own front; (7) a search space the sweep cannot cover (weights over 10 per-Gaussian features): CMA-ES 37-51 % kept,
  4-12 points under the sweep on all four scenes, GA 2-9; (8) the weights transfer to an unseen scene once the cutoff is re-fit (6 of 8 cases);
  (9) limit: on bonsai and garden the evolved genomes miss the worst-view floor on new viewpoints.
- **Slide-ready now:** `compare.png` (one-slide summary), any `runs/*/plots.png` (method detail), `runs/*/renders.jpg` and `images/` (what it looks like; the robust-setting
  strip per scene is the natural hero image), the tables above (note the comparability caveats).
- **Worth making (not done), best first:**
  (Items 1 and 2: done for bonsai on 2026-11-30, `python -m easplatting.viz.orbit --run results/weighted/bonsai [--path flythrough]` writes
  `orbit.mp4` / `flythrough.mp4` into the run folder; videos are not committed. The video shows the single smallest genome (38.2 % kept), not the seed mean; this genome visibly damages bonsai test view `DSCF5661`, see table D.)
  1. Side-by-side orbit video, unpruned vs best genome on the same camera path, with a "kept 48%, 40.0 dB" overlay (needs GPU; build on bonsai / counter first, add garden / bicycle once settled).
  2. "What got removed": removed-only render and error x5 next to the final render, plus a top-down kept/removed plot (the `viewer.py` modes already render these).
  3. Wipe slider or steps 100 -> 70 -> 50 -> 40 % kept; threshold-sweep GIF (opacity 0 -> 0.2).
  4. Evolution animation: best mask at generations 0, 5, 10, ... of one run (needs per-generation best genomes; check the logs, else re-run).
  5. Method race (random / GA / CMA-ES / sweep) with the final render under each; the 10-seed data supports it.
  6. Half-res vs full-res failure: one view that passes at half res and shows a hole or floater at full res.
  7. Cross-scene summary table with thumbnails, kept %, mean / worst PSNR, FPS.
  8. Hosted web splat viewer (e.g. SuperSplat) on exported pruned `.ply`, plus the file-size saving as a number.
  9. Importance and opacity histograms with the evolved cutoffs; per-view PSNR bars (tail damage).
  Label every figure with resolution and floors. Flow: problem (scene size) -> side-by-side video -> method -> evolution -> race and table -> half-res lesson -> limits.
