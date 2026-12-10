# Presentation renders: the scene as it gets pruned

Tool: `easplatting/viz/prune_video.py`. Batch: `scripts/runs/run_prune_videos.sh` (pop-os, GPU). Output:
`results/showcase/prune_video/<scene>_<shot>_<layout>.mp4` and a `.jpg` of the last frame (not tracked; copy the
stills you use into `figures/showcase/`).

## Shot list

| # | Shot | Scene, layout | Length | What it shows |
|---|------|---------------|--------|---------------|
| 1 | `sweep --tint` | counter, single, 1920 wide | 10 s | Hero shot. The genome's cutoff eases from 100 % kept to its own size while the camera arcs; Gaussians turn orange as they fade out. Bar and counter show % kept. |
| 2 | `overshoot` | counter, split (unpruned \| pruned), 2 x 1280 | 21 s | Down to the genome (holds, ~40 dB), on to 10 % kept (visibly breaks), back to the genome. PSNR vs unpruned on screen. |
| 3 | `sweep` | counter, removed (pruned \| removed only), 2 x 1280 | 10 s | What goes: haze, floaters and hidden Gaussians collecting on the right while the left barely changes. |
| 4 | `evolution` | counter, single | ~2 s + 0.5 s per generation | The search: the best genome after each GA generation, crossfaded, with pass/miss and % kept. |
| 5 | `sweep --tint` | garden, single | 10 s | The hero shot on an outdoor scene. |

The genome is the median-kept GA run of the main study (`results/weighted/<scene>_t41_w36`), as in `showcase.py`. Counter
first: all ten of its GA seeds pass on every unseen view. The camera path is new, so say on the slide that the PSNR on
screen is "this frame against the unpruned render", not the test PSNR (the single layout shows the test PSNR instead).

## Why it won't flicker or stutter

| Problem | Fix (option) |
|---------|--------------|
| Gaussians popping out | Each Gaussian fades over `--fade` 0.5 s: the keep mask averaged over a moving time window, eased. Settles on the exact genome mask once the cutoff holds. |
| Jerky start and stop | Cutoff and generation counter move with smootherstep easing (zero speed at both ends); holds before and after. |
| Camera judder | Orbit arc at constant speed (`--degrees-per-second` 12) around the focus of the train cameras, at their median distance and height; no spline through keyframes. |
| Shimmer on small Gaussians | Rendered `--supersample` 2 times larger, averaged down. |
| Low frame rate, GIF banding | 60 fps H.264, `--crf` 16, yuv420p (plays in Slides, PowerPoint, browsers); `--frames` also writes lossless PNGs for editing. |
| Jumping overlay | Fixed box, monospace font, fixed-width numbers; PSNR smoothed over ~1/3 s. |

Not fixed: classic 3DGS can still pop a little when the depth order of overlapping Gaussians flips, and novel camera
positions can show floaters. Both are in the unpruned render too; tune the camera to avoid them.

## First render (2026-12-10, pop-os)

Preview about 40 s and final about 2 min for all five shots; default camera fine for counter and garden. `--tint` shows
nothing: the Gaussians the genome removes barely change the image, so their orange never shows (the `removed` layout is
the way to show what goes). Overshoot split: during the hold at the genome one novel orbit frame reads 37.9 dB against
the unpruned render, under the 40 dB floor (the open unseen-view problem; expect the question).

## Steps on pop-os

1. `conda activate gsprune`, from the repo root: `bash scripts/runs/run_prune_videos.sh preview` (960 wide, 30 fps, no
   supersampling, `_preview.mp4`). From Claude Code wrap it in `gpu-run` (`docs/RUNNING.md` section 8) with
   `PY=/home/eli/miniforge3/envs/gsprune/bin/python` in the `env` list and `/bin/bash scripts/runs/run_prune_videos.sh preview` as the command.
2. Watch the previews. If the camera clips the scene, shows floaters or the back of the capture, change the scene's
   line at the top of the script: `--radius-scale` (below 1 moves in), `--height-scale` (above 1 looks down more),
   `--start` (degrees around the orbit where it begins). If the fade reads too fast or slow, add `--fade`.
3. `bash scripts/runs/run_prune_videos.sh final`. Check `results/prune_video.log` for `!! FAILED`.
4. Optional: `--supersample 1` on one shot and compare with the final for shimmer (supersampling renders above training
   resolution, which can thin very small Gaussians; keep whichever looks better).

Other scenes: any with a finished `results/weighted/<scene>_t41_w36` run, e.g.
`python -m easplatting.viz.prune_video sweep --scene bicycle --tint`.
