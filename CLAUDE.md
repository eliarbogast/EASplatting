# EASplatting

Evolving post-hoc pruning thresholds for pretrained 3D Gaussian Splatting scenes
(EA class project, Eli Arbogast + Areeb). A genome of thresholds → keep-mask over
Gaussians → render with gsplat → compare to unpruned renders → fitness. No retraining.

**Current phase:** the EA is built and evaluated; the project is in its write-up and presentation phase.
Status, findings and next steps: `docs/EA_PLAN.md`. Results: `figures/README.md`.

## Where things are
- `README.md`: status in brief, quickstart, the doc map and the **module-by-module layout** (the one place it is kept).
- `docs/EA_PLAN.md`: status, decisions, next steps, compute budget, how fitness is measured, open questions.
- `docs/RUNNING.md`: how to run, check and measure things; the `gpu-run` recipe (section 8); every EA tool with its
  options (section 9); the batch scripts, one per study (section 10).
- `figures/README.md`: the main experiment's tables (A-M); `figures/FOLLOWUPS.md`: the follow-up studies (N-R). `figures/CAPTIONS.md`: the writeup
  figures and captions; `figures/showcase/README.md`: the presentation material; `figures/archive/`: earlier results (4-gene,
  half-res, no margin), where new 4-gene runs still publish.
- `docs/BACKGROUND.md`: long reference written before the EA (metrics, fitness options, baselines, pitfalls).
- `docs/archive/` and `figures/archive/`: history only. Don't update it; move retired material there (with a line in its README) instead of
  deleting it. Paths and commands in it are as they were then.

Code lives in the `easplatting/` package (`scene/`, `pruning/`, `search/`, `runs/`, `viz/`); run tools as
`python -m easplatting.<folder>.<name>` from the repo root. A new module goes in the folder that matches its job, with a
line in the README layout.

## Gotchas in the code
- Code defaults are the older 40 / 35 floors: main runs pass `--tau 41 --worst-tau 36`. `experiment.py`'s full-res
  protocol needs `--fit-scale 1 --score-scale 1` (its default is 8 half-res views).
- The `learned` importance score is broken (gradients below Adam's eps) and kept only to reproduce old runs; use `learned2`.
- Options that change the genome or fitness views (`--drop`, `--view-select coverage`, non-default floors) write to
  their own folder suffix; finished runs are skipped on restart.
- `figures/` is tracked: commit it with every run. Full-res `images/` only with `--publish-images` (~17 MB per run).

## Conventions that must not drift
- All Python is `black` formatted (run `black easplatting scripts tests` after edits).
- Code style for algorithm code: match `ea.py` (black formatting, 88 columns, one argument per line when wrapped, trailing commas,
  short lowercase comments for each step such as `# the assessment procedure`, short `#` comments instead of function docstrings, no new type hints). Keep implementations simple.
- Scene dicts hold RAW params: log scales, logit opacity, unnormalized quats, SH split
  `sh0 (N,1,3)` / `shN (N,K,3)`. Call `activate()` before thresholding or rendering;
  genes threshold ACTIVATED values (sigmoid opacity, exp scale).
- PLY `f_rest_*` is channel-major; never hand-roll SH reshapes — use gs_loader.
- Cameras: world→camera, OpenCV. Inria-trained / NerfBaselines-3DGS scenes are in the raw
  COLMAP frame. gsplat-`simple_trainer` scenes are in a NORMALIZED frame → use
  `export_gsplat_cameras.py`. `frustum_check` ~0% visible = frame mismatch.
- Split: name-sorted cameras, every 8th = test (llffhold 8). Evolve on train views only;
  report on test views.
- Benchmark protocol = NerfBaselines Mip-NeRF 360: official `images_4` (outdoor) /
  `images_2` (indoor), LPIPS-VGG with inputs rescaled to [-1,1]
  (`metrics.py` default `vgg`, `normalize=True`; verified against NB's published bonsai numbers).
  `--lpips-net alex` only when cross-checking gsplat's own eval; `vgg-raw` (Inria's unscaled
  convention, ~0.05 lower) only to compare with paper tables, never mixed with `vgg`.
- A gene's "off" (no pruning from it) must be exactly reachable: thresholds 0 / inf, as the viewer's
  slider ends do. `slider_bounds` stops the anisotropy slider at the 99.9th percentile, which is NOT off
  (it removes ~0.1% extreme Gaussians and caps quality at ~40 dB vs unpruned). Genome decoders need an
  explicit "off" zone.
- Same background color for baseline and pruned renders (black for real scenes).
- Pin gsplat **1.5.3** (latest release); `ext/gsplat` examples must be the same tag.

## Working here
- Tests: `python -m pytest -q tests` (CPU, no GPU needed). Keep them passing; add a test
  with the fake rasterizer for new plumbing. GitHub Actions runs them on every push (`.github/workflows/tests.yml`, installs only
  `requirements.txt` + CPU torch): any new third-party import must be added to `requirements.txt`, or CI fails with `ModuleNotFoundError`.
- Docs: state each fact once and point to it elsewhere. After a new run update `figures/README.md` (or `FOLLOWUPS.md`); after a decision or a
  finished step update `docs/EA_PLAN.md` (status, next steps); after a new module or script update the README layout and
  `docs/RUNNING.md`. An analysis plan is written in `docs/EA_PLAN.md` before its run, then moved unchanged to
  `docs/archive/analysis_plans.md`. Keep docs brief.
- GPU runs from Claude Code: plain sandboxed commands cannot see the GPU; use `/usr/local/bin/gpu-run` exactly as in
  `docs/RUNNING.md` section 8 (one plain command: no `cd &&`, no pipe).
- Real rendering needs Linux + NVIDIA. Cloud sessions can't run gsplat: say so rather than
  claiming GPU results.
- `data/`, `pretrained/`, `results/`, `ext/`, `.torch_extensions/` are git-ignored; never
  commit datasets, scenes or renders (the result plots in `figures/` are the exception).
