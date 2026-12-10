# EASplatting

Evolving post-hoc pruning thresholds for pretrained 3D Gaussian Splatting scenes
(EA class project, Eli Arbogast + Areeb). A genome of thresholds → keep-mask over
Gaussians → render with gsplat → compare to unpruned renders → fitness. No retraining.

**Current phase: the EA is built and evaluated** on four Mip-NeRF 360 scenes (4-gene and weighted-feature genomes, leave-one-scene-out; results in
`figures/README.md`). Main setting: search floors 41 / 36, pass at 40 / 35 on views the search never saw (test, and all unseen). New scenes confirmed it only in part; seven-scene leave-one-scene-out did not meet its criteria (its follow-ups left little of the leads); fine-tuning (one seed) recovers 30 % kept to near unpruned PSNR, with little GA edge over the sweep; fine-tuning inside the fitness did not pass its pilot at 30 % or 20 % kept. Next: generalization to unseen views, bonsai and room worst views (see `docs/EA_PLAN.md`). The local gsplat bring-up is done and verified on Eli's
machine (record: `docs/archive/bring_up/README.md`).

Start at `README.md` (status, quickstart, layout, doc map). `docs/EA_PLAN.md`: status, decisions, next steps, open
questions, compute budget, how to measure fitness. `docs/RUNNING.md`: how to run, check and measure things, and
the `gpu-run` recipe for GPU jobs from Claude Code (section 8) and every EA tool with its options (section 9). `docs/BACKGROUND.md`: long reference (metrics, fitness options, baselines, pitfalls).

## Layout
Code lives in the `easplatting/` package; run tools as `python -m easplatting.<folder>.<name>` from the repo root.
Put a new module in the folder that matches its job, and keep the README layout in step.

`easplatting/scene/` loading, rendering, measuring
- `gs_loader.py` load/activate/prune/save scenes (Inria PLY, gsplat `.pt`)
- `cameras.py` COLMAP / Inria `cameras.json` / Blender -> `Cameras` (world->camera, OpenCV)
- `render.py` gsplat wrapper, baseline caching, per-Gaussian contributions, FPS
- `metrics.py` the ONLY PSNR/SSIM/LPIPS implementation
- `evaluate.py` end-to-end check: scene + cameras -> renders -> metrics -> `report.json`
- `export_gsplat_cameras.py` cameras in gsplat-trainer's normalized frame

`easplatting/pruning/` genome -> mask -> fitness
- `thresholds.py` the genes as threshold -> keep-mask logic (`gene_stats`, `slider_bounds`, `keep_mask`)
- `genome.py` genome in [0,1]^3 or ^4 -> thresholds, with "off" zones; 4th gene = importance percentile
- `fitness.py` `Individual`, feasibility-first `make_fitness_function` (thresholds) and `make_mask_fitness` (any mask)
- `scores.py` gradient-based importance scores: `learned` gates (broken: gradients below Adam's eps, kept to reproduce old runs),
  `learned2` (the same with the loss rescaled), `fisher` (weak). The other scores (`sum`/`max`/`density`/`lg`) come from
  `experiment.importance_scores`, cached in `results/cache/`

`easplatting/search/` plain functions returning arrays over time; no scene or GPU code
- `ea.py` `evolutionary_algorithm`: mutation + tournament selection, elitism; optional crossover and self-adaptive or decaying step
  size, off by default; keep its comments short
- `cmaes.py`, `nsga2.py` (+ hypervolume helpers), `map_elites.py`

`easplatting/runs/` command line tools
- `experiment.py` 4-gene genome: GA / random / CMA-ES / 1-D sweeps on one scene, JSONL per evaluation, summary with held-out test PSNR;
  `--fit-scale 1 --score-scale 1` is the full-res protocol
- `weighted.py` weights over 10 per-Gaussian feature ranks + one cutoff, full-res protocol, GA variants by name (`GA_VARIANTS`); main runs pass
  `--tau 41 --worst-tau 36` (defaults are 40 / 35); `--drop <features>` and `--view-select coverage` change the genome and the fitness views (own folder suffix)
- `loso.py` leave-one-scene-out transfer of the weighted genome (`--all-scenes`: six of seven; methods `mean` / `mean_seed` = averaged GA genomes, all seeds / one seed per scene)
- `finetune.py` fine-tunes pruned scenes against the train photos, written to `figures/finetune/`
- `finetune_pilot.py` pilot for fine-tuning inside the fitness (does a short fine-tune rank masks like a long one?), written to `figures/finetune_pilot/`
- `worst_views.py` per-test-view PSNR of finished weighted genomes, against the unpruned render and the photo, with image strips
- `front.py` NSGA-II / MAP-Elites / random / sweeps on the size-quality plane
- `rescore.py` re-scores finished runs' best genomes at full resolution, no new search
- `unseen_views.py` finished genomes on every camera view (test + unused train), written to `figures/unseen_views/`; `--loso`, `--averages`, `--equal` (own genomes at borrowed sizes)
- `photo_eval.py` PSNR / SSIM / LPIPS against the photos, size and FPS on test views, written to `figures/photo_eval/`

`easplatting/viz/` outputs
- `plot_run.py` standard PNG per run + `compare.png`; `experiment.py` calls `publish()` so its runs land in `figures/`
- `plot_front.py` draws `front.png`
- `plot_earn.py` weighted-genome search curves and the leave-one-scene-out and fine-tuning plots, into `figures/showcase/`
- `strip.py` render strip per run (GPU): `renders.jpg` + lossless full-res `images/`, published to `figures/`
- `orbit.py` presentation video (orbit or flythrough): unpruned | best genome | removed only, with an info overlay
- `prune_video.py` videos of the scene being pruned as the camera arcs (cutoff sweep, overshoot, GA generations), fades instead of pops; shot list in `docs/RENDERS.md`
- `explain.py` visuals of what each step does (pipeline overview, search animation, camera map, leave-one-scene-out and fine-tuning GIFs; GPU: score colouring, cutoff, fitness-view and orbit GIFs), into `figures/showcase/explain/`
- `showcase.py` presentation figures into `figures/showcase/` (stills, steps + wipe page, evolution GIF, method race, half-res failure, cross-scene table, per-view bars, `.ply` export)
- `viewer.py` interactive viser viewer for threshold pruning

Elsewhere
- `scripts/setup/` `setup_local.sh`, `get_data.sh`, `train_gsplat.sh`; `check_env.py` (machine report; ask for its output when
  debugging someone's setup; `--smoke-only` pre-warms gsplat, `--prefetch-weights` fetches LPIPS weights); `download.py` (replaces
  wget/curl/unzip; also range-extracts from remote zips); `measure.py` (`cost` feeds EA_PLAN's budget, `metrics` its fitness assessment)
- `scripts/runs/` `run_main_plan.sh` (the 40 / 35 study), `run_view_checks.sh` (64 fitness views and a floor margin), `run_overnight.sh` (the main 41 / 36 study), `run_loso.sh` (resumable batches), `summarize_weighted.py` (tables, p values), `analyze_overnight.py` (the GA vs CMA-ES plan),
  `run_final_checks.sh` (unseen views, no-`sum`, coverage views, photo metrics), `run_new_scenes.sh` (kitchen, room, stump), `run_earn.sh` (seven-scene leave-one-scene-out and fine-tuning), `run_followups.sh` (equal-size comparison, per-seed averaged genomes), `run_finetune_more.sh` (fine-tuning on five more scenes), `run_finetune_pilot.sh` (queued behind it), `run_after_earn.sh` (its figures and the counter videos, queued behind it), `run_visuals.sh` (the rendered explainer visuals, queued behind that), `run_prune_videos.sh` (presentation pruning videos, `preview` then `final`), `summarize_earn.py` (their tables and criteria), `summarize_final.py` (their tables)
- `figures/` TRACKED: `README.md` holds the current results (tables, findings, presentation notes; update it after each new run; plans stay in
  `docs/EA_PLAN.md`), `compare.png`, `runs/<run>/` (plots.png, renders.jpg, summary.json; full-res `images/` only with `--publish-images`, ~17 MB/run),
  `weighted/` (`<scene>_t41_w36` = main), `weighted_checks/`, `weighted_tune/`, `single_sweeps/` and `loso/` (summary.json, copied from `results/`), `unseen_views/` and `photo_eval/` (written by their tools), `runs_halfres/` (history, own README). Commit it with every run.
- `tests/` CPU tests with a fake gsplat (`tests/fake_gsplat`)
- `docs/archive/` history only (bring-up results, VACC notes, first EA test, early plan questions; index in its README); don't update it, but
  move retired material there (with a line in its README) instead of deleting it. Paths and commands in it are as they were then.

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
- Docs: after a new run update `figures/README.md`; after a decision or a finished step update `docs/EA_PLAN.md` (status, next steps); keep the
  README layout and this file's layout in sync with new modules. Keep docs brief: state each result once (tables in `figures/README.md`), point to it elsewhere.
- GPU runs from Claude Code: plain sandboxed commands cannot see the GPU; use `/usr/local/bin/gpu-run` exactly as in
  `docs/RUNNING.md` section 8 (one plain command: no `cd &&`, no pipe).
- Real rendering needs Linux + NVIDIA. Cloud sessions can't run gsplat: say so rather than
  claiming GPU results.
- `data/`, `pretrained/`, `results/`, `ext/`, `.torch_extensions/` are git-ignored; never
  commit datasets, scenes or renders (the result plots in `figures/` are the exception).
