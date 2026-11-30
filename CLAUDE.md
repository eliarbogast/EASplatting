# EASplatting

Evolving post-hoc pruning thresholds for pretrained 3D Gaussian Splatting scenes
(EA class project, Eli Arbogast + Areeb). A genome of thresholds → keep-mask over
Gaussians → render with gsplat → compare to unpruned renders → fitness. No retraining.

**Current phase: the EA is built and being evaluated** (genome -> fitness -> GA / random / CMA-ES / NSGA-II / MAP-Elites / sweeps, four
Mip-NeRF 360 scenes; results in `figures/README.md`). Next: a search space a 1-D sweep cannot cover (see `docs/EA_PLAN.md`). The local gsplat
bring-up is done and verified on Eli's machine (record: `docs/archive/bring_up/README.md`).

Start at `README.md` (status, quickstart, layout, doc map). `docs/EA_PLAN.md`: status, decisions, next steps, open
questions, compute budget, how to measure fitness. `docs/RUNNING.md`: how to run, check and measure things, and
the `gpu-run` recipe for GPU jobs from Claude Code (section 8) and every EA tool with its options (section 9). `docs/BACKGROUND.md`: long reference (metrics, fitness options, baselines, pitfalls).

## Layout
Code lives in the `easplatting/` package; run tools as `python -m easplatting.<name>` from the repo root.
- `easplatting/gs_loader.py` load/activate/prune/save scenes (Inria PLY, gsplat `.pt`)
- `easplatting/cameras.py` COLMAP / Inria `cameras.json` / Blender -> `Cameras` (world->camera, OpenCV)
- `easplatting/render.py` gsplat wrapper, baseline caching, per-Gaussian contributions, FPS
- `easplatting/metrics.py` the ONLY PSNR/SSIM/LPIPS implementation
- `easplatting/thresholds.py` the genes as threshold -> keep-mask logic (`gene_stats`, `slider_bounds`,
  `keep_mask`); the genome decoder reuses it
- `easplatting/genome.py` (genome in [0,1]^3 or ^4 -> thresholds, with "off" zones; 4th gene = importance percentile),
  `fitness.py` (`Individual`, feasibility-first `make_fitness_function`), `ea.py` (`evolutionary_algorithm`: mutation +
  tournament selection, elitism; optional crossover and self-adaptive or decaying step size, off by default; keep its comments short), `experiment.py` (`python -m easplatting.experiment`:
  GA / random / CMA-ES / 1-D sweeps on one scene, JSONL log per evaluation, summary with held-out test PSNR)
- `easplatting/scores.py` the gradient-based importance scores (`learned` gates, `fisher`; both currently weak; `learned2` is the gate learner with the gradient-scale fix). The 4th gene's other scores (`sum`/`max`/
  `density`/`lg`) come from `experiment.importance_scores` via `render.gaussian_contributions` / `per_view_contributions`, cached in `results/cache/`
- `easplatting/weighted.py` (`python -m easplatting.weighted`: genome = weights over 10 per-Gaussian feature ranks + one cutoff, full-res protocol, GA variants
  by name), `loso.py` (`python -m easplatting.loso`: leave-one-scene-out transfer); `scripts/run_weighted.sh`, `run_loso.sh`, `summarize_weighted.py`
- `easplatting/nsga2.py` (NSGA-II + hypervolume helpers), `map_elites.py`, `cmaes.py`: the other searchers, same style and interface
  idea as `ea.py` (plain functions returning arrays over time). `front.py` (`python -m easplatting.front`) runs NSGA-II / MAP-Elites /
  random / sweeps on the size-quality plane and `plot_front.py` draws `front.png`
- `easplatting/plot_run.py` standard PNG per run + `compare.png`; `experiment.py` calls `publish()` so every run lands in `figures/`
- `easplatting/strip.py` render strip per run (unpruned vs best genomes, error maps, 4x zoom of the worst spot; GPU), `renders.jpg` + lossless full-res `images/` (always in `results/<run>/`), published to `figures/`
- `easplatting/evaluate.py` end-to-end check: scene + cameras -> renders -> metrics -> `report.json`
- `easplatting/rescore.py` re-scores finished runs' best genomes at full resolution (`python -m easplatting.rescore --runs <run> ...`), no new search; `experiment.py --fit-scale 1` evolves on full-res fitness views (`--score-scale 1` also computes importance scores at full res)
- `easplatting/orbit.py` presentation video (orbit or flythrough): unpruned | best genome | removed only, with an info overlay
- `easplatting/viewer.py` interactive viser viewer for threshold pruning
- `easplatting/export_gsplat_cameras.py` cameras in gsplat-trainer's normalized frame
- `scripts/` `setup_local.sh`, `get_data.sh`,
  `train_gsplat.sh`; `check_env.py` (machine report; ask for its output when debugging someone's setup;
  `--smoke-only` pre-warms gsplat, `--prefetch-weights` fetches LPIPS weights); `download.py` (replaces
  wget/curl/unzip; also range-extracts from remote zips); `measure.py` (`cost` feeds EA_PLAN's budget,
  `metrics` feeds its fitness assessment)
- `figures/` TRACKED: `README.md` is the ONE results summary (tables, findings, presentation notes; update it after each new run, plans stay
  in `docs/EA_PLAN.md`), `compare.png`, `runs/<run>/` (plots.png, renders.jpg, summary.json; full-res `images/` only with `--publish-images`, ~17 MB/run). Commit it with every run.
- `tests/` CPU tests with a fake gsplat (`tests/fake_gsplat`)
- `docs/archive/` history only (bring-up results, VACC notes, first EA test, early plan questions; index in its README); don't update it, but
  move retired material there (with a line in its README) instead of deleting it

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
  README layout and this file's layout in sync with new modules.
- GPU runs from Claude Code: plain sandboxed commands cannot see the GPU; use `/usr/local/bin/gpu-run` exactly as in
  `docs/RUNNING.md` section 8 (one plain command: no `cd &&`, no pipe).
- Real rendering needs Linux + NVIDIA. Cloud sessions can't run gsplat: say so rather than
  claiming GPU results.
- `data/`, `pretrained/`, `results/`, `ext/`, `.torch_extensions/` are git-ignored; never
  commit datasets, scenes or renders (the result plots in `figures/` are the exception).
