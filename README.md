# EASplatting

Evolutionary search over post-hoc pruning thresholds for pretrained
[3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) scenes:
fewer Gaussians and faster rendering with minimal quality loss, no retraining. A genome of thresholds or feature
weights gives a keep-mask over the Gaussians; the pruned scene is rendered with
[gsplat](https://github.com/nerfstudio-project/gsplat) 1.5.3 and compared to the unpruned renders; that is the fitness.
Evaluation follows the [NerfBaselines](https://nerfbaselines.github.io/mipnerf360) Mip-NeRF 360 protocol.
(EA class project: Eli + Areeb.)

## Status

The pipeline and the EA are built and evaluated; the project is in its write-up and presentation phase.
In one line each (details, caveats and the date of each finding: [`docs/EA_PLAN.md`](docs/EA_PLAN.md), "Status"; numbers: [`figures/README.md`](figures/README.md)):

- **Main result:** a weighted-feature genome (10 per-Gaussian feature ranks + one cutoff), evolved per scene, keeps fewer Gaussians than the best
  single-score sweep on all seven Mip-NeRF 360 scenes tried, at the same quality floor (search at 41 / 36 dB mean / worst view, pass at 40 / 35 on views the search never saw).
- **Main limit:** on all unseen views the evolved genomes pass that floor much less often than the sweeps.
- **CMA-ES vs EA:** CMA-ES prunes more, the EA passes unseen views more often ([`docs/GA_VS_CMAES.md`](docs/GA_VS_CMAES.md)).
- **Follow-ups:** weights borrowed from other scenes did not beat each scene's own sweep; fine-tuning after pruning recovers most of the quality,
  and the evolved mask's edge over the sweep then mostly disappears except at heavy pruning.
- **Next:** the final presentation, then generalization to unseen views ([`docs/EA_PLAN.md`](docs/EA_PLAN.md), "Next steps").

## Quickstart (Linux + NVIDIA GPU)

```bash
bash scripts/setup/setup_local.sh && conda activate gsprune  # also handles RTX 50xx (Blackwell)
bash scripts/setup/get_data.sh                           # bonsai + checkpoint + Tanks&Temples (~4 GB)
python scripts/setup/check_env.py --smoke                # does this machine work? (paste the output if not)
python -m pytest -q tests                                # CPU tests with a fake renderer
python -m easplatting.viz.viewer --scene pretrained/nb/gaussian-splatting/mipnerf360/bonsai/point_cloud.ply \
    --cameras data/360_v2/bonsai --images images_2       # then open http://localhost:8080
python -m easplatting.runs.experiment --scene bonsai --genes 4 --seeds 3   # GA vs random vs sweeps, a minute or two; publishes into figures/
```

Tests also run in GitHub Actions on every push. Datasets, checkpoints and `results/` are local and git-ignored; `figures/` is tracked.

## Where to read what

Each fact lives in one doc; the others point to it.

| I want to... | Read |
|---|---|
| Know where the project stands, what was decided and why, what comes next | [`docs/EA_PLAN.md`](docs/EA_PLAN.md) |
| See the results (every table, figure and presentation note) | [`figures/README.md`](figures/README.md) |
| Set up, run, check or measure anything; every tool and batch script with its options; GPU jobs from Claude Code | [`docs/RUNNING.md`](docs/RUNNING.md) |
| Understand how the EA and CMA-ES work and how they compare | [`docs/GA_VS_CMAES.md`](docs/GA_VS_CMAES.md) |
| Render the presentation videos of a scene being pruned | [`docs/RENDERS.md`](docs/RENDERS.md) |
| Read a one-page explainer of the method and claims (results as of 2026-12-02) | [`docs/explainer.html`](docs/explainer.html) |
| Look up background: file formats, cameras, metrics, fitness options, baselines, related work, pitfalls | [`docs/BACKGROUND.md`](docs/BACKGROUND.md) (long; written before the EA) |
| Read the pre-run analysis plans, old plans and bring-up records | [`docs/archive/`](docs/archive/README.md) (history only) |
| Know the code conventions and the rules for Claude Code sessions | [`CLAUDE.md`](CLAUDE.md) |

## Layout

Code lives in the `easplatting/` package; run a tool from the repo root with `python -m easplatting.<folder>.<name>`.
`scene/` knows nothing of the EA, `search/` knows nothing of scenes (it only borrows `Individual` from `pruning/fitness.py`),
`pruning/` joins the two, and `runs/` and `viz/` are the entry points that use all of them.
A new module goes in the folder that matches its job, with a line here.

### `easplatting/scene/`: loading, rendering, measuring

| Module | Job |
|---|---|
| `gs_loader.py` | load, activate, prune and save scenes (Inria PLY, gsplat `.pt`) |
| `cameras.py` | COLMAP / Inria `cameras.json` / Blender -> `Cameras` (world->camera, OpenCV); frustum check |
| `render.py` | gsplat wrapper, baseline caching, per-Gaussian contributions, FPS |
| `metrics.py` | the only PSNR / SSIM / LPIPS implementation |
| `evaluate.py` | end-to-end check: scene + cameras -> renders -> metrics -> `report.json` |
| `export_gsplat_cameras.py` | cameras in gsplat-trainer's normalized frame |

### `easplatting/pruning/`: genome -> mask -> fitness

| Module | Job |
|---|---|
| `thresholds.py` | the threshold genes as keep-mask logic (`gene_stats`, `slider_bounds`, `keep_mask`) |
| `genome.py` | genome in [0,1]^3 or ^4 -> thresholds, with explicit "off" zones; 4th gene = importance percentile |
| `fitness.py` | `Individual`, feasibility-first `make_fitness_function` (thresholds) and `make_mask_fitness` (any mask) |
| `scores.py` | gradient-based importance scores: `learned` (broken, kept to reproduce old runs), `learned2` (repaired), `fisher` (weak). The other scores (`sum`, `max`, `density`, `lg`) come from `runs/experiment.importance_scores`; all are cached in `results/cache/` |

### `easplatting/search/`: searchers (plain functions returning arrays over time; no scene or GPU code)

| Module | Job |
|---|---|
| `ea.py` | `evolutionary_algorithm`: mutation + tournament selection, elitism; crossover and self-adaptive or decaying step size optional, off by default |
| `cmaes.py` | CMA-ES |
| `nsga2.py` | NSGA-II and hypervolume helpers |
| `map_elites.py` | MAP-Elites |

### `easplatting/runs/`: command line tools (options: [`docs/RUNNING.md`](docs/RUNNING.md) section 9)

| Module | Job |
|---|---|
| `experiment.py` | 4-gene genome on one scene: EA / random / CMA-ES / 1-D sweeps, JSONL per evaluation, held-out test PSNR |
| `weighted.py` | weighted-feature genome on one scene (the main study); EA variants by name (`GA_VARIANTS`) |
| `front.py` | NSGA-II / MAP-Elites / random / sweeps on the size-quality plane |
| `loso.py` | leave-one-scene-out transfer of the weighted genome |
| `rescore.py` | re-score finished runs' best genomes at full resolution, no new search |
| `unseen_views.py` | finished genomes on every camera view (test + unused train) -> `figures/unseen_views/` |
| `worst_views.py` | per-test-view PSNR of finished genomes, against the unpruned render and the photo, with image strips |
| `photo_eval.py` | PSNR / SSIM / LPIPS against the photos, size and FPS on test views -> `figures/photo_eval/` |
| `finetune.py` | fine-tune pruned scenes against the train photos -> `figures/finetune/` |
| `finetune_pilot.py` | does a short fine-tune rank masks like a long one? -> `figures/finetune_pilot/` |

### `easplatting/viz/`: figures, videos, viewer

| Module | Job |
|---|---|
| `plot_run.py` | standard PNG per run + `figures/compare.png` (`experiment.py` calls its `publish()`) |
| `plot_front.py` | `front.png` for a `front.py` run |
| `plot_earn.py` | weighted-genome search curves, leave-one-scene-out and fine-tuning plots -> `figures/showcase/` |
| `strip.py` | render strip per run (GPU): `renders.jpg` + full-res `images/` |
| `showcase.py` | presentation stills, steps + wipe page, evolution GIF, method race, cross-scene table, per-view bars, `.ply` export -> `figures/showcase/` |
| `explain.py` | visuals of what each step does (pipeline, search, cameras; GPU: score colouring, cutoff, fitness views) -> `figures/showcase/explain/` |
| `orbit.py` | presentation video: unpruned \| best genome \| removed only, orbit or flythrough |
| `prune_video.py` | videos of the scene being pruned as the camera arcs ([`docs/RENDERS.md`](docs/RENDERS.md)) |
| `viewer.py` | interactive viser viewer for threshold pruning |

### Everything else

```
scripts/setup/   setup_local.sh, get_data.sh, train_gsplat.sh; check_env.py (machine report), download.py (replaces wget/curl/unzip),
                 measure.py (cost and metric measurements behind docs/EA_PLAN.md)
scripts/runs/    one batch script per study (run_*.sh, resumable) and the scripts that turn their results into tables
                 (summarize_*.py, analyze_overnight.py); which is which: docs/RUNNING.md section 10
tests/           CPU tests with a fake gsplat (tests/fake_gsplat); run in GitHub Actions (.github/workflows/tests.yml)
docs/            the docs in the table above; archive/ holds history only
figures/         TRACKED results: README.md (all tables), compare.png, runs/ and runs_halfres/ (4-gene), weighted/ (main study,
                 <scene>_t41_w36), weighted_checks/, weighted_tune/, single_sweeps/, loso/, unseen_views/, photo_eval/,
                 finetune/, finetune_pilot/, showcase/ (presentation material)
data/ pretrained/ results/ ext/ .torch_extensions/   local and git-ignored (datasets, checkpoints, run logs, gsplat source, build cache)
```

The original half-res exploration (first weighted genome, FPS) stays on the unmerged branch `explore/harder-search-2026-11-19`.
