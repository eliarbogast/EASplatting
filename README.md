# EASplatting

Evolutionary search over post-hoc pruning thresholds for pretrained
[3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) scenes:
fewer Gaussians and faster rendering with minimal quality loss, no retraining. Rendering uses
[gsplat](https://github.com/nerfstudio-project/gsplat) 1.5.3; evaluation follows the
[NerfBaselines](https://nerfbaselines.github.io/mipnerf360) Mip-NeRF 360 protocol.
(EA class project: Eli + Areeb.)

## Status (2026-11-30)

- **Built:** data -> splat -> render -> metrics (matches NerfBaselines and gsplat's own eval), an interactive viewer, and the EA with two genomes:
  - **4 genes** (opacity, max scale, max anisotropy, importance percentile), searched by GA, random, CMA-ES, NSGA-II, MAP-Elites and 1-D sweeps on bonsai, counter, garden and bicycle.
  - **Weighted features** (weights over 10 per-Gaussian feature ranks + one cutoff), with leave-one-scene-out transfer.
- **Main result so far (4 genes)** (full-res fitness and scores, mean PSNR >= 40 dB and worst view >= 35 dB vs the unpruned render, % of Gaussians kept by CMA-ES):
  bonsai 52.1, counter 44.1, garden 57.8, bicycle 55.7, against 64-73% for the best opacity-only threshold (10 seeds, all floors hold). The importance gene is the big win.
- **Search:** on the 4-gene space GA beats random search, but CMA-ES and a refined 1-D importance sweep match or beat it (one basin).
- **Weighted features (full res, 2026-11-30):** beats the 1-D sweep on all four scenes. % kept by CMA-ES / GA vs the sweep: bonsai 39.6 / 43.1 vs 52.0,
  counter 37.1 / 40.6 vs 44.0, garden 50.9 / 52.9 vs 57.1, bicycle 51.3 / 53.2 vs 55.6 (10 seeds). CMA-ES < GA < random everywhere.
  Caveat: on bonsai and garden the evolved genomes miss the worst-view floor on test views. With a 41 / 36 dB margin CMA-ES holds both on test views on counter, bicycle and 2 of 3 garden seeds, keeping 4.6-6.8 points fewer than the sweep (3 seeds); bonsai still fails on one view.
- **Transfer:** weights evolved on three scenes, with only the cutoff re-fit on the fourth, beat that scene's own sweep in 6 of 8 cases (3 seeds).
- **Lesson:** half-resolution fitness views and importance scores over-report quality on the outdoor scenes; use full res.
- **Next:** close the held-out worst-view gap, then an FPS-aware objective, fine-tuned finals and talk visuals.

Plan and open questions: [`docs/EA_PLAN.md`](docs/EA_PLAN.md). All result tables: [`figures/README.md`](figures/README.md).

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

Tests also run in GitHub Actions on every push. Every EA tool and its options: [`docs/RUNNING.md`](docs/RUNNING.md). Datasets, checkpoints and `results/`
are local and git-ignored; `figures/` is tracked.

## Where to read what

| I want to... | Read |
|---|---|
| Run, check or measure anything; use the viewer; run GPU jobs from Claude Code | [`docs/RUNNING.md`](docs/RUNNING.md) |
| Plan, decisions, open questions, compute budget, how fitness is measured | [`docs/EA_PLAN.md`](docs/EA_PLAN.md) |
| Results, figures, presentation ideas | [`figures/README.md`](figures/README.md) |
| Background (metrics, fitness options, baselines, pitfalls) | [`docs/BACKGROUND.md`](docs/BACKGROUND.md) (long) |
| History (first GPU results, VACC notes, early plans) | [`docs/archive/`](docs/archive/README.md) |
| Module-by-module layout and conventions (also the rules for Claude Code sessions) | [`CLAUDE.md`](CLAUDE.md) |

## Layout

Run a tool from the repo root with `python -m easplatting.<folder>.<name>`.

```
easplatting/
  scene/      loading, rendering and measuring splats: gs_loader, cameras, render, metrics, evaluate, export_gsplat_cameras
  pruning/    what a genome removes and how it is scored: thresholds, genome, fitness, scores
  search/     searchers, no scene or GPU knowledge: ea, cmaes, nsga2, map_elites
  runs/       tools that run searches: experiment (4 genes), weighted, loso, front, rescore, worst_views
  viz/        figures and viewing: plot_run, plot_front, strip (render strips), orbit (video), viewer
scripts/
  setup/      setup_local.sh, get_data.sh, train_gsplat.sh, check_env.py, download.py, measure.py
  runs/       run_main_plan.sh, run_view_checks.sh, run_weighted.sh, run_loso.sh, summarize_weighted.py
tests/        CPU tests with a fake gsplat
docs/         RUNNING.md, EA_PLAN.md, BACKGROUND.md, archive/ (history only)
figures/      TRACKED results: README.md, compare.png, runs/<run>/ (full-res main results: plots.png, renders.jpg, summary.json, images/),
              runs_halfres/<run>/ (earlier half-res runs)
```

The original half-res exploration (first weighted genome, FPS) stays on the unmerged branch `explore/harder-search-2026-11-19`.
