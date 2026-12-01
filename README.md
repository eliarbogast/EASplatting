# EASplatting

Evolutionary search over post-hoc pruning thresholds for pretrained
[3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) scenes:
fewer Gaussians and faster rendering with minimal quality loss, no retraining. Rendering uses
[gsplat](https://github.com/nerfstudio-project/gsplat) 1.5.3; evaluation follows the
[NerfBaselines](https://nerfbaselines.github.io/mipnerf360) Mip-NeRF 360 protocol.
(EA class project: Eli + Areeb.)

## Status (2026-11-30)

- **Built:** data -> splat -> render -> metrics (matches NerfBaselines and gsplat), a viewer, and the EA with two genomes: **4 genes** (opacity, scale, anisotropy,
  importance percentile) and **weighted features** (weights over 10 per-Gaussian feature ranks + one cutoff), on bonsai, counter, garden and bicycle.
- **Weighted features beat every single-score sweep.** At 40 dB mean / 35 dB worst on fitness views (10 seeds) CMA-ES keeps 37-51 % of Gaussians vs 44-57 % for the
  best single score, and the GA sits between. With a 41 / 36 margin both also beat it while holding 40 / 35 on test views on counter and bicycle (CMA-ES by 4.3-6.6
  points, the GA by 1.6-3.3) and in about half of garden seeds.
- **GA vs CMA-ES:** CMA-ES keeps 2.4-3.3 points fewer, and still about 2.4 with four times the budget ([`docs/GA_VS_CMAES.md`](docs/GA_VS_CMAES.md)).
- **4 genes:** the importance gene is the big win, but CMA-ES only ties the sweep and the GA loses to both.
- **Transfer:** weights evolved on three scenes, cutoff re-fit on the fourth, beat its own sweep in 6 of 8 cases (3 seeds).
- **Limit:** one bonsai test view is visibly damaged, by the evolved genomes and by the `sum` score alone, with or without the margin.
- **Next:** decide whether 41 / 36 becomes the main setting (not adopted yet), fix the bonsai view, firm up transfer.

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
| How the GA and CMA-ES work, and how they compare so far | [`docs/GA_VS_CMAES.md`](docs/GA_VS_CMAES.md) |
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
  runs/       run_main_plan.sh, run_view_checks.sh, run_overnight.sh, run_loso.sh, summarize_weighted.py, analyze_overnight.py
tests/        CPU tests with a fake gsplat
docs/         RUNNING.md, EA_PLAN.md, BACKGROUND.md, GA_VS_CMAES.md, archive/ (history only)
figures/      TRACKED results: README.md (current tables), runs/ and runs_halfres/ (4-gene), weighted*/ and loso/ (weighted genome)
```

The original half-res exploration (first weighted genome, FPS) stays on the unmerged branch `explore/harder-search-2026-11-19`.
