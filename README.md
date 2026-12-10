# EASplatting

Evolutionary search over post-hoc pruning thresholds for pretrained
[3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) scenes:
fewer Gaussians and faster rendering with minimal quality loss, no retraining. Rendering uses
[gsplat](https://github.com/nerfstudio-project/gsplat) 1.5.3; evaluation follows the
[NerfBaselines](https://nerfbaselines.github.io/mipnerf360) Mip-NeRF 360 protocol.
(EA class project: Eli + Areeb.)

## Status (2026-12-04)

- **Built:** data -> splat -> render -> metrics (matches NerfBaselines and gsplat), a viewer, and the EA with two genomes: **4 genes** (opacity, scale, anisotropy,
  importance percentile) and **weighted features** (weights over 10 per-Gaussian feature ranks + one cutoff), on bonsai, counter, garden and bicycle (plus kitchen, room, stump as confirmation).
- **Main setting:** the search must hold 41 dB mean / 36 dB worst view on 32 training views; a run passes if it holds 40 / 35 on views the search never saw (test views, and all unseen views).
- **Weighted features keep fewer Gaussians than the best single score on all seven scenes** (four original and kitchen, room, stump: CMA-ES 29-58 %, GA 32-60 %, best single score 37-60 %). On all unseen views, though,
  the evolved genomes pass 40 / 35 in only 9 (CMA-ES) and 18 (GA) of 40 runs on the original scenes, against 4 of 4 for the sweeps; robust on counter (GA), about half of garden, and kitchen with coverage-picked fitness views.
- **GA vs CMA-ES:** CMA-ES keeps 2.4-3.3 points fewer, and still about 2.4 with four times the budget ([`docs/GA_VS_CMAES.md`](docs/GA_VS_CMAES.md)).
- **4 genes:** the importance gene is the big win, but CMA-ES only ties the sweep and the GA loses to both.
- **Limit:** one bonsai test view is visibly damaged, by the evolved genomes and by the `sum` score alone.
- **Photos, size and speed:** pruned scenes lose 0.1-0.7 dB PSNR against the photos, are 1.7-3.1x smaller (uncompressed) and render 1.3-1.6x faster (table M in `figures/README.md`).
  Presentation stills, GIF and tables: `figures/showcase/`.
- **Borrowed weights (seven-scene leave-one-scene-out):** they did not beat each scene's own sweep as planned, and two follow-ups left little of the leads (averaged genomes pass less often than the sweep;
  better unseen-view passes were mostly less pruning). **Fine-tuning (one seed per scene):** 30 % kept comes back to within 0.2 dB PSNR of unpruned on 4 of 5 new scenes; the evolved mask's edge over the sweep mostly disappears except at heavy pruning, and fine-tuning inside the search did not pass its pilot.
- **Next:** make the genomes generalize to unseen views (coverage-picked fitness views, margins), fix the bonsai and room worst views.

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
| Presentation videos of a scene being pruned (shot list, how to render) | [`docs/RENDERS.md`](docs/RENDERS.md) |
| One-page explainer: how evolved pruning works and what we can claim (results as of 2026-12-02) | [`docs/explainer.html`](docs/explainer.html) |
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
  runs/       tools that run searches: experiment (4 genes), weighted, loso, front, rescore, worst_views, unseen_views, photo_eval, finetune, finetune_pilot
  viz/        figures and viewing: plot_run, plot_front, strip (render strips), orbit (video), prune_video (pruning videos), plot_earn (search curves, follow-up studies), showcase (presentation stills, GIF, wipe page, tables), explain (how each step works), viewer
scripts/
  setup/      setup_local.sh, get_data.sh, train_gsplat.sh, check_env.py, download.py, measure.py
  runs/       run_main_plan.sh, run_view_checks.sh, run_overnight.sh, run_final_checks.sh, run_new_scenes.sh, run_earn.sh, run_followups.sh, run_finetune_more.sh, run_finetune_pilot.sh, run_after_earn.sh, run_visuals.sh, run_prune_videos.sh, run_loso.sh, summarize_weighted.py, analyze_overnight.py, summarize_final.py, summarize_earn.py
tests/        CPU tests with a fake gsplat
docs/         RUNNING.md, EA_PLAN.md, RENDERS.md, explainer.html, BACKGROUND.md, GA_VS_CMAES.md, archive/ (history only)
figures/      TRACKED results: README.md (current tables), runs/ and runs_halfres/ (4-gene), weighted*/, single_sweeps/, loso/ (weighted genome)
```

The original half-res exploration (first weighted genome, FPS) stays on the unmerged branch `explore/harder-search-2026-11-19`.
