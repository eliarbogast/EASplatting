# Results and figures

The single place for results; plans, decisions and open questions are in [`docs/EA_PLAN.md`](../docs/EA_PLAN.md).
Quality is PSNR vs the unpruned render; "% kept" is Gaussians kept (lower is better).

| Folder | Holds |
|---|---|
| `weighted/<scene>/`, `loso/<scene>/` | weighted genome and leave-one-scene-out (tables A-C): `summary.json` |
| `weighted_checks/<scene>_{v64,t41_w36}/` | worst-view checks (table E): `summary.json` |
| `weighted_tune/bonsai/` | GA variants: `summary.json` |
| `runs/<run>/` | 4-gene full-res runs: `plots.png`, `renders.jpg`, `summary.json`, `images/`; `compare.png` summarizes the 4-gene runs |
| `runs_halfres/` | earlier half-res runs, with their own [`README.md`](runs_halfres/README.md) |

`experiment.py` publishes into `runs/` by itself; the weighted summaries are copied from `results/` by hand. **Commit this folder with each run.**
`python scripts/runs/summarize_weighted.py` rebuilds tables A-C from local `results/`.

## Weighted-feature genome, full-res protocol (2026-11-30; `weighted/<scene>/`, `loso/<scene>/`)
Genome: one weight per per-Gaussian feature rank (10 features, with the repaired `learned2`) + one cutoff. Full-res fitness and scores, 32 views,
mean >= 40 dB and worst view >= 35 dB, no margin. 1,312 evaluations per run. `scripts/runs/run_main_plan.sh` reproduces it.

**A. One scene: % of Gaussians kept (lower is better), mean ± std over seeds.** In brackets: the same runs cut off at 672 evaluations, the 4-gene budget.

| Scene | CMA-ES, 10 seeds | GA, 10 seeds | Random, 5 seeds | 4-gene CMA-ES | 1-D sweep on `max` |
|---|---|---|---|---|---|
| bonsai | **39.6 ± 0.8** (41.7) | 43.1 ± 1.8 (46.7) | 51.0 ± 3.3 (52.4) | 52.1 | 52.0 |
| counter | **37.1 ± 0.4** (38.9) | 40.6 ± 1.7 (45.4) | 47.6 ± 2.8 (51.8) | 44.1 | 44.0 |
| garden | **50.9 ± 0.7** (52.9) | 52.9 ± 1.0 (56.9) | 56.3 ± 0.7 (61.4) | 57.8 | 57.1 |
| bicycle | **51.3 ± 0.7** (52.7) | 53.2 ± 1.0 (55.7) | 56.7 ± 0.8 (62.3) | 55.7 | 55.6 |

- **The richer genome beats the 1-D sweep and the 4-gene genome on all four scenes:** CMA-ES by 4-12 points, GA by 2-9 points. These are matched on fitness views only. Matched on test views (41 / 36 margin, three scenes) CMA-ES leads by 4.6-6.8; the GA is untested there (table E).
- **CMA-ES < GA < random on every scene** (one-sided Mann-Whitney, p <= 0.0007).
- **The budget matters for the GA.** At 672 evaluations CMA-ES still beats the sweep everywhere, but the GA only does clearly on bonsai (it loses on counter, ties on garden and bicycle).
- The 40 / 35 dB floors hold on the fitness views in every run (that is what "feasible" means).

**B. Held-out test views: mean / worst PSNR vs unpruned (dB, averaged over seeds), and runs holding both floors there.**

| Scene | CMA-ES | GA | Random | 1-D sweep |
|---|---|---|---|---|
| bonsai | 40.0 / **31.4** (0/10) | 40.4 / **32.3** (0/10) | 43.7 / 34.5 (1/5) | 39.9 / 38.1 |
| counter | 40.3 / 36.8 (10/10) | 40.4 / 36.3 (8/10) | 43.6 / 39.0 (5/5) | 40.0 / 36.9 |
| garden | 40.0 / **34.1** (1/10) | 40.3 / **34.2** (2/10) | 41.5 / 36.8 (4/5) | 39.8 / 35.9 |
| bicycle | 39.0 / 37.3 (0/10) | 40.1 / 37.6 (6/10) | 42.5 / 39.9 (4/5) | 39.4 / 36.7 |

- **On bonsai and garden the evolved genomes miss the worst-view floor on new viewpoints**; on counter and bicycle they hold it. Part of the size gain on the first two is bought with worst-view quality on a few test views (table D).
- The sweep holds the worst-view floor on all four, but misses the 40 dB mean slightly (by 0.04-0.6 dB). Bicycle CMA-ES misses the mean by about 1 dB.
- Random search passes more often because it keeps more Gaussians.

**C. Leave-one-scene-out (3 seeds): evolve on three scenes, apply to the fourth. % kept on the unseen scene.**
*As is* = nothing searched on it. *Re-fit* = evolved weights kept, only the cutoff bisected on its fitness views (12 evaluations).
† = misses the floors on the unseen scene's fitness views.

| Unseen scene | its own sweep | its own CMA-ES / GA | as is: one cutoff / CMA-ES / GA | re-fit: CMA-ES / GA |
|---|---|---|---|---|
| bonsai | 52.0 | 39.6 / 43.1 | 57.1 / 51.3 / 54.6 | 43.5 / 46.9 |
| counter | 44.0 | 37.1 / 40.6 | 57.1 / 52.2 / 54.0 | 46.8 / 41.0 |
| garden | 57.1 | 50.9 / 52.9 | 55.6† / 51.8 / 54.6 | 50.9 / 53.9 |
| bicycle | 55.6 | 51.3 / 53.2 | 57.1 / 50.9† / 55.3† | 52.4 / 57.4 |

- **With the cutoff re-fit, borrowed weights beat the scene's own 1-D sweep in 6 of 8 cases** (not counter CMA-ES, not bicycle GA). 3 seeds, no significance tests; seeds spread widely on counter (CMA-ES 43.8-51.7).
- The gap to evolving on the scene itself ranges from 0.1 to 9.6 points.
- **As is,** evolved genomes keep fewer Gaussians than one transferred cutoff in every case, but miss the floors on bicycle. The shared cutoff is set by the hardest training scene, so it is often far from the unseen scene's best (counter: 52-57 % vs its own 44).
- "Unseen" means no search on it: its features still come from its own train views (`fisher` also uses its photos).
- Held-out test floors after the re-fit (CMA-ES / GA, of 3): bonsai 0 / 1, counter 3 / 1, garden 0 / 0, bicycle 3 / 2.

## Worst-view checks on the weighted genome (2026-11-30; `weighted_checks/<scene>_v64/`, `_t41_w36/`)
Follow-up to tables A and B: why do evolved genomes miss floors on test views, and what fixes it?

**D. The failing views** (`python -m easplatting.runs.worst_views --scene bonsai`; 10 CMA-ES genomes and the sweep, every test view).

| | bonsai | garden |
|---|---|---|
| Test view below 35 dB vs unpruned in most seeds | `DSCF5661` (10/10, mean 31.4) | `DSC07988` (8/10, mean 34.1) |
| Sweep on that view, dB vs unpruned | 39.5 | 35.9 |
| PSNR lost against the photo there, CMA-ES / sweep (dB) | 1.39 / 0.21 | 0.26 / 0.15 |
| Mean PSNR lost against the photos, all test views, CMA-ES / sweep | 0.75 / 0.78 | 0.20 / 0.20 |
| Distance to the nearest fitness camera (median test view) | 0.61 (0.60) | 1.08 (0.69) |

- **On bonsai the damage is real and visible:** dark blotches in the window and smearing around the laptop, absent from the unpruned render.
  The 48 held-out train views pass in all 10 seeds (worst 36.6-39.0 dB), so the failure is specific to a few views.
  A second view, `DSCF5685`, is just under the floor in 7 of 10 seeds (mean 34.9); with the margin or 64 views only `DSCF5661` still fails.
- **Garden's loss is small**, on a view the unpruned model already renders poorly (19.8 dB vs the photo, dark floater).
- **Averaged over test views, CMA-ES and the sweep lose the same PSNR against the photos**, with CMA-ES keeping fewer Gaussians (PSNR only; counter and bicycle not checked).

**E. Two fixes, CMA-ES and the sweep** (`scripts/runs/run_view_checks.sh`). Each cell: % kept; test mean / worst dB vs unpruned; runs holding 40 / 35 dB on test views.

| Scene | Method | Main (32 views, 40 / 35) | 64 fitness views | Margin 41 / 36 |
|---|---|---|---|---|
| bonsai | CMA-ES | 39.6; 40.0 / 31.4; 0/10 | 40.9; 40.3 / 32.4; 0/3 | 40.8; 41.0 / 32.4; 0/3 |
| bonsai | sweep | 52.0; 39.9 / 38.1; 0/1 | 52.1; 39.9 / 38.1; 0/1 | 53.5; 40.9 / 39.1; 1/1 |
| counter | CMA-ES | 37.1; 40.3 / 36.8; 10/10 | 37.0; 40.1 / 37.0; 3/3 | 39.0; 41.4 / 38.0; 3/3 |
| counter | sweep | 44.0; 40.0 / 36.9; 0/1 | 44.1; 40.0 / 36.9; 0/1 | 45.7; 40.9 / 38.0; 1/1 |
| garden | CMA-ES | 50.9; 40.0 / 34.1; 1/10 | 50.9; 39.9 / 35.0; 0/3 | 52.1; 40.9 / 35.4; 2/3 |
| garden | sweep | 57.1; 39.8 / 35.9; 0/1 | 57.0; 39.8 / 35.9; 0/1 | 58.9; 40.8 / 36.7; 1/1 |
| bicycle | CMA-ES | 51.3; 39.0 / 37.3; 0/10 | 51.5; 39.2 / 37.5; 0/3 | 52.3; 40.7 / 38.9; 3/3 |
| bicycle | sweep | 55.6; 39.4 / 36.7; 0/1 | 55.5; 39.3 / 36.6; 0/1 | 56.9; 40.4 / 37.6; 1/1 |

- **Matched on held-out quality** (margin runs; counter, garden 2 of 3 seeds, bicycle): CMA-ES and the sweep both hold 40 / 35 dB on test views, and CMA-ES keeps 4.6-6.8 points
  fewer at an equal or higher test mean. Under the main 40 / 35 protocol the sweep's test mean was slightly under 40 dB on every scene, so that comparison was not matched.
- **What the margin changed** (it costs 1-2 points): bicycle's test mean and most garden seeds now pass; counter already passed. Bonsai still fails (below).
- **64 views is not worth it:** twice the time, and no scene goes from failing to passing.
- **Bonsai is not fixed by either:** the same view, `DSCF5661`, is the worst in every seed under both.
- Caveats: 3 seeds for the new settings. The margin was tried because of test-view misses, so it is a setting informed by the test views; say so when reporting it.
- Compare the 64-view runs on test views only: their fitness views overlap the other held-out train views.

## Weighted-feature genome: GA variants on bonsai (2026-11-29; full-res protocol; `weighted_tune/bonsai/summary.json`)
Genome: weights over 10 per-Gaussian feature ranks (with the repaired `learned2`) + one cutoff. Full-res fitness and scores, 32 views, mean >= 40 dB,
worst >= 35 dB, 1,312 evaluations per run. **Bonsai only, 3 seeds, no significance tests**; this was to pick the GA, not a result about the scene.

| Method | % kept, mean (std) | Test mean dB | Test worst dB, mean (min) |
|---|---|---|---|
| 1-D sweep on `max` (deterministic) | 52.0 | 39.9 | 38.1 (38.1) |
| CMA-ES | **39.7** (0.8) | 40.0 | 31.8 (31.6) |
| `ga`: mutation only, step 0.1 | 42.1 (1.8) | 40.0 | 32.4 (31.9) |
| `ga_cxdecay`: crossover, step 0.3 -> 0.01 | 42.3 (1.8) | 40.2 | 32.2 (31.2) |
| `ga_cx02`: crossover, step 0.2 | 42.4 (1.0) | 41.0 | 32.1 (31.4) |
| `ga_cx`: crossover, step 0.1 | 43.3 (1.6) | 41.2 | 33.2 (32.1) |
| `ga_sa`: self-adaptive step | 43.5 (0.7) | 40.8 | 32.8 (31.6) |
| `ga_sacx`: self-adaptive + crossover | 43.9 (2.0) | 40.4 | 32.4 (31.8) |
| `ga_cx003`: crossover, step 0.03 | 47.3 (1.8) | 40.7 | 33.5 (33.3) |

- **No variant beat the original GA**, so `ga` stays. Crossover and step-size changes move the mean by 0-2 points (within noise), except the small step 0.03, which is clearly worse.
- CMA-ES keeps ~2.4 points fewer than the best GA.
- On bonsai every evolved genome (bar `ga_cx003`) is about 8-12 points under the 1-D sweep, **but misses the 35 dB worst-view floor on the test views** (31-34 dB), while the sweep holds it (38.1).

## 4-gene genome, full-res protocol (2026-11-20; `runs/<scene>_4g_v32_w35_imax_res1_sres1/`)
Genes: opacity, max scale, max anisotropy, importance percentile (`max` score). Full-res fitness and scores, 32 views, mean >= 40 dB, worst >= 35 dB.
GA / random / CMA-ES 10 seeds x 672 evaluations; 1-D sweeps with 12 bisection steps.

| Scene | CMA-ES | Importance sweep | GA | Random | Opacity sweep | CMA-ES on test views, mean / min worst dB |
|---|---|---|---|---|---|---|
| bonsai | **52.1** | 52.0 | 55.5 | 65.3 | 73.1 | 39.9 / 38.1 |
| counter | **44.1** | 44.0 | 46.6 | 57.4 | 63.8 | 40.0 / 36.9 |
| garden | **57.8** | 57.1 | 59.6 | 69.1 | 64.8 | 39.8 / 35.9 |
| bicycle | **55.7** | 55.6 | 57.8 | 68.8 | 71.4 | 39.5 / 36.7 |

- **The importance gene is the big win:** the best opacity threshold keeps 7-21 points more.
- **The EA does not earn its place on this space:** GA beats random (p <= 0.007) but loses to CMA-ES (p <= 0.002), which only ties the refined 1-D sweep: one basin.
- **Resolution matters:** half-res fitness views or importance scores over-report quality outdoors (up to +13 points kept at full res).
  `*_res1` (half-res scores) is the ablation; the path here is in [`runs_halfres/README.md`](runs_halfres/README.md).

## Reading the run figures
- **`plots.png`:** A best feasible % kept vs evaluations | B every evaluation in the (% kept, mean PSNR) plane | C best genome per run |
  D the same genomes on fitness, all train and test views, and the worst test view.
- **`renders.jpg`** (`python -m easplatting.viz.strip results/<run>`, GPU): unpruned | best GA | importance sweep | opacity sweep, on the GA genome's worst and median test views,
  with renders, error maps and a zoom of the worst window. `images/` has each panel lossless at full resolution with an index (~17 MB per run, published only with `--publish-images`).
- Redo a run's figures without rerunning the search: `python -m easplatting.viz.plot_run results/<run>`.

## Presentation kit
**Story:** (1) prune pretrained 3DGS scenes by evolution, no retraining; (2) opacity / scale / anisotropy thresholds barely beat a 1-D sweep;
(3) an importance gene is the big gain; (4) a mean-PSNR floor and half-res evaluation both hide damage, so full res and a worst-view floor;
(5) on 4 genes CMA-ES only ties a 1-D sweep; (6) over 10 per-Gaussian features evolution beats the sweep: CMA-ES by 4.6-6.8 points at matched test-view quality on three scenes (41 / 36 margin, table E);
(7) the weights transfer once the cutoff is re-fit (6 of 8, 3 seeds); (8) limit: one bonsai test view stays damaged.

**Have:** `compare.png` (4-gene summary), `runs/*/plots.png`, `runs/*/renders.jpg` and `images/`, the tables above.
**Videos** (not committed): `python -m easplatting.viz.orbit --run <results folder> [--path flythrough]`. Rendered for `results/weighted/bonsai` (smallest genome, 38.2% kept), which
damages `DSCF5661` (table D). Safer demo, not yet rendered: counter's margin run, `results/weighted/counter_t41_w36`.

**Worth making, best first:** removed-only and error panels as stills; steps 100 -> 40% kept or a wipe slider; evolution animation (best mask per generation);
method race (random / GA / CMA-ES / sweep) with renders; a half-res vs full-res failure view; cross-scene table with thumbnails and FPS; hosted web viewer of a pruned `.ply`;
per-view PSNR bars. Label every figure with resolution and floors.
