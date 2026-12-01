# Results and figures

The single place for results; plans, decisions and open questions are in [`docs/EA_PLAN.md`](../docs/EA_PLAN.md).
Quality is PSNR vs the unpruned render; "% kept" is Gaussians kept (lower is better).

| Folder | Holds |
|---|---|
| `weighted/<scene>/`, `loso/<scene>/` | weighted genome and leave-one-scene-out (tables A-C): `summary.json` |
| `weighted_checks/<scene>_{v64,t41_w36,t41_w36_e5216}/` | 64 views (E); the 41 / 36 study (F) and its long runs (G): `summary.json` |
| `single_sweeps/<scene>[_t41_w36]/` | a 1-D sweep of every feature, both floor settings: `summary.json` |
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

- **The richer genome beats the 4-gene genome and every single-score sweep on all four scenes.** Against the best single score (bonsai: `sum`, 48.6 %; elsewhere `max`)
  CMA-ES keeps 4.3-8.9 points fewer, the GA 2.4-5.5. The sweep column above is `max`. Matched on fitness views only; test-view matching is table F.
- **CMA-ES < GA < random on every scene** (one-sided Mann-Whitney, p <= 0.0007).
- **The budget matters for the GA.** At 672 evaluations CMA-ES still beats the sweep everywhere, but the GA only does clearly on bonsai (it loses on counter, ties on garden and bicycle).
- The 40 / 35 dB floors hold on the fitness views in every run (that is what "feasible" means).

**B. Held-out test views: mean / worst PSNR vs unpruned (dB, averaged over seeds), and runs holding both floors there.**

| Scene | CMA-ES | GA | Random | `max` sweep |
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

**E. Do 64 fitness views help?** CMA-ES and the `max` sweep (`scripts/runs/run_view_checks.sh`). Each cell: % kept; test mean / worst dB; runs holding 40 / 35 dB on test views.

| Scene | Method | 32 views | 64 views |
|---|---|---|---|
| bonsai | CMA-ES | 39.6; 40.0 / 31.4; 0/10 | 40.9; 40.3 / 32.4; 0/3 |
| counter | CMA-ES | 37.1; 40.3 / 36.8; 10/10 | 37.0; 40.1 / 37.0; 3/3 |
| garden | CMA-ES | 50.9; 40.0 / 34.1; 1/10 | 50.9; 39.9 / 35.0; 0/3 |
| bicycle | CMA-ES | 51.3; 39.0 / 37.3; 0/10 | 51.5; 39.2 / 37.5; 0/3 |

- **Not worth it:** twice the time, and no scene goes from failing to passing. Compare on test views only (the 64 fitness views overlap the other held-out train views).
- The other fix tried, a 41 / 36 dB margin, works better: next section.

## GA vs CMA-ES at the 41 / 36 floors (2026-12-01; analysis planned in `docs/EA_PLAN.md` before the runs)
Weighted genome, full res, 32 fitness views. `scripts/runs/run_overnight.sh` runs it; `scripts/runs/analyze_overnight.py` computes the numbers from the local `results/` logs.

**F. % kept, mean ± std (runs holding 40 / 35 dB on test views).** 1,312 evaluations; GA and CMA-ES 10 seeds, random 5.
"Best single score" = the 1-D sweep keeping fewest on fitness views among all 10 features, high or low.

| Scene | CMA-ES | GA | Random | Best single score |
|---|---|---|---|---|
| bonsai | **41.1 ± 0.8** (0/10) | 44.0 ± 1.3 (0/10) | 51.6 (0/5) | `sum` 49.7 (fails) |
| counter | **39.2 ± 0.5** (10/10) | 42.4 ± 1.4 (10/10) | 47.6 (5/5) | `max` 45.7 (passes) |
| garden | **52.1 ± 0.5** (6/10) | 54.6 ± 2.1 (5/10) | 58.0 (4/5) | `max` 58.9 (passes) |
| bicycle | **52.6 ± 0.6** (9/10) | 55.3 ± 1.7 (10/10) | 57.9 (5/5) | `max` 56.9 (passes) |

- **On fitness views, CMA-ES < GA < best single sweep on all four scenes.** Every CMA-ES seed beat the sweep, and every GA seed but one on bicycle (Wilcoxon, Holm p <= 0.02).
  The GA keeps 2.4-3.3 points more than CMA-ES (Mann-Whitney, Holm p <= 0.0022).
- **At matched test quality both beat the sweep on counter and bicycle** (CMA-ES by 6.6 / 4.3 points, GA by 3.3 / 1.6) **and in about half the garden seeds**
  (passing seeds: CMA-ES 52.2, GA 53.6 vs 58.9). No claim on bonsai, where neither passes.
- **Bonsai's failure is not specific to evolution:** the `sum` sweep alone also fails on `DSCF5661` (31.8 dB), and the evolved genomes weight `sum` positively.
  Not in the plan: the `max` sweep (53.5 %) does pass there.

**G. Four times the budget** (5,216 evaluations; 5 seeds indoors, 3 outdoors; the same seeds at 1,312 first). Means over seeds.

| Scene | CMA-ES kept | GA kept | gap | Worst test view, dB: CMA-ES | GA | Passes: CMA-ES | GA |
|---|---|---|---|---|---|---|---|
| bonsai | 41.2 -> 38.5 | 44.2 -> 40.8 | 3.0 -> 2.4 | 32.5 -> 31.6 | 32.9 -> 32.6 | 0 -> 0 of 5 | 0 -> 0 |
| counter | 39.2 -> 37.0 | 43.0 -> 39.4 | 3.8 -> 2.4 | 37.8 -> 35.0 | 37.3 -> 37.8 | 5 -> 2 of 5 | 5 -> 5 |
| garden | 52.1 -> 50.2 | 56.4 -> 52.6 | 4.3 -> 2.4 | 35.4 -> 36.9 | 32.3 -> 35.2 | 2 -> 3 of 3 | 0 -> 2 |
| bicycle | 52.3 -> 50.5 | 56.7 -> 52.8 | 4.4 -> 2.3 | 38.9 -> 39.3 | 39.5 -> 38.5 | 3 -> 3 of 3 | 3 -> 2 |

- **The gap did not close** (planned rule: under 1 point). It narrowed on the same seeds, but those were weak GA seeds: the 10-seed gaps at 1,312 (table F: 3.0, 3.3,
  2.4, 2.7) are already close to the 2.3-2.4 left at 5,216. The GA at 5,216 is within 0.5 point of CMA-ES at 1,312.
- CMA-ES has nearly converged (all seeds within 0.1 point on garden and bicycle); the GA is still creeping down.
- **A longer search does not reliably help test views:** it hurt CMA-ES on counter and bonsai in every seed, and helped on garden.
- Evaluations to beat the best single sweep (median, 10 seeds): CMA-ES 181-387, GA 571-630 (9 of 10 seeds got there on bicycle).
- All 32 long runs repeat their 1,312-evaluation run exactly up to that point.

**H. Controls** (3 seeds, 1,312 evaluations, % kept; descriptive only)

| Scene | GA | GA, 32 children | CMA-ES | CMA-ES, random start |
|---|---|---|---|---|
| bonsai | 43.9 | 43.7 | 40.8 | 41.4 |
| counter | 43.4 | 40.8 | 39.0 | 39.1 |
| garden | 56.4 | 54.6 | 52.1 | 52.0 |
| bicycle | 56.7 | 55.3 | 52.3 | 53.3 |

- **CMA-ES's middle start does not explain its result:** from a random start it ends within 1 point. It does explain much of the early lead on bonsai and counter, not on garden or bicycle
  (after 96 evaluations: 58 / 55 / 69 / 76 % from the middle, 69 / 63 / 80 / 71 % from random, GA 71 / 74 / 78 / 79 %).
- **32 children: inconclusive.** Better than the GA on the same seeds, but those were weak GA seeds: against the 10-seed GA means (table F) it differs by 1.6 points on counter
  and under 0.5 elsewhere.
- Limit on all of F-H: the margin was chosen after seeing test views, so confirm on new scenes.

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
(5) on 4 genes CMA-ES only ties a 1-D sweep; (6) over 10 per-Gaussian features evolution beats the best single score: at 41 / 36 on counter and bicycle, where test floors
hold, CMA-ES by 4.3-6.6 points and the GA by 1.6-3.3; in passing garden seeds by 6.7 and 5.3 (table F);
(7) the weights transfer once the cutoff is re-fit (6 of 8, 3 seeds); (8) CMA-ES vs GA: 2.4-3.3 points, still ~2.4 at 4x budget;
(9) limit: one bonsai test view stays damaged, also by `sum` alone.

**Have:** `compare.png` (4-gene summary), `runs/*/plots.png`, `runs/*/renders.jpg` and `images/`, the tables above.
**Videos** (not committed): `python -m easplatting.viz.orbit --run <results folder> [--path flythrough]`. Rendered for `results/weighted/bonsai` (smallest genome, 38.2% kept), which
damages `DSCF5661` (table D). Safer demo, not yet rendered: counter's margin run, `results/weighted/counter_t41_w36`.

**Worth making, best first:** removed-only and error panels as stills; steps 100 -> 40% kept or a wipe slider; evolution animation (best mask per generation);
method race (random / GA / CMA-ES / sweep) with renders; a half-res vs full-res failure view; cross-scene table with thumbnails and FPS; hosted web viewer of a pruned `.ply`;
per-view PSNR bars. Label every figure with resolution and floors.
