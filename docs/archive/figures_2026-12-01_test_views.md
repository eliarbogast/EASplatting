# Results and figures

The single place for results; plans and open questions are in [`docs/EA_PLAN.md`](../docs/EA_PLAN.md).

**Terms**
- **Quality:** PSNR (dB) of the pruned render against the unpruned one; higher is closer. **% kept:** share of Gaussians left (lower is better).
- **Search floors:** the average and worst-view quality a genome must reach on the 32 views the search sees. **Main setting: 41 / 36** (adopted 2026-12-01).
- **Passes:** the run reaches the target, strictly at least **40 / 35, on test views** the search never saw. The 1 dB between the two is a safety margin.

| Folder | Holds (`summary.json` per run folder unless noted) |
|---|---|
| `weighted/<scene>_t41_w36/`, `weighted/<scene>_t41_w36_e5216/` | main results (A, C) and the long runs (B) |
| `single_sweeps/<scene>[_t41_w36]/` | a 1-D sweep of every feature, at both settings |
| `weighted/<scene>/` | no margin, 40 / 35 (E) |
| `weighted_checks/<scene>_v64/` | 64 fitness views (E) |
| `weighted_tune/bonsai/`, `loso/<scene>/` | GA variants (F), leave-one-scene-out (H) |
| `runs/<run>/` | 4-gene runs (G): `plots.png`, `renders.jpg`, `images/`; `compare.png` summarizes them |
| `runs_halfres/` | half-res history, own [`README.md`](runs_halfres/README.md) |

`experiment.py` publishes into `runs/` itself; the other summaries are copied from `results/` by hand. **Commit this folder with each run.**

## Main results: weighted-feature genome, search floors 41 / 36
Genome: one weight per per-Gaussian feature rank (10 features) + one cutoff. Full res, 32 fitness views, 1,312 evaluations.
GA and CMA-ES 10 seeds, random 5. The analysis was written down in `docs/EA_PLAN.md` before the runs. `scripts/runs/run_overnight.sh` runs it;
`scripts/runs/analyze_overnight.py` computes the statistics from the local `results/` logs.

**A. % kept, mean ± std (in brackets: runs that pass).** "Best single score": the 1-D sweep keeping fewest on fitness views, over all 10 features, high or low.
† outside the plan, shown because `sum` fails.

| Scene | CMA-ES | GA | Random | Best single score |
|---|---|---|---|---|
| bonsai | **41.1 ± 0.8** (0/10) | 44.0 ± 1.3 (0/10) | 51.6 ± 3.6 (0/5) | `sum` 49.7 (fails); `max`† 53.5 (passes) |
| counter | **39.2 ± 0.5** (10/10) | 42.4 ± 1.4 (10/10) | 47.6 ± 3.2 (5/5) | `max` 45.7 (passes) |
| garden | **52.1 ± 0.5** (6/10) | 54.6 ± 2.1 (5/10) | 58.0 ± 2.4 (4/5) | `max` 58.9 (passes) |
| bicycle | **52.6 ± 0.6** (9/10) | 55.3 ± 1.7 (10/10) | 57.9 ± 2.1 (5/5) | `max` 56.9 (passes) |

Test-view quality, mean / worst view (dB, averaged over seeds):

| Scene | CMA-ES | GA | Random | Best single score |
|---|---|---|---|---|
| bonsai | 41.0 / 32.4 | 41.4 / 32.9 | 44.8 / 34.3 | 45.4 / 31.8 |
| counter | 41.4 / 37.9 | 41.4 / 37.2 | 43.6 / 39.0 | 40.9 / 38.0 |
| garden | 40.8 / 35.5 | 41.0 / 34.8 | 42.4 / 37.6 | 40.8 / 36.7 |
| bicycle | 40.6 / 38.6 | 41.9 / 39.3 | 42.9 / 40.0 | 40.4 / 37.6 |

- **CMA-ES < GA < best single score on all four scenes** (fitness views). Every CMA-ES seed beat the sweep, and every GA seed but one on bicycle (Wilcoxon, Holm p <= 0.02).
  CMA-ES keeps 2.4-3.3 points fewer than the GA (Mann-Whitney, Holm p <= 0.0022). Random keeps more than either.
- **At matched test quality both beat the sweep on counter and bicycle** (CMA-ES by 6.6 / 4.3 points, GA by 3.3 / 1.6) **and in about half the garden seeds**
  (passing seeds: CMA-ES 52.2, GA 53.6 vs 58.9). **No claim on bonsai** (see D).

**B. Four times the budget** (5,216 evaluations; the same seeds at 1,312 first; means over those seeds, worst view in dB).

| Scene (seeds) | CMA-ES kept | GA kept | gap | Worst view: CMA-ES | GA | Passes: CMA-ES | GA |
|---|---|---|---|---|---|---|---|
| bonsai (5) | 41.2 -> 38.5 | 44.2 -> 40.8 | 3.0 -> 2.4 | 32.5 -> 31.6 | 32.9 -> 32.6 | 0 -> 0 | 0 -> 0 |
| counter (5) | 39.2 -> 37.0 | 43.0 -> 39.4 | 3.8 -> 2.4 | 37.8 -> 35.0 | 37.3 -> 37.8 | 5 -> 2 | 5 -> 5 |
| garden (3) | 52.1 -> 50.2 | 56.4 -> 52.6 | 4.3 -> 2.4 | 35.4 -> 36.8 | 32.3 -> 35.2 | 2 -> 3 | 0 -> 2 |
| bicycle (3) | 52.3 -> 50.5 | 56.7 -> 52.8 | 4.4 -> 2.3 | 38.9 -> 39.3 | 39.5 -> 38.5 | 3 -> 3 | 3 -> 2 |

- **The GA-CMA gap did not close** (planned rule: under 1 point). It narrowed on these seeds, but they were weak GA seeds: the 10-seed gaps at 1,312 (A) are already
  close to what is left at 5,216. The GA at 5,216 is within 0.5 point of CMA-ES at 1,312.
- CMA-ES has nearly converged (seeds within 0.1 point on garden and bicycle); the GA is still creeping down.
- **A longer search does not reliably help test views:** CMA-ES got worse on counter and bonsai in every seed, and better on garden.
- Median evaluations to beat the best single score (10 seeds): CMA-ES 181-387, GA 571-630 (9 of 10 seeds on bicycle).
- All 32 long runs repeat their 1,312-evaluation run exactly up to that point.

**C. Controls** (3 seeds, 1,312 evaluations, % kept; descriptive)

| Scene | GA | GA, 32 children | CMA-ES | CMA-ES, random start |
|---|---|---|---|---|
| bonsai | 43.9 | 43.7 | 40.8 | 41.4 |
| counter | 43.4 | 40.8 | 39.0 | 39.1 |
| garden | 56.4 | 54.6 | 52.1 | 52.0 |
| bicycle | 56.7 | 55.3 | 52.3 | 53.3 |

- **CMA-ES's middle start is not why it wins:** from a random start it ends within 1 point. It does explain much of the early lead on bonsai and counter
  (after 96 evaluations, middle / random start / GA: 58 / 69 / 71 and 55 / 63 / 74 %).
- **32 children: inconclusive.** Better than the GA on the same seeds, but against the 10-seed GA means (A) it differs by 1.6 points on counter and under 0.5 elsewhere.

**D. Where test views fail** (`python -m easplatting.runs.worst_views --scene <scene> --tag _t41_w36`; 10 CMA-ES genomes, `max` sweep).

| | bonsai | garden |
|---|---|---|
| Worst test view, the same in every seed | `DSCF5661` | `DSC07988` |
| Seeds under 35 dB there (mean dB) | 10/10 (32.4) | 4/10 (35.5) |
| `max` sweep on that view, dB | 40.4 | 36.7 |
| PSNR lost against the photo there, CMA-ES / sweep (dB) | 1.13 / 0.17 | 0.20 / 0.14 |
| Mean PSNR lost against the photos, all test views, CMA-ES / sweep | 0.60 / 0.64 | 0.15 / 0.16 |

- **Bonsai: real, visible damage** (blotches in the window, smearing at the laptop). The `sum` sweep alone fails the same view (31.8 dB), and evolved genomes weight
  `sum` positively, so the failure is not specific to evolution.
- **Garden: a small loss** on a view the unpruned model already renders poorly (19.8 dB against the photo).
- **Against the photos, averaged over test views, CMA-ES loses no more than the sweep** while keeping fewer Gaussians (PSNR only; counter and bicycle not checked).

## Without the margin: search floors 40 / 35

**E. % kept (in brackets: runs that pass).** Same genome, budget and seeds. Best single score here: `max`, except bonsai `sum` (48.6).

| Scene | CMA-ES | GA | Random | 4-gene CMA-ES | `max` sweep |
|---|---|---|---|---|---|
| bonsai | 39.6 (0/10) | 43.1 (0/10) | 51.0 (1/5) | 52.1 | 52.0 (0/1) |
| counter | 37.1 (10/10) | 40.6 (8/10) | 47.6 (5/5) | 44.1 | 44.0 (0/1) |
| garden | 50.9 (1/10) | 52.9 (2/10) | 56.3 (4/5) | 57.8 | 57.1 (0/1) |
| bicycle | 51.3 (0/10) | 53.2 (5/10) | 56.7 (4/5) | 55.7 | 55.6 (0/1) |

- **Why the margin:** passing runs go from 11 to 25 of 40 for CMA-ES and 15 to 25 for the GA, for 1-2 points more kept. Without it, bicycle's test mean
  misses (39.0 dB, CMA-ES) and garden's and bonsai's worst view miss. The `max` sweep's test mean also fell just short of 40, so these comparisons are not matched.
- CMA-ES keeps 4.3-8.9 points fewer than the best single score on fitness views, the GA 2.4-5.5. CMA-ES < GA < random everywhere (one-sided Mann-Whitney, p <= 0.0007).
- **64 fitness views instead of a margin did not help** (CMA-ES, 3 seeds): no scene went from failing to passing, at twice the run time.

## GA variants on bonsai (2026-11-29; search floors 40 / 35)
**F.** Used to pick the GA. **Bonsai only, 3 seeds, no significance tests.** `weighted_tune/bonsai/summary.json`.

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
- On bonsai every evolved genome (bar `ga_cx003`) is about 8-12 points under the `max` sweep, **but misses the 35 dB worst-view floor on the test views** (31-34 dB), while the sweep holds it (38.1).

## 4-gene genome (2026-11-20; search floors 40 / 35; `runs/<scene>_4g_v32_w35_imax_res1_sres1/`)
**G.** Genes: opacity, max scale, max anisotropy, importance percentile (`max` score). Full-res fitness and scores, 32 views, mean >= 40 dB, worst >= 35 dB.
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

These are at 40 / 35 only, so there is no measured 4-gene vs 10-feature comparison at 41 / 36.

## Leave-one-scene-out (preliminary, benched: 40 / 35, 3 seeds)
**H. Evolve on three scenes, apply to the fourth. % kept on the unseen scene.** Not rerun at 41 / 36 and not part of the main results.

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
- Held-out test floors after the re-fit (CMA-ES / GA, of 3; counted with the older 0.02 dB tolerance): bonsai 0 / 1, counter 3 / 1, garden 0 / 0, bicycle 3 / 2.

## Reading the run figures
- **`plots.png`:** A best feasible % kept vs evaluations | B every evaluation in the (% kept, mean PSNR) plane | C best genome per run |
  D the same genomes on fitness, all train and test views, and the worst test view.
- **`renders.jpg`** (`python -m easplatting.viz.strip results/<run>`, GPU): unpruned | best GA | importance sweep | opacity sweep, on the GA genome's worst and median test views,
  with renders, error maps and a zoom of the worst window. `images/` has each panel lossless at full resolution with an index (~17 MB per run, published only with `--publish-images`).
- Redo a run's figures without rerunning the search: `python -m easplatting.viz.plot_run results/<run>`.

## Presentation kit
**Story:** (1) prune pretrained 3DGS scenes by evolution, no retraining; (2) opacity / scale / anisotropy thresholds barely beat a 1-D sweep;
(3) an importance score is the big gain, but on 4 genes CMA-ES only ties a sweep; (4) full resolution, a worst-view floor and a safety margin keep results honest;
(5) over 10 per-Gaussian features evolution beats the best single score: at matched test quality on counter and bicycle, CMA-ES by 4.3-6.6 points and the GA by 1.6-3.3;
(6) CMA-ES vs GA: 2.4-3.3 points, still ~2.4 at 4x budget; (7) limit: one bonsai view stays damaged. If asked about other scenes: transfer (H) is early, promising, future work.

**Have:** `compare.png` (4-gene summary), `runs/*/plots.png`, `runs/*/renders.jpg` and `images/`, the tables above.
**Videos** (not committed): `python -m easplatting.viz.orbit --run <results folder> [--path flythrough]`. Rendered so far: a no-margin bonsai genome (38.2% kept), which
damages `DSCF5661`. Better demo, not yet rendered: `results/weighted/counter_t41_w36`.

**Worth making, best first:** removed-only and error stills; steps 100 -> 40% kept or a wipe slider; evolution animation (best mask per generation);
method race with renders; a half-res vs full-res failure view; cross-scene table with thumbnails and FPS; hosted web viewer of a pruned `.ply`; per-view PSNR bars.
Label every figure with resolution and floors.
