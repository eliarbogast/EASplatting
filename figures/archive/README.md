# Earlier results (archive)

Results from before the main experiment of [`../README.md`](../README.md) settled: no safety margin (E), the EA variants that picked the EA (F), the
4-gene genome (G) and the half-res runs ([`runs_halfres/README.md`](runs_halfres/README.md)). The earlier four-scene leave-one-scene-out (H) is in
[`../../docs/archive/loso_four_scenes.md`](../../docs/archive/loso_four_scenes.md). Kept as they were; table letters match the references elsewhere.
New 4-gene runs (`python -m easplatting.runs.experiment`, `front`) still publish here.

| Folder | Holds (`summary.json` per run folder unless noted) |
|---|---|
| `weighted/<scene>/`, `single_sweeps/<scene>/` | weighted genome and sweeps without the margin, 40 / 35 (E) |
| `weighted_checks/<scene>_v64/` | 64 fitness views (E) |
| `weighted_tune/bonsai/` | EA variants (F) |
| `loso/<scene>/` | the earlier four-scene leave-one-scene-out (H) |
| `runs/<run>/` | full-res 4-gene runs (G): `plots.png`, `renders.jpg`, `images/`; `compare.png` summarizes them |
| `runs_halfres/` | half-res history, own [`README.md`](runs_halfres/README.md) |

## Without the margin: search floors 40 / 35

**E. % kept (in brackets: runs that pass).** Same genome, budget and seeds. Best single score here: `max`, except bonsai `sum` (48.6).

| Scene | CMA-ES | EA | Random | 4-gene CMA-ES | `max` sweep |
|---|---|---|---|---|---|
| bonsai | 39.6 (0/10) | 43.1 (0/10) | 51.0 (1/5) | 52.1 | 52.0 (0/1) |
| counter | 37.1 (10/10) | 40.6 (8/10) | 47.6 (5/5) | 44.1 | 44.0 (0/1) |
| garden | 50.9 (1/10) | 52.9 (2/10) | 56.3 (4/5) | 57.8 | 57.1 (0/1) |
| bicycle | 51.3 (0/10) | 53.2 (5/10) | 56.7 (4/5) | 55.7 | 55.6 (0/1) |

- **Why the margin:** passing runs go from 11 to 25 of 40 for CMA-ES and 15 to 25 for the EA, for 1-2 points more kept. Without it, bicycle's test mean
  misses (39.0 dB, CMA-ES) and garden's and bonsai's worst view miss. The `max` sweep's test mean also fell just short of 40, so these comparisons are not matched.
- CMA-ES keeps 4.3-8.9 points fewer than the best single score on fitness views, the EA 2.4-5.5. CMA-ES < EA < random everywhere (one-sided Mann-Whitney, p <= 0.0007).
- **64 fitness views instead of a margin did not help** (CMA-ES, 3 seeds): no scene went from failing to passing, at twice the run time.

## EA variants on bonsai (2026-11-29; search floors 40 / 35)
**F.** Used to pick the EA. **Bonsai only, 3 seeds, no significance tests.** `weighted_tune/bonsai/summary.json`.

| Method | % kept, mean (sample std) | Test mean dB | Test worst dB, mean (min) |
|---|---|---|---|
| 1-D sweep on `max` (deterministic) | 52.0 | 39.9 | 38.1 (38.1) |
| CMA-ES | **39.7** (0.9) | 40.0 | 31.8 (31.6) |
| `ga`: mutation only, step 0.1 | 42.1 (2.2) | 40.0 | 32.4 (31.9) |
| `ga_cxdecay`: crossover, step 0.3 -> 0.01 | 42.3 (2.3) | 40.2 | 32.2 (31.2) |
| `ga_cx02`: crossover, step 0.2 | 42.4 (1.2) | 41.0 | 32.1 (31.4) |
| `ga_cx`: crossover, step 0.1 | 43.3 (2.0) | 41.2 | 33.2 (32.1) |
| `ga_sa`: self-adaptive step | 43.5 (0.9) | 40.8 | 32.8 (31.6) |
| `ga_sacx`: self-adaptive + crossover | 43.9 (2.4) | 40.4 | 32.4 (31.8) |
| `ga_cx003`: crossover, step 0.03 | 47.3 (2.2) | 40.7 | 33.5 (33.3) |

- **No variant beat the original EA**, so `ga` stays. Crossover and step-size changes move the mean by 0-2 points (within noise), except the small step 0.03, which is clearly worse.
- CMA-ES keeps ~2.4 points fewer than the best EA.
- On bonsai every evolved genome (bar `ga_cx003`) is about 8-12 points under the `max` sweep, **but misses the 35 dB worst-view floor on the test views** (31-34 dB), while the sweep holds it (38.1).

## 4-gene genome (2026-11-20; search floors 40 / 35; `runs/<scene>_4g_v32_w35_imax_res1_sres1/`)
**G.** Genes: opacity, max scale, max anisotropy, importance percentile (`max` score). Full-res fitness and scores, 32 views, mean >= 40 dB, worst >= 35 dB.
EA / random / CMA-ES 10 seeds x 672 evaluations; 1-D sweeps with 12 bisection steps.

| Scene | CMA-ES | Importance sweep | EA | Random | Opacity sweep | CMA-ES on test views, mean / min worst dB |
|---|---|---|---|---|---|---|
| bonsai | **52.1** | 52.0 | 55.5 | 65.3 | 73.1 | 39.9 / 38.1 |
| counter | **44.1** | 44.0 | 46.6 | 57.4 | 63.8 | 40.0 / 36.9 |
| garden | **57.8** | 57.1 | 59.6 | 69.1 | 64.8 | 39.8 / 35.9 |
| bicycle | **55.7** | 55.6 | 57.8 | 68.8 | 71.4 | 39.5 / 36.7 |

- **The importance gene is the big win:** the best opacity threshold keeps 7-21 points more.
- **The EA does not earn its place on this space:** EA beats random (p <= 0.007) but loses to CMA-ES (p <= 0.002), which only ties the refined 1-D sweep: one basin.
- **Resolution matters:** half-res fitness views or importance scores over-report quality outdoors (up to +13 points kept at full res).
  `*_res1` (half-res scores) is the ablation; the path here is in [`runs_halfres/README.md`](runs_halfres/README.md).

These are at 40 / 35 only, so there is no measured 4-gene vs 10-feature comparison at 41 / 36.

## Reading the run figures
- **`plots.png`:** A best feasible % kept vs evaluations | B every evaluation in the (% kept, mean PSNR) plane | C best genome per run |
  D the same genomes on fitness, all train and test views, and the worst test view.
- **`renders.jpg`** (`python -m easplatting.viz.strip results/<run>`, GPU): unpruned | best EA | importance sweep | opacity sweep, on the EA genome's worst and median test views,
  with renders, error maps and a zoom of the worst window. `images/` has each panel lossless at full resolution with an index (~17 MB per run, published only with `--publish-images`).
- Redo a run's figures without rerunning the search: `python -m easplatting.viz.plot_run results/<run>`.
