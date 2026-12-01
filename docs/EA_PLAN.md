# EA plan

Status, decisions, next steps, compute budget, how fitness is measured and open questions (Eli + Areeb).
How to run things: [`RUNNING.md`](RUNNING.md). Result tables: [`figures/README.md`](../figures/README.md).
Background: [`BACKGROUND.md`](BACKGROUND.md). Early questions and the first prototype: [`archive/ea_plan_2026-11.md`](archive/ea_plan_2026-11.md).

## Status (2026-11-30)

**Built and verified** on a real GPU (RTX 5070 Ti): loading, cameras, rendering and metrics (match NerfBaselines and gsplat's own eval), the viewer, and the EA pipeline:
two genomes (4 genes; weights over 10 per-Gaussian feature ranks), feasibility-first fitness, GA / CMA-ES / random / sweeps / NSGA-II / MAP-Elites, leave-one-scene-out
(module map: [`CLAUDE.md`](../CLAUDE.md)). CPU tests run in GitHub Actions.

**Findings** (details and caveats in `figures/README.md`):
- **4 genes:** the importance gene is the big win, but one basin: CMA-ES ties a 1-D sweep and the GA loses to both.
- **Weighted features:** here evolution earns its place. At 40 / 35 CMA-ES / GA keep 4.3-8.9 / 2.4-5.5 points fewer than the best single-score sweep (10 seeds).
  No GA variant beat the original `ga`.
- **41 / 36 margin** (10 seeds): at matched test-view quality both beat the best single score on counter, bicycle and about half of garden seeds. 64 fitness views did not help.
- **GA vs CMA-ES:** CMA-ES keeps 2.4-3.3 points fewer; ~2.4 remain at 4x budget (not closed); its middle start does not explain it.
- **Limit:** bonsai test view `DSCF5661` fails, for the evolved genomes and for the `sum` score alone: visible damage the `max` sweep does not cause.
- **Transfer** (3 seeds, 40 / 35): with only the cutoff re-fit, borrowed weights beat the unseen scene's own sweep in 6 of 8 cases.
- **Lesson:** half-res fitness views and importance scores over-report quality outdoors; reported results use full res.
- Older half-res exploration (first weighted genome, transfer, regions; unmerged branch `explore/harder-search-2026-11-19`): superseded, except FPS: 1.3-1.6x at ~40 % kept,
  and Gaussian count is a poor speed proxy (opacity pruning is faster at equal count).

## Decisions already made
- **Renderer: gsplat 1.5.3** (latest release; 1.6.0 on main is unreleased with a different trainer API). Batched
  multi-camera forward renders from Python; a mask is just tensor indexing.
- **Benchmark: NerfBaselines Mip-NeRF 360 protocol**: official `images_4` (outdoor) / `images_2` (indoor), llffhold-8
  test split (every 8th name-sorted camera), LPIPS-VGG on [-1,1]-rescaled inputs. Unpruned baseline = NerfBaselines'
  `gaussian-splatting` checkpoints (trained on the train split only, published per-scene metrics). Inria's own
  pretrained models may include test views, so use them only for quick tests.
- **Scenes:** bonsai and counter (indoor, ~1.2 M Gaussians), garden and bicycle (outdoor, several million). bonsai is the dev scene.
  Tanks & Temples comes from Inria's `tandt_db` (not NerfBaselines' T&T, which is preprocessed differently).
- **Fitness:** feasibility-first. Minimize the kept fraction subject to mean PSNR >= tau (default 40 dB) vs the unpruned renders on K fixed
  train views at FULL resolution (main protocol: 32 views, plus worst-view PSNR >= 35 dB; `experiment.py` still defaults to 8 half-res views, so pass `--fit-scale 1 --score-scale 1`). Reference = the unpruned renders
  (cached), not the photos; final numbers report both. Evolve on train views, report on test views.
- **Genomes:** 4 genes (opacity, max scale, max anisotropy, importance percentile), or 10 feature weights + one cutoff (`weighted.py`). A threshold gene is "off" in an explicit zone of its range, and a Gaussian is kept only
  if every active gene passes. A gene's "off" must be exactly reachable (an earlier prototype that treated the top of the anisotropy range as "off"
  silently removed 0.1% of Gaussians and capped quality at ~40 dB; see the archive).
- **Searchers:** the GA stays mutation + tournament + elitism; crossover and step-size adaptation exist, off by default (no gain on bonsai, 3 seeds).
- **Size = Gaussian count** (bytes only matter once an SH-degree gene exists). **Budget = number of evaluations**; wall time is logged too.
- **Importance:** per-Gaussian blend weight over the train views (`render.gaussian_contributions`), cached in `results/cache/`; `max` over views is
  the default for the main runs.
- **Baselines reported:** random search at equal budget, 1-D sweeps per gene (refined), CMA-ES, percentile pruning by the `lg` score.
- **Accepted:** our LPIPS-VGG is 0.008 above NerfBaselines' (within tolerance).

## Analysis plan: GA vs CMA-ES (written 2026-11-30, before the overnight runs)
**Run and applied 2026-12-01; results in `figures/README.md`, tables F-H.** The plan is kept as written.
Setting: weighted genome, 41 / 36 dB floors, full res, 32 fitness views (`scripts/runs/run_overnight.sh`).
- **Primary comparisons, per scene:** GA vs the best single-score sweep, CMA-ES vs that sweep, GA vs CMA-ES (10 seeds each, 1,312 evaluations).
  "Best single score" = fewest kept on the fitness views over all 10 features, keeping high or low values, at the same floors; test views play no part in picking it.
- **Outcome:** % kept, plus how many seeds hold 40 / 35 dB on test views. A matched-quality claim only where the test floors hold, for both sides.
- **Tests:** two-sided; Mann-Whitney U for GA vs CMA-ES, one-sample Wilcoxon signed-rank against the (deterministic) sweep; Holm correction over the four scenes
  for each comparison. Report the difference of means beside each p value.
- **Budget (descriptive):** 5,216 evaluations, 5 seeds indoors, 3 outdoors. The GA-CMA gap counts as closed if the mean difference is under 1 point. Also report
  progress curves (median and spread), evaluations needed to beat the best sweep, and each seed's worst test view at 1,312 vs 5,216.
- **Controls (descriptive, 3 seeds):** `ga_c32` (32 children: 40 generations, but also weaker selection, 32 of 64 survive instead of 32 of 96) and `cmaes_rs`
  (CMA-ES from a random start: the default middle start keeps ~50%, close to good answers).
- **Limit:** the margin was chosen after seeing test views. Confirmation needs new scenes (kitchen, room, stump) with these settings frozen.

## Next steps (in order)
1. **Decide the floors (user decision, not adopted yet):** the 41 / 36 data is now complete for GA, CMA-ES, random and the sweeps (tables F-H). Adopting it would still
   need leave-one-scene-out rerun. A fixed 40 dB also means a different real loss per scene (`--allowed-loss` derives tau instead).
2. **Bonsai's failing view:** `sum` alone fails it too, so first test a genome without `sum`; then, if needed, a gene that always keeps a high `max` rank.
3. **Firm up transfer:** 10 seeds and random search for leave-one-scene-out (`scripts/runs/run_loso.sh`), then test the "6 of 8" result.
4. **Report against the photos:** PSNR / SSIM / LPIPS and FPS on test views for unpruned, sweep and best genomes.
5. **FPS-aware objective** (count is a poor speed proxy).
6. **Fine-tune finals only** and a byte-size objective (SH-degree gene) to compare with LightGaussian-style numbers (`lg` is our baseline, no fine-tune).
7. **Final study:** 20-30 seeds on the winning comparison, with the tests in `BACKGROUND.md` section 8.

**More ideas (not started)**
- GA design: `ga_c32` to 10 seeds (inconclusive at 3), then population size and selection pressure, tuned on two scenes and reported on the other two.
- Smaller genome: the six features with consistently positive weight (`max`, `opacity`, `sum`, `density`, `fisher`, `learned2`).
- Transfer without search (average weights of three scenes, fit the cutoff) and warm-starting the GA from them.
- Per-view-aware or leave-views-out importance, to cut the train / test gap at its source.
- Multi-fidelity (score all on few views, re-score the top quarter) and a fitness cache, to make evaluations cheaper.
- More scenes for a paired test: kitchen, stump, or our own Tanks & Temples / Deep Blending splats.

## Compute budget

**Datasets by purpose.** Dev/debug of the EA loop: NeRF-Synthetic (lego) or a 7k-step gsplat truck
(whole runs in seconds; not for results). Main results: Mip-NeRF 360, 3-4 scenes, indoor first
(bonsai, counter), then garden / bicycle (comparable with LP-3DGS, Speedy-Splat, PUP-3DGS,
LightGaussian). Optional secondary table: the 8 NeRF-Synthetic scenes (cheap, but no unbounded
background, which is where scene-specific thresholds should matter most).

**Measured** (RTX 5070 Ti, `cost` rows re-run 2026-11-13, within ~3% of the 2026-11-06 run; reproduce with `python scripts/setup/measure.py cost`, and re-run it on any new GPU type). One evaluation = mask -> prune -> render 8 train views at half res -> PSNR vs cached baselines.

| | Result |
|---|---|
| Cost per evaluation | **~9-10 ms per million Gaussians** (8 views, half res), linear in N: bonsai 1.25 M = 12.5 ms, truck 2.05 M = 19.7 ms, tiled 5 M = 46 ms, tiled 10 M = 89 ms |
| Memory | ~1.1 GB per million Gaussians at 8 views per call (10 M = 11.3 GB of the 16 GB card); lower `batch_size` beyond that |
| GPU sharing | 1 / 2 / 4 processes on one GPU = 74 / 69 / 72 evals/s aggregate: **one process saturates the GPU**; throughput scales with GPU count, not processes |
| Views / resolution | 16 views = 2x cost; half res saves ~35%, quarter res ~45% (cost is per-Gaussian projection and sorting, not pixels) |
| Metrics in the loop | PSNR +0.25 ms; SSIM +8 ms (+65%); LPIPS-alex +13 ms (2x); **LPIPS-VGG +194 ms (16x)**: keep it for the final eval |
| Cheap vs full fitness | 4-16 views at 0.25-0.5 scale rank 40 random genomes with Spearman 0.995-0.998 vs 64 views at full res |
| Outdoor scenes | measured in the experiment runs (`seconds` in `summary.json`; a 672-eval GA run, 8 views): bonsai 5.9 s, bicycle 18.8 s, garden 28.2 s (~42 ms/eval); garden at 32 views 89 s (~130 ms/eval). Consistent with the linear scaling above |

**Weighted-genome runs** (1,312 evaluations, full res, 32 views): CMA-ES bonsai 85 s, counter 105 s, garden 225 s, bicycle 175 s per run (rendering is ~90% of an
evaluation). The whole 2026-11-30 study took ~7 h; 64 views doubles the time. The table above and the estimate below are for the cheaper half-res setting.

**Budget** (4 genes, half res; evals/s ~ 1000 / (10 ms per M Gaussians x N + ~2 ms)): 10,000 evals are ~2 min indoors, ~8-10 min outdoors; 2 + 2 scenes x 3 methods x
30 seeds is ~10 GPU hours at 3,000 evals.

**Making evaluations cheap (options)**
- PSNR only in the loop (`metrics.psnr_fast` vs cached baselines); SSIM / LPIPS at the final evaluation.
- Load and activate the scene once, cache baselines, run several seeds per process; fixed fitness views (rotating them makes elites incomparable).
- Fewer or smaller views save time but cost honesty (half res over-reports quality); multi-fidelity is the safer route.
- Not built: fitness cache; several individuals per render call by zeroing opacities (gsplat accepts `[B, N]`).

## How to measure fitness (assessment, 2026-11-11)

**Superseded in one point:** the recommendation to evolve on half-res views was wrong for the outdoor scenes (half res ranks genomes alike but shifts the feasible edge).
The protocol is full res (see Decisions). The metric comparison below still holds.

Evidence: `python scripts/setup/measure.py metrics` (bonsai, 8 train views, full res; writes pictures to
`results/metrics_intuition/`: `levels.png` = what each quality level looks like, `frontier.png` = the curves).

**What the metrics mean here** (all compare a pruned render with the unpruned one, which is the reference):
- **PSNR** = 10 log10(1/MSE): the energy of the pixel errors, on a log scale. 60 dB = RMS error 0.1% of the
  range (0.3/255), 50 dB = 0.3%, 40 dB = 1% (2.5/255), 30 dB = 3.2% (8/255), 20 dB = 10%. Every +10 dB is 10x less
  error energy. Blind to *where* or *what kind*; big errors on bright edges dominate. Infinite for identical
  images, so cap it (60 dB).
- **SSIM** (0-1): compares local brightness, contrast and structure in small windows. Sits near 1 for small
  damage (0.999, 0.997, 0.979 ...), so the signal is in the third decimal. Reacts to lost texture.
- **LPIPS** (0 = identical): distance between deep-network features, a proxy for "does it look different to a
  trained eye". Catches texture/blur differences PSNR forgives. Costs 12 ms (alex) or 184 ms (vgg) per eval.
- **Gaussians kept** (%): the size side. Bytes are proportional to it while no SH is dropped.

**What pruning does to quality** (opacity threshold alone, bonsai): the first ~11% of Gaussians are free
(opacity below 1/255 is never rendered, so PSNR vs unpruned is exactly infinite). After that quality falls
quickly: 76% kept = 49 dB (visually identical), 72% = 41 dB, 60% = 35 dB (texture visibly thinner), 45% = 31 dB,
32% = 26 dB (streaks, dark patches).

**What "vs unpruned" means for the real result** (loss vs the photos; the model itself is 31.7 dB vs photos):

| PSNR vs unpruned | mean kept | real loss vs photos (dB PSNR) | SSIM loss | LPIPS-alex rise |
|---|---|---|---|---|
| 60+ dB | 94% | 0.002 | 0.0000 | 0.0000 |
| 50-60 | 86% | 0.09 | 0.0003 | 0.0001 |
| 45-50 | 92% | 0.20 | 0.0007 | 0.0006 |
| 40-45 | 84% | 0.76 | 0.0016 | 0.0013 |
| 35-40 | 83% | 1.5 | 0.005 | 0.004 |
| 30-35 | 66% | 3.7 | 0.033 | 0.023 |

Rule of thumb: pruning error adds *in power* to the model's own error, so real loss L = 10 log10(1 + 10^((G0 - U)/10)),
with G0 = model PSNR vs photos and U = PSNR vs unpruned. It has the right shape but runs 1.3-2x low in the data
(errors overlap: both live in textured regions), so for an allowed real loss of 0.5 dB use U >= ~42-43 dB on bonsai
(formula alone says 40.8). The two PSNRs differ per scene, so **state the constraint as a real loss and derive the
vs-unpruned threshold per scene** from G0 (measured once per scene on the train views).

**All metrics rank pruned genomes almost identically** (Spearman over 88 genomes: PSNR vs LPIPS-vgg 0.996, vs
LPIPS-alex 0.993, vs SSIM 0.975), and PSNR vs unpruned predicts the real loss best (rank correlation 0.996,
LPIPS-vgg 0.991, LPIPS-alex 0.987, SSIM 0.978). The cheap loop fitness (8 views, half res) ranks like the
full-resolution one at 0.998. Pruning damage is one kind (missing Gaussians), so extra metrics add cost, not signal.

**Recommendation (as used)**
1. **In the loop:** PSNR vs the cached unpruned renders (cap 60 dB) on fixed train views, plus Gaussian count; nothing else.
2. **Objective:** feasibility-first, minimize the kept fraction subject to the floors. A mean over views hides one badly damaged view, so also constrain the worst
   (`--worst-tau`). `--allowed-loss` derives tau from a real loss vs the photos.
3. **Final report** on held-out test views at full res: vs unpruned and vs the photos, kept %, bytes, FPS.
4. **Caveat:** this assessment is bonsai only; re-run `measure.py metrics` per scene before reusing the rule-of-thumb numbers.

## Open questions
1. **Floors:** see next step 1.
2. **Size in bytes?** Needs an SH-degree gene (next step 6).
3. **Fine-tune after pruning?** Lean: prune-only in the loop, optional fine-tune of final solutions, reported separately.
4. **Transfer:** is 6 of 8 strong enough to claim, and with how many seeds (next step 3)?
5. **Which comparison gets the 20-30 seeds** (next step 7)?
6. **Who owns what** (genome / fitness vs logging / plots vs run scripts).

## Logging and visualization
One rule: **one JSONL row per evaluation** (`results/<run>/log.jsonl`), plots are post-processing. Built: `summary.json` per run, run plots, render strips, viewer, video
(see `RUNNING.md`). Ideas: load an evolved genome into the viewer; progress plots and health warnings during a run; per-gene histograms over generations; camera poses
coloured by PSNR. Talk visuals: `figures/README.md`, "Presentation kit".
