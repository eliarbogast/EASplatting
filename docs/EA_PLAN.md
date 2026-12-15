# EA plan

Where the project stands, what was decided and why, and what comes next (Eli + Areeb). Findings are stated here in words; the numbers behind
them are in tables named by letter: A-M (main experiment) in [`figures/README.md`](../figures/README.md), N-R (follow-ups) in
[`figures/FOLLOWUPS.md`](../figures/FOLLOWUPS.md), E-H (earlier work) in [`figures/archive/`](../figures/archive/README.md). How to run things: [`RUNNING.md`](RUNNING.md).
Earlier versions of this plan, the fitness-metric assessment and the pre-run analysis plans: [`archive/`](archive/README.md).

## Status (2026-12-15)

The pipeline (loading, cameras, rendering and metrics; they match NerfBaselines and gsplat's own eval) and the EA are built and verified on a real GPU
(RTX 5070 Ti). The project is in its write-up and presentation phase.

**The main experiment** (tables A-D, I-M): a weighted-feature genome (10 per-Gaussian feature weights + one cutoff), evolved per scene at search floors
41 / 36 on 32 full-res train views, 10 seeds, 1,312 evaluations per run; EA and CMA-ES against random search and the best single-score sweep;
bonsai, counter, garden, bicycle, then kitchen, room, stump with the settings frozen.
- **Size:** CMA-ES < EA < best single-score sweep in % kept on all seven scenes; random search (on the new scenes added 2026-12-15) keeps more than both on all seven.
- **Unseen views (the main limit):** the evolved genomes hold 40 / 35 on all views the search never saw less often than on test views alone: all four scenes 9 (CMA-ES) and 18 (EA) of 40 runs, new scenes 3 and 4 of 30; the sweeps pass 4 of 4 and 1 of 3.
  Robust gains: EA on counter, about half of garden, and kitchen with coverage-picked fitness views; not bicycle, room or stump.
- **EA vs CMA-ES:** CMA-ES keeps 2.4-3.3 points fewer, ~2.4 still at 4x budget; its middle start is not why. The EA passes unseen views more often (not compared at equal size; see table P). No EA variant beat the original `ga` (bonsai, 3 seeds).
- **Fitness views:** picking them by camera coverage helped (bicycle 2 of 3 seeds, kitchen 10 of 10 pass on all unseen views); 64 evenly spaced views did not.
- **Limit:** bonsai test view `DSCF5661` is damaged by the evolved genomes and by the `sum` score alone, not by the `max` sweep; dropping `sum` from the genome did not fix it. Room's worst views are damaged too.
- **Photos and speed:** against the photos evolved genomes lose no more PSNR than the sweep with fewer Gaussians; FPS 1.3-1.6x, files 1.7-3.1x smaller (tables K, L, M).

**Follow-up studies:**
- **Leave-one-scene-out, seven scenes (N):** the planned claim failed: borrowed joint-EA weights beat the scene's own sweep by 2+ points on 1 of 7 scenes, and joint evolution did no better in size than
  averaging single-scene genomes.
- **Its two leads, checked (P, Q):** at equal size borrowed EA weights do not generalize better than the scene's own; borrowed CMA-ES does, only at the threshold and unevenly across scenes.
  Ten averaged genomes per scene prune more than the sweep but pass test views less often.
- **Fine-tuning (O, one seed per scene):** at 30 % kept, within 0.2 dB PSNR of unpruned on 4 of 5 new scenes (supported); the EA mask does not lead the sweep by 0.1+ dB at most sizes
  (1 of 5), only clearly at 20 % kept. An EA with fine-tuning inside its fitness did not pass its pilot at 30 % or 20 % kept (R).

**Earlier work** ([`figures/archive/`](../figures/archive/README.md)):
- **4 genes:** the importance gene is the big win, but one basin: CMA-ES ties a 1-D sweep and the EA loses to both.
- **Lessons:** use full res (half res over-reports quality outdoors), constrain the worst view, and search with a margin.
- Older half-res exploration (unmerged branch `explore/harder-search-2026-11-19`) is superseded. Its note that Gaussian count is a poor speed proxy (opacity pruning is faster at equal count) is untested at full res.

## Next steps (in order)
0. **Final presentation and write-up:** use `figures/showcase/` (counter is the demo scene) and the pruning videos of [`RENDERS.md`](RENDERS.md) (first rendered 2026-12-10); state the limits (unseen-view passes, the post-hoc margin). Do not start new scenes before it.
1. **Generalization to unseen views** is the open problem: coverage-picked fitness views as the main setting (10 seeds on the four original scenes), a floor margin on the worst view, or more fitness views for the EA.
   Searching across scenes is not a clear fix (table P).
2. **Bonsai and room worst views:** a gene that always keeps a high `max` rank (dropping `sum` did not help).
3. **FPS-aware objective** (count is a poor speed proxy).
4. **Fine-tune finals only** and a byte-size objective (SH-degree gene) to compare with published methods (our `max`, `fisher` and `lg` only approximate RadSplat,
   PUP 3D-GS and LightGaussian; compare against their no-fine-tuning numbers).
5. **Final study:** 20-30 seeds on the winning comparison, with the tests in `BACKGROUND.md` section 8.

**Open on fine-tuning** (plans to be written first): more seeds and a comparison with published pruning-with-fine-tuning methods. Searching under fine-tuning: closed on counter (R); bicycle, where the ranking before fine-tuning flipped, is untested.

**More ideas (not started)**
- EA design: `ga_c32` to 10 seeds (inconclusive at 3), then population size and selection pressure, tuned on two scenes and reported on the other two.
- Smaller genome: the six features with consistently positive weight (`max`, `opacity`, `sum`, `density`, `fisher`, `learned2`).
- Per-view-aware or leave-views-out importance, to cut the train / test gap at its source.
- Multi-fidelity (score all on few views, re-score the top quarter), a fitness cache, several individuals per render call.

## Decisions already made
- **Renderer: gsplat 1.5.3** (latest release; 1.6.0 on main is unreleased with a different trainer API). Batched
  multi-camera forward renders from Python; a mask is just tensor indexing.
- **Benchmark: NerfBaselines Mip-NeRF 360 protocol**: official `images_4` (outdoor) / `images_2` (indoor), llffhold-8
  test split (every 8th name-sorted camera), LPIPS-VGG on [-1,1]-rescaled inputs. Unpruned baseline = NerfBaselines'
  `gaussian-splatting` checkpoints (trained on the train split only, published per-scene metrics). Inria's own
  pretrained models may include test views, so use them only for quick tests.
- **Scenes:** bonsai and counter (indoor, ~1.2 M Gaussians), garden and bicycle (outdoor, several million); bonsai is the dev scene, counter the demo scene.
  kitchen, room and stump were added later as confirmation, run with settings frozen beforehand.
  Tanks & Temples comes from Inria's `tandt_db` (not NerfBaselines' T&T, which is preprocessed differently).
- **Fitness:** feasibility-first. Minimize the kept fraction subject to a mean and a worst-view PSNR floor vs the unpruned renders (cached, not the photos; final
  numbers report both) on 32 train views at FULL resolution. Evolve on train views, report on test views.
- **Floors (adopted 2026-12-01):** search at **41 / 36**, pass at **40 / 35 on test views**, and, checked later, on all unseen views. The margin was chosen after seeing test views; new scenes confirmed it only in part (table L).
  Code defaults are still the older 40 / 35 (and `experiment.py`'s 8 half-res views): pass `--tau 41 --worst-tau 36`, and `--fit-scale 1 --score-scale 1`.
- **Genomes:** 4 genes (opacity, max scale, max anisotropy, importance percentile), or 10 feature weights + one cutoff (`weighted.py`). A threshold gene is "off" in an explicit zone of its range, and a Gaussian is kept only
  if every active gene passes. A gene's "off" must be exactly reachable (an earlier prototype that treated the top of the anisotropy range as "off"
  silently removed 0.1% of Gaussians and capped quality at ~40 dB; see the archive).
- **Searchers:** the EA stays mutation + tournament + elitism; crossover and step-size adaptation exist, off by default (no gain on bonsai, 3 seeds).
- **Size = Gaussian count** (bytes only matter once an SH-degree gene exists). **Budget = number of evaluations**; wall time is logged too.
- **Importance:** per-Gaussian blend weight over the train views (`render.gaussian_contributions`), cached in `results/cache/`; `max` over views is
  the default for the main runs.
- **Baselines reported:** the best single score (a refined 1-D sweep of each of the 10 features, keeping high or low values) and random search at equal budget;
  CMA-ES is compared against the EA.
- **Accepted:** our LPIPS-VGG is 0.008 above NerfBaselines' (within tolerance).
- **Fine-tuning:** prune-only in the loop; fine-tuning of final solutions is optional and reported separately (tables O, R).
- **Logging:** one JSONL row per evaluation (`results/<run>/log.jsonl`) and a `summary.json` per run; plots are post-processing.

## Analysis plans
Each written here before its run, then moved unchanged to [`archive/analysis_plans.md`](archive/analysis_plans.md): EA vs CMA-ES (2026-11-30; tables A-C),
"does the EA earn its place?" (2026-12-02; N, O), its two follow-ups (2026-12-04; P, Q), fine-tuning on five more scenes (2026-12-04; O) and the fine-tuning pilot at 30 % and at 20 % kept (2026-12-04; R).

## Compute budget
RTX 5070 Ti. Rendering is ~90 % of an evaluation and one process saturates the GPU, so throughput grows with GPUs, not processes.

| Per run (1,312 evaluations, full res, 32 views) | bonsai | counter | garden | bicycle |
|---|---|---|---|---|
| CMA-ES or EA | ~90 s | ~110 s | ~230 s | ~180 s |

- Studies so far: main (2026-11-30) ~7 h; overnight EA vs CMA-ES ~10 h; 64 views doubles the time.
- Scaling (`python scripts/setup/measure.py cost`, 8 half-res views): ~9-10 ms per million Gaussians per evaluation, ~1.1 GB per million. Re-run on a new GPU.
- In the loop use PSNR only: it adds 0.25 ms, SSIM 8, LPIPS-alex 13, LPIPS-VGG 194 (final evaluation only).

## How fitness is measured
PSNR against the unpruned render, on train views, is the loop's metric: over 88 bonsai genomes it ranks like LPIPS-VGG (Spearman 0.996) and SSIM (0.975)
and predicts the real loss against the photos best, at a fraction of the cost. A mean over views hides one badly damaged view, so the worst view is
constrained too. On bonsai, 40-45 dB against the unpruned render meant about 0.8 dB lost against the photos; the measurements and the rule of thumb behind this are in
[`archive/fitness_assessment_2026-11-11.md`](archive/fitness_assessment_2026-11-11.md).

## Open questions
1. **Real loss differs per scene:** a fixed 40 dB is not the same damage vs the photos everywhere (`--allowed-loss` derives the floor instead).
2. **Size in bytes?** Needs an SH-degree gene.
3. **Which comparison gets the 20-30 seeds?**
