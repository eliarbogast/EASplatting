# EA plan

Status, decisions, next steps, compute budget, how fitness is measured and open questions (Eli + Areeb).
How to run things: [`RUNNING.md`](RUNNING.md). Result tables: [`figures/README.md`](../figures/README.md).
Background: [`BACKGROUND.md`](BACKGROUND.md). Early questions and the first prototype: [`archive/ea_plan_2026-11.md`](archive/ea_plan_2026-11.md).

## Status (2026-12-03)

**Built and verified** on a real GPU (RTX 5070 Ti): loading, cameras, rendering and metrics (match NerfBaselines and gsplat's own eval), the viewer, and the EA with two
genomes, feasibility-first fitness and GA / CMA-ES / random / sweeps / NSGA-II / MAP-Elites (module map: [`CLAUDE.md`](../CLAUDE.md)). CPU tests run in GitHub Actions.

**Findings** (tables and caveats in `figures/README.md`):
- **Weighted features, 41 / 36:** CMA-ES < GA < best single-score sweep on all four scenes (and on kitchen, room, stump, which were run with frozen settings). On views the search never saw,
  the evolved genomes hold 40 / 35 less often than on test views alone: all four scenes 9 (CMA-ES) and 18 (GA) of 40 runs, new scenes 3 and 4 of 30; the sweeps pass 4 of 4 and 1 of 3.
  Robust gains: GA on counter, about half of garden, and kitchen with coverage-picked fitness views; not bicycle, room or stump.
- **GA vs CMA-ES:** CMA-ES keeps 2.4-3.3 points fewer, ~2.4 still at 4x budget; its middle start is not why. The GA generalizes better. No GA variant beat the original `ga` (bonsai, 3 seeds).
- **Fitness views:** picking them by camera coverage helped (bicycle 2 of 3 seeds, kitchen 10 of 10 pass on all unseen views); 64 evenly spaced views did not.
- **4 genes:** the importance gene is the big win, but one basin: CMA-ES ties a 1-D sweep and the GA loses to both.
- **Limit:** bonsai test view `DSCF5661` is damaged by the evolved genomes and by the `sum` score alone, not by the `max` sweep; dropping `sum` from the genome did not fix it. Room's worst views are damaged too.
- **Photos and speed:** against the photos evolved genomes lose no more PSNR than the sweep with fewer Gaussians; FPS 1.3-1.6x, files 1.7-3.1x smaller (tables K, L, M).
- **Leave-one-scene-out, seven scenes (N):** the planned claim failed: borrowed joint-GA weights beat the scene's own sweep by 2+ points on 1 of 7 scenes, and joint evolution did no better in size than
  averaging single-scene genomes. Post hoc: borrowed weights hold the floors on unseen views much more often than per-scene ones (at somewhat more Gaussians).
- **Fine-tuning (O, one seed):** at 30 % kept, within about 0.1 dB of unpruned on counter and garden; the GA mask leads the sweep by 0.1+ dB only at 30 and 20 %.
- **Lessons:** use full res (half res over-reports quality outdoors), constrain the worst view, and search with a margin.
- Older half-res exploration (unmerged branch `explore/harder-search-2026-11-19`) is superseded. Its note that Gaussian count is a poor speed proxy (opacity pruning is faster at equal count) is untested at full res.

## Decisions already made
- **Renderer: gsplat 1.5.3** (latest release; 1.6.0 on main is unreleased with a different trainer API). Batched
  multi-camera forward renders from Python; a mask is just tensor indexing.
- **Benchmark: NerfBaselines Mip-NeRF 360 protocol**: official `images_4` (outdoor) / `images_2` (indoor), llffhold-8
  test split (every 8th name-sorted camera), LPIPS-VGG on [-1,1]-rescaled inputs. Unpruned baseline = NerfBaselines'
  `gaussian-splatting` checkpoints (trained on the train split only, published per-scene metrics). Inria's own
  pretrained models may include test views, so use them only for quick tests.
- **Scenes:** bonsai and counter (indoor, ~1.2 M Gaussians), garden and bicycle (outdoor, several million). bonsai is the dev scene.
  Tanks & Temples comes from Inria's `tandt_db` (not NerfBaselines' T&T, which is preprocessed differently).
- **Fitness:** feasibility-first. Minimize the kept fraction subject to a mean and a worst-view PSNR floor vs the unpruned renders (cached, not the photos; final
  numbers report both) on 32 train views at FULL resolution. Evolve on train views, report on test views.
- **Floors (adopted 2026-12-01):** search at **41 / 36**, pass at **40 / 35 on test views**, and, checked later, on all unseen views. The margin was chosen after seeing test views; new scenes confirmed it only in part (table L).
  Code defaults are still the older 40 / 35 (and `experiment.py`'s 8 half-res views): pass `--tau 41 --worst-tau 36`, and `--fit-scale 1 --score-scale 1`.
- **Genomes:** 4 genes (opacity, max scale, max anisotropy, importance percentile), or 10 feature weights + one cutoff (`weighted.py`). A threshold gene is "off" in an explicit zone of its range, and a Gaussian is kept only
  if every active gene passes. A gene's "off" must be exactly reachable (an earlier prototype that treated the top of the anisotropy range as "off"
  silently removed 0.1% of Gaussians and capped quality at ~40 dB; see the archive).
- **Searchers:** the GA stays mutation + tournament + elitism; crossover and step-size adaptation exist, off by default (no gain on bonsai, 3 seeds).
- **Size = Gaussian count** (bytes only matter once an SH-degree gene exists). **Budget = number of evaluations**; wall time is logged too.
- **Importance:** per-Gaussian blend weight over the train views (`render.gaussian_contributions`), cached in `results/cache/`; `max` over views is
  the default for the main runs.
- **Baselines reported:** the best single score (a refined 1-D sweep of each of the 10 features, keeping high or low values) and random search at equal budget;
  CMA-ES is compared against the GA.
- **Accepted:** our LPIPS-VGG is 0.008 above NerfBaselines' (within tolerance).

## Analysis plan: GA vs CMA-ES (written 2026-11-30, before the overnight runs)
**Run and applied 2026-12-01; results in `figures/README.md`, tables A-C.** The plan is kept as written.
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
- **Limit:** the margin was chosen after seeing test views. Confirmed on new scenes with the settings frozen: partly (table L). Before the final checks (`scripts/runs/run_final_checks.sh`, `run_new_scenes.sh`) the success criteria were written in their headers.

## Analysis plan: does the GA earn its place? (written 2026-12-02, before the runs)
**Run and applied 2026-12-03; results in `figures/README.md`, tables N and O.** The plan is kept as written. Study 1: transfer does not win, the cost argument
fails, and the control says joint evolution adds nothing over averaging. Study 2: worth pursuing by the second reading (pruned + fine-tuned near unpruned below 40 % kept), not the first.
Two studies, in this order. Batch: `scripts/runs/run_earn.sh` (resumable; log `results/earn.log`): study 1's primary arms (GA, sweep, `mean`) at 3 seeds, study 2,
then study 1's CMA-ES at 3 seeds and every arm up to 10.

### Study 1: leave-one-scene-out on seven scenes
**Claim:** weights evolved once on other scenes carry over, so a new scene needs only its cutoff re-fit (12 evaluations).
- **Setting (frozen):** 41 / 36, full res, 32 spread fitness views, 1,312 evaluations on the six training scenes jointly (every scene must hold both floors); hold out each of the 7 in turn.
  `python -m easplatting.runs.loso --held-out <scene> --all-scenes --tau 41 --worst-tau 36 --batch-size 2` -> `results/loso/<scene>_t41_w36_7s/`.
  Six scenes at once need the joint search to render and score two views at a time (same numbers; peak 12.3 GB, about 0.6 s per evaluation).
- **Arms:** joint GA and joint CMA-ES (10 seeds), cutoff re-fit on the held-out scene; a joint `max` cutoff applied as it is; control `mean`: the average of the other six scenes' own main-study GA genomes
  (no new search), cutoff re-fit. References, already run: the held-out scene's own `max` sweep and own GA (10 seeds).
- **Pass:** strictly 40 / 35, on test views (primary) and on all views outside the 32 fitness views (secondary, `unseen_views.py --loso`).
- **Transfer wins** if the re-fit GA weights keep at least 2 points fewer than the scene's own sweep (mean over seeds) in at least 5 of 7 scenes, and pass on test views at least as often over the seven scenes (pass fraction per scene, summed).
- **Cost argument holds** if they also end within 2 points of the scene's own GA in at least 5 of 7. Otherwise: no transfer advantage.
- **Control:** if `mean` is as small as the joint GA (within 1 point on average), joint evolution adds nothing over averaging single-scene results.
- **Tests:** per scene, two-sided one-sample Wilcoxon of the 10 re-fit % kept against the sweep, Holm over seven. At 3 seeds: preliminary, no tests.
- **Limits:** "unseen scene" = no search on it, but its features use its own train views; the 41 / 36 margin was chosen on test views of the four original scenes.

### Study 2: fine-tuning, a light proof of concept (hint at future work, no claims)
**Question:** after a short fine-tune, does a GA mask still beat a sweep mask, and how far can pruning go?
- counter and garden; GA weights (median-kept main-study seed) and the `max` sweep, cutoff moved to keep 50 / 40 / 30 / 20 %; plus the unpruned scene fine-tuned the same way (separates pruning from extra training).
- 3,000 steps, fixed mask, no densification, 0.8 L1 + 0.2 D-SSIM against train photos, Adam at Inria's rates (position rate at its final value). One seed.
  `python -m easplatting.runs.finetune --scene <scene>` -> `figures/finetune/<scene>.json`.
- **Report:** PSNR / SSIM / LPIPS against the photos on test views only (fine-tuning uses every train view), before and after, against % kept.
- **Reading:** worth pursuing if the GA mask is at least 0.1 dB above the sweep mask after fine-tuning at most levels on both scenes, or if pruned + fine-tuned stays within 0.2 dB of the unpruned scene below 40 % kept. One seed, so a hint only.

## Analysis plan: two follow-ups on the borrowed-weight leads (written 2026-12-04, before the runs)
Both leads were noticed in table N, on the same seven scenes, so these test whether they hold up, not on new data. Setting as study 1.

### A. Equal size: do borrowed weights really generalize better, or only prune less?
- For each scene, method (GA, CMA-ES) and seed k: take the scene's own seed-k genome and move its cutoff to keep exactly what borrowed (re-fit) seed k keeps.
  Do the same with the `max` sweep. No search. `unseen_views.py --equal` -> `figures/unseen_views/<scene>_t41_w36_equal.json`.
- **Measure:** share of runs passing 40 / 35 on all unseen views, per scene, summed over seven. Also reported: test passes, and the paired worst unseen view (borrowed minus own).
- **Reading, per method:** borrowed weights generalize better than own-scene weights if their sum beats own-at-equal-size by at least 1.0 of 7; better than the sweep if it beats sweep-at-equal-size by at least 1.0.
  Otherwise the lead was mostly less pruning.

### B. More averaged genomes
- For k = 0..9 and each held-out scene: average seed k's own GA genome of the six other scenes, re-fit the cutoff (10 averages per scene, no source run used twice within a scene).
  `loso.py --methods mean_seed` (appended to `results/loso/<scene>_t41_w36_7s/`), then `unseen_views.py --averages`.
- **Reading, study 1's criteria unchanged:** averaging transfers if it keeps 2+ points fewer than the scene's own sweep in at least 5 of 7 scenes and its summed test pass fraction is at least the sweep's (6.0).
  Wilcoxon against the sweep, Holm over seven. All-unseen passes are secondary.

## Next steps (in order)
0. **Final presentation:** use `figures/showcase/` (counter is the demo scene); state the limits (unseen-view passes, the post-hoc margin). Do not start new scenes before it.
1. **Generalization to unseen views** is the open problem: coverage-picked fitness views as the main setting (10 seeds on the four original scenes), a floor margin on the worst view, or more fitness views for the GA.
   Lead from table N: weights searched jointly on other scenes generalize across views better; test it against per-scene weights at equal size.
2. **Bonsai and room worst views:** a gene that always keeps a high `max` rank (dropping `sum` did not help).
3. **FPS-aware objective** (count is a poor speed proxy).
4. **Fine-tune finals only** and a byte-size objective (SH-degree gene) to compare with published methods (our `max`, `fisher` and `lg` only approximate RadSplat,
   PUP 3D-GS and LightGaussian; compare against their no-fine-tuning numbers).
5. **Final study:** 20-30 seeds on the winning comparison, with the tests in `BACKGROUND.md` section 8.

**Leads to confirm** (from the 2026-12-02 studies, plans to be written first): averaged single-scene genomes as the transfer method (several seeds of averages, and new scenes);
fine-tuning pruned scenes (more seeds and scenes, against published pruning-with-fine-tuning methods, and with the mask searched under fine-tuning).

**More ideas (not started)**
- GA design: `ga_c32` to 10 seeds (inconclusive at 3), then population size and selection pressure, tuned on two scenes and reported on the other two.
- Smaller genome: the six features with consistently positive weight (`max`, `opacity`, `sum`, `density`, `fisher`, `learned2`).
- Per-view-aware or leave-views-out importance, to cut the train / test gap at its source.
- Multi-fidelity (score all on few views, re-score the top quarter), a fitness cache, several individuals per render call.

## Compute budget
RTX 5070 Ti. Rendering is ~90 % of an evaluation and one process saturates the GPU, so throughput grows with GPUs, not processes.

| Per run (1,312 evaluations, full res, 32 views) | bonsai | counter | garden | bicycle |
|---|---|---|---|---|
| CMA-ES or GA | ~90 s | ~110 s | ~230 s | ~180 s |

- Studies so far: main (2026-11-30) ~7 h; overnight GA vs CMA-ES ~10 h; 64 views doubles the time.
- Scaling (`python scripts/setup/measure.py cost`, 8 half-res views): ~9-10 ms per million Gaussians per evaluation, ~1.1 GB per million. Re-run on a new GPU.
- In the loop use PSNR only: it adds 0.25 ms, SSIM 8, LPIPS-alex 13, LPIPS-VGG 194 (final evaluation only).

## How to measure fitness (assessment, 2026-11-11)
From `python scripts/setup/measure.py metrics` (bonsai, 8 train views; pictures in `results/metrics_intuition/`). Metric definitions: `BACKGROUND.md` section 4.
Bonsai only: re-run per scene before reusing these numbers.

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

**PSNR vs unpruned is enough for the loop:** over 88 genomes it ranks like LPIPS-vgg (Spearman 0.996), LPIPS-alex (0.993) and SSIM (0.975), and predicts the real
loss best (0.996). Pruning damage is one kind (missing Gaussians), so extra metrics add cost, not signal. A mean over views hides one badly damaged view, so
also constrain the worst (`--worst-tau`).

## Open questions
1. **Real loss differs per scene:** a fixed 40 dB is not the same damage vs the photos everywhere (`--allowed-loss` derives the floor instead).
2. **Size in bytes?** Needs an SH-degree gene.
3. **Fine-tune after pruning?** Lean: prune-only in the loop, optional fine-tune of final solutions, reported separately.
4. **Which comparison gets the 20-30 seeds?**
5. **Who owns what** (genome / fitness vs logging / plots vs run scripts).

## Logging and visualization
One rule: **one JSONL row per evaluation** (`results/<run>/log.jsonl`), plots are post-processing. Built: `summary.json` per run, run plots, render strips, viewer, video
(see `RUNNING.md`). Ideas: load an evolved genome into the viewer; progress plots and health warnings during a run; per-gene histograms over generations; camera poses
coloured by PSNR. Talk visuals: `figures/README.md`, "Presentation kit".
