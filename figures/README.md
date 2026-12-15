# Results and figures

The single place for results; plans and open questions are in [`docs/EA_PLAN.md`](../docs/EA_PLAN.md).

**Terms**
- **Quality:** PSNR (dB) of the pruned render against the unpruned one; higher is closer. **% kept:** share of Gaussians left (lower is better).
- **Search floors:** the average and worst-view quality a genome must reach on the 32 views the search sees. **Main setting: 41 / 36** (adopted 2026-12-01).
- **Passes:** the run reaches the target, strictly at least **40 / 35, on views the search never saw**. The 1 dB between the two is a safety margin.
  **Test** = the benchmark test split (24-37 views per scene). **All unseen** = test plus every train view the search did not use (150-260 per scene; the per-Gaussian
  features still use all train views). The all-unseen check was added after the main runs (tables I, J): a worst-view floor over ten times more views is stricter by construction,
  and the sweeps pass it too.

| Folder | Holds (`summary.json` per run folder unless noted) |
|---|---|
| `weighted/<scene>_t41_w36/`, `weighted/<scene>_t41_w36_e5216/` | main results (A, C) and the long runs (B) |
| `single_sweeps/<scene>[_t41_w36]/` | a 1-D sweep of every feature, at both settings |
| `weighted/<scene>/` | no margin, 40 / 35 (E) |
| `weighted_checks/<scene>_v64/` | 64 fitness views (E) |
| `weighted_tune/bonsai/`, `loso/<scene>/` | EA variants (F); the earlier four-scene leave-one-scene-out (H, [archived](../docs/archive/loso_four_scenes.md)) |
| `loso/<scene>_t41_w36_7s/`, `loso/summary_earn.txt` | seven-scene leave-one-scene-out and its follow-ups (N, P, Q) |
| `finetune/<scene>.json` | fine-tuning pruned scenes (O) |
| `finetune_pilot/<scene>.json`, `finetune_pilot/keep20/<scene>.json` | pilot for fine-tuning inside the fitness at 30 % and 20 % kept (R) |
| `unseen_views/<scene><tag>.json` | every final genome on every view (I, J, L); `<tag>`: `_t41_w36` main, `_nosum`, `_cov`, `_v64`; main also `_loso`, `_equal`, `_averages` (N, P, Q) |
| `photo_eval/<scene>.json` | photo metrics, size and FPS on test views (K) |
| `runs/<run>/` | 4-gene runs (G): `plots.png`, `renders.jpg`, `images/`; `compare.png` summarizes them |
| `showcase/` | presentation stills, GIF, wipe page, cross-scene table, per-view bars (`python -m easplatting.viz.showcase`); see Presentation kit |
| `runs_halfres/` | half-res history, own [`README.md`](runs_halfres/README.md) |
| [`CAPTIONS.md`](CAPTIONS.md) | figures picked for the writeup and their draft captions |

`experiment.py`, `unseen_views.py` and `photo_eval.py` write here themselves; the other summaries are copied from `results/` by hand. **Commit this folder with each run.**
`python scripts/runs/summarize_final.py` prints tables I-L; `scripts/runs/run_final_checks.sh` and `run_new_scenes.sh` produce them.

## Main results: weighted-feature genome, search floors 41 / 36
Genome: one weight per per-Gaussian feature rank (10 features) + one cutoff. Full res, 32 fitness views, 1,312 evaluations.
EA and CMA-ES 10 seeds, random 5. The analysis was written down before the runs (`docs/archive/analysis_plans.md`). `scripts/runs/run_overnight.sh` runs it;
`scripts/runs/analyze_overnight.py` computes the statistics from the local `results/` logs.

**A. % kept, mean ± sample std (in brackets: runs that pass on test views; table I has all unseen views).** "Best single score": the 1-D sweep keeping fewest on fitness views, over all 10 features, high or low.
† outside the plan, shown because `sum` fails.

| Scene | CMA-ES | EA | Random | Best single score |
|---|---|---|---|---|
| bonsai | **41.1 ± 0.8** (0/10) | 44.0 ± 1.3 (0/10) | 51.6 ± 3.6 (0/5) | `sum` 49.7 (fails); `max`† 53.5 (passes) |
| counter | **39.2 ± 0.5** (10/10) | 42.4 ± 1.4 (10/10) | 47.6 ± 3.2 (5/5) | `max` 45.7 (passes) |
| garden | **52.1 ± 0.5** (6/10) | 54.6 ± 2.1 (5/10) | 58.0 ± 2.4 (4/5) | `max` 58.9 (passes) |
| bicycle | **52.6 ± 0.6** (9/10) | 55.3 ± 1.7 (10/10) | 57.9 ± 2.1 (5/5) | `max` 56.9 (passes) |

Test-view quality, mean / worst view (dB, averaged over seeds):

| Scene | CMA-ES | EA | Random | Best single score |
|---|---|---|---|---|
| bonsai | 41.0 / 32.4 | 41.4 / 32.9 | 44.8 / 34.3 | 45.4 / 31.8 |
| counter | 41.4 / 37.9 | 41.4 / 37.2 | 43.6 / 39.0 | 40.9 / 38.0 |
| garden | 40.8 / 35.5 | 41.0 / 34.8 | 42.4 / 37.6 | 40.8 / 36.7 |
| bicycle | 40.6 / 38.6 | 41.9 / 39.3 | 42.9 / 40.0 | 40.4 / 37.6 |

- **CMA-ES < EA < best single score on all four scenes** (fitness views). Every CMA-ES seed beat the sweep, and every EA seed but one on bicycle (Wilcoxon, Holm p <= 0.02).
  CMA-ES keeps 2.4-3.3 points fewer than the EA (Mann-Whitney, Holm p <= 0.0022). Random keeps more than either.
- **On test views both beat the sweep at matched quality on counter and bicycle and in about half the garden seeds. Table I shows this does not survive on all unseen views
  for bicycle and (CMA-ES) counter.** No claim on bonsai (see D).

**B. Four times the budget** (5,216 evaluations; the same seeds at 1,312 first; means over those seeds, worst view in dB).

| Scene (seeds) | CMA-ES kept | EA kept | gap | Worst view: CMA-ES | EA | Passes (test): CMA-ES | EA |
|---|---|---|---|---|---|---|---|
| bonsai (5) | 41.2 -> 38.5 | 44.2 -> 40.8 | 3.0 -> 2.4 | 32.5 -> 31.6 | 32.9 -> 32.6 | 0 -> 0 | 0 -> 0 |
| counter (5) | 39.2 -> 37.0 | 43.0 -> 39.4 | 3.8 -> 2.4 | 37.8 -> 35.0 | 37.3 -> 37.8 | 5 -> 2 | 5 -> 5 |
| garden (3) | 52.1 -> 50.2 | 56.4 -> 52.6 | 4.3 -> 2.4 | 35.4 -> 36.8 | 32.3 -> 35.2 | 2 -> 3 | 0 -> 2 |
| bicycle (3) | 52.3 -> 50.5 | 56.7 -> 52.8 | 4.4 -> 2.3 | 38.9 -> 39.3 | 39.5 -> 38.5 | 3 -> 3 | 3 -> 2 |

- **The EA-CMA gap did not close** (planned rule: under 1 point). It narrowed on these seeds, but they were weak EA seeds: the 10-seed gaps at 1,312 (A) are already
  close to what is left at 5,216. The EA at 5,216 is within 0.5 point of CMA-ES at 1,312.
- CMA-ES has nearly converged (seeds within 0.1 point on garden and bicycle); the EA is still creeping down.
- **A longer search does not reliably help test views:** CMA-ES got worse on counter and bonsai in every seed, and better on garden.
- Median evaluations to beat the best single score (10 seeds): CMA-ES 181-387, EA 571-630 (9 of 10 seeds on bicycle).
- All 32 long runs repeat their 1,312-evaluation run exactly up to that point.

**C. Controls** (3 seeds, 1,312 evaluations, % kept; descriptive)

| Scene | EA | EA, 32 children | CMA-ES | CMA-ES, random start |
|---|---|---|---|---|
| bonsai | 43.9 | 43.7 | 40.8 | 41.4 |
| counter | 43.4 | 40.8 | 39.0 | 39.1 |
| garden | 56.4 | 54.6 | 52.1 | 52.0 |
| bicycle | 56.7 | 55.3 | 52.3 | 53.3 |

- **CMA-ES's middle start is not why it wins:** from a random start it ends within 1 point. It does explain much of the early lead on bonsai and counter
  (after 96 evaluations, middle / random start / EA: 58 / 69 / 71 and 55 / 63 / 74 %).
- **32 children: inconclusive.** Better than the EA on the same seeds, but against the 10-seed EA means (A) it differs by 1.6 points on counter and under 0.5 elsewhere.

**D. Where test views fail** (`python -m easplatting.runs.worst_views --scene <scene> --tag _t41_w36`; 10 CMA-ES genomes, `max` sweep).

| | bonsai | garden |
|---|---|---|
| Worst test view, the same in every seed | `DSCF5661` | `DSC07988` |
| Seeds under 35 dB there (mean dB) | 10/10 (32.4) | 4/10 (35.5) |
| `max` sweep on that view, dB | 40.4 | 36.7 |
| PSNR lost against the photo there, CMA-ES / sweep (dB) | 1.13 / 0.17 | 0.20 / 0.14 |
| Mean PSNR lost against the photos, all test views, CMA-ES / sweep | 0.60 / 0.64 | 0.15 / 0.16 |

- **Bonsai: real, visible damage** (blotches in the window, smearing at the laptop). The `sum` sweep alone fails the same view (31.8 dB), and evolved genomes weight
  `sum` positively, so the failure is not specific to evolution. Leaving `sum` out of the genome did not fix it (J).
- **Garden: a small loss** on a view the unpruned model already renders poorly (19.8 dB against the photo).
- **Against the photos, averaged over test views, CMA-ES loses no more than the sweep** while keeping fewer Gaussians (K has all four scenes).

**I. The same genomes on all unseen views** (post hoc; `python -m easplatting.runs.unseen_views`, `scripts/runs/summarize_final.py`). Runs passing 40 / 35, test views -> all unseen views.

| Scene | CMA-ES | EA | `max` sweep | All-unseen mean / worst dB: CMA-ES | EA | sweep |
|---|---|---|---|---|---|---|
| bonsai | 0 -> 0 of 10 | 0 -> 0 of 10 | pass | 41.3 / 32.4 | 41.7 / 32.9 | 40.9 / 38.9 |
| counter | 10 -> **3** | 10 -> 10 | pass | 41.4 / 34.5 | 41.5 / 36.4 | 41.0 / 37.6 |
| garden | 6 -> 6 | 5 -> 5 | pass | 41.1 / 35.4 | 41.3 / 34.4 | 40.9 / 36.7 |
| bicycle | 9 -> **0** | 10 -> **3** | pass | 41.2 / 31.0 | 41.8 / 33.7 | 41.1 / 37.2 |
| **Total** | **25 -> 9 of 40** | **25 -> 18 of 40** | 4 of 4 | | | |

% kept of the runs that pass on all unseen views (sweep in brackets): counter EA 42.4 (45.7), CMA-ES 39.4 (3 runs); garden CMA-ES 52.2 (6 runs), EA 53.6 (5 runs) (58.9); bicycle EA 56.9 (3 runs) (56.9).

- **Robust gain at matched quality:** counter (EA, all 10 seeds, 3.3 points under the sweep) and garden (about half the seeds, 5-7 points). **Bicycle: no robust gain** (the 3 passing EA runs equal the sweep; CMA-ES worst view
  reaches 28.8 dB). Bonsai: unchanged, see D.
- **The EA holds up better than CMA-ES on unseen views** (18 vs 9 of 40 passes), so part of CMA-ES's 2.4-3.3 point lead may be tighter fitting to the 32 fitness views.
  Not compared at equal size, and size alone moves unseen passes a lot (P).
  Suggestive: on those views evolved genomes end 0.4-1.1 dB above the worst-view floor on average (CMA-ES 36.4-36.9, EA 36.8-37.1 against 36), the `max` sweep 1.2-3.1 dB (37.2-39.1).
- **Failures are a few views, often neighbouring frames** (bicycle `_DSC8682`-`8690`, bonsai `DSCF5660`-`5662` and `DSCF5611`, counter `DSCF6046`). Outdoors they mostly sit far from the nearest fitness camera
  (73rd-96th percentile of distance or angle); indoors they do not (bonsai 10th-80th).

**J. Other fitness views and a feature left out** (41 / 36, `figures/unseen_views/*_nosum.json`, `_cov.json`, `_v64.json`; "unseen by all" = views none of the compared searches used).

| Run | Seeds | % kept | Worst view, test / unseen by all (dB) | Passes: test / unseen by all |
|---|---|---|---|---|
| bicycle CMA-ES, 32 evenly spaced fitness views (main) | 3 | 52.3 | 39.0 / 32.1 | 3 / 0 of 3 |
| bicycle CMA-ES, 32 views by camera coverage | 3 | 53.9 | 37.6 / **37.0** | 2 / **2** of 3 |
| bicycle CMA-ES, 64 evenly spaced views | 3 | 53.3 | 38.4 / 33.5 | 3 / 0 of 3 |
| bonsai CMA-ES without `sum` (10 genes) | 10 | 42.4 (main 41.1) | 32.8 / 32.8 | 0 / 0 of 10 |
| bonsai EA without `sum` | 10 | 43.9 (main 44.0) | 32.9 / 32.9 | 0 / 0 of 10 |

- **Coverage-picked fitness views are the one fix that helped** (3 seeds, noisy): the unseen-view worst floor holds in 2 of 3 seeds for 1.6 points more kept, still 3 below the sweep (56.9). 64 evenly spaced views do not help.
- **Bonsai's damaged view is not `sum`'s doing alone:** without `sum` evolved genomes still end near 32.8 dB worst.

**K. Against the photos, size and speed** (test views, the scene's own resolution; mean over 10 seeds for CMA-ES and EA; `python -m easplatting.runs.photo_eval`). Changes are against the unpruned scene.
Size = 248 bytes per Gaussian. FPS = median single-view render time over three interleaved rounds on one RTX 5070 Ti (which also drives the display); read the ratio, not the absolute value.

| Scene | Method | % kept | MB | PSNR (change) | SSIM change | LPIPS-VGG change | FPS (x unpruned) |
|---|---|---|---|---|---|---|---|
| bonsai | unpruned | 100 | 309 | 32.23 | | | 440 (1.00) |
| | `max` sweep | 53.5 | 165 | 31.60 (-0.64) | -0.0049 | +0.0046 | 551 (1.25) |
| | `sum` sweep | 49.7 | 154 | 31.97 (-0.27) | -0.0021 | +0.0035 | 529 (1.20) |
| | CMA-ES | 41.1 | 127 | 31.63 (-0.60) | -0.0057 | +0.0083 | 600 (1.36) |
| | EA | 44.0 | 136 | 31.68 (-0.56) | -0.0057 | +0.0077 | 579 (1.32) |
| counter | unpruned | 100 | 297 | 28.99 | | | 307 (1.00) |
| | `max` sweep | 45.7 | 136 | 28.71 (-0.28) | -0.0063 | +0.0083 | 422 (1.37) |
| | CMA-ES | 39.2 | 116 | 28.73 (-0.26) | -0.0060 | +0.0089 | 465 (1.51) |
| | EA | 42.4 | 126 | 28.72 (-0.27) | -0.0058 | +0.0081 | 451 (1.47) |
| garden | unpruned | 100 | 1452 | 27.35 | | | 154 (1.00) |
| | `max` sweep | 58.9 | 855 | 27.19 (-0.16) | -0.0046 | +0.0025 | 211 (1.37) |
| | CMA-ES | 52.1 | 757 | 27.19 (-0.15) | -0.0047 | +0.0034 | 235 (1.53) |
| | EA | 54.6 | 793 | 27.19 (-0.15) | -0.0045 | +0.0032 | 225 (1.46) |
| bicycle | unpruned | 100 | 1488 | 25.21 | | | 172 (1.00) |
| | `max` sweep | 56.9 | 847 | 25.09 (-0.12) | -0.0045 | +0.0035 | 243 (1.42) |
| | CMA-ES | 52.6 | 783 | 25.10 (-0.10) | -0.0042 | +0.0040 | 269 (1.57) |
| | EA | 55.3 | 823 | 25.13 (-0.08) | -0.0034 | +0.0028 | 247 (1.44) |

- Against the photos all pruned scenes lose 0.1-0.6 dB PSNR, and **CMA-ES and EA lose no more than the sweep in PSNR and SSIM while keeping fewer Gaussians**; CMA-ES's LPIPS rise exceeds the sweep's by 0.0005-0.004 (most on bonsai).
- **Speed follows size:** 1.3-1.6x at 39-55 % kept; the evolved genomes render up to 0.16x faster than the sweep.
- The unpruned row reproduces NerfBaselines' published test numbers for bonsai (PSNR 32.2, LPIPS-VGG 0.262 against 0.254, within the project tolerance).

**L. Confirmation on new scenes** (kitchen, room, stump; settings frozen before the runs, `scripts/runs/run_new_scenes.sh`; 10 seeds, 41 / 36, `max` was also the best single score). Runs passing 40 / 35, test -> all unseen views.

| Scene | % kept: sweep | CMA-ES | EA | Passes: sweep | CMA-ES | EA |
|---|---|---|---|---|---|---|
| kitchen | 54.5 | 45.3 | 47.9 | pass -> pass | 3 -> 0 of 10 | 8 -> 2 of 10 |
| room | 37.0 | 28.6 | 31.8 | **fails** (worst 34.8) | 0 -> 0 | 0 -> 0 |
| stump | 60.4 | 57.5 | 59.7 | pass -> **fails** (33.5) | 10 -> 3 | 10 -> 2 |
| **Total** | | | | 2 -> 1 of 3 | **13 -> 3 of 30** | **18 -> 4 of 30** |

Coverage-picked fitness views (5 seeds each; passes test -> all unseen): kitchen CMA-ES **5 -> 5** at 47.6 % kept, EA **5 -> 5** at 51.1 % (the same seeds with evenly spaced views: 3 -> 0 and 5 -> 2); room 0 of 5 for both (worst view about 31 dB, evenly spaced 26-28);
stump CMA-ES 5 -> 1, EA 5 -> 2 (evenly spaced 5 -> 1 and 5 -> 1).

- **The claim holds only in part.** Evolved genomes keep 2.5-8 points fewer Gaussians than the sweep, but on unseen views they miss the floor on every scene except kitchen with coverage views. This confirms the bicycle finding and the EA's edge over CMA-ES (18 vs 13 test passes, 4 vs 3 unseen).
- **Coverage views fix kitchen, not room or stump.** Room has views the evolved genomes damage badly (worst test view 23-27 dB, the sweep 34.8): the search floors are not enough there. Stump's sweep also fails the unseen floor (33.5 dB), so the all-unseen floor is hard on that scene whatever the method.
- **Photos and speed** (test views; `figures/photo_eval/`): PSNR and SSIM losses of evolved genomes match the sweep's (kitchen -0.4 dB against -0.5, room -0.6 to -0.7 against -0.7, stump -0.1 against -0.04); FPS 1.5x on kitchen, 1.6-1.7x on room, 1.3x on stump (sweep 1.4, 1.5, 1.2).

**M. What the saving amounts to** (EA, mean over its 10 seeds; test views at the scene's own resolution; from `figures/photo_eval/`, so the same numbers as K and L, one row per scene).
Size = uncompressed PLY, 248 bytes per Gaussian. Frame time = median single-view render on one RTX 5070 Ti, no other load assumed (it also drives the display).

| Scene | Gaussians kept | File size, MB (x smaller) | Frame time, ms | FPS (x faster) | PSNR vs photo, change | LPIPS-VGG, change |
|---|---|---|---|---|---|---|
| bonsai | 44% | 309 -> 136 (2.3x) | 2.3 -> 1.7 | 440 -> 579 (1.32x) | -0.56 | +0.0077 |
| counter | 42% | 297 -> 126 (2.4x) | 3.3 -> 2.2 | 307 -> 451 (1.47x) | -0.27 | +0.0081 |
| garden | 55% | 1452 -> 793 (1.8x) | 6.5 -> 4.5 | 154 -> 225 (1.46x) | -0.15 | +0.0032 |
| bicycle | 55% | 1488 -> 823 (1.8x) | 5.8 -> 4.0 | 171 -> 247 (1.44x) | -0.08 | +0.0028 |
| kitchen | 48% | 450 -> 216 (2.1x) | 4.9 -> 3.3 | 205 -> 304 (1.48x) | -0.40 | +0.0055 |
| room | 32% | 386 -> 123 (3.1x) | 2.8 -> 1.7 | 355 -> 577 (1.63x) | -0.60 | +0.0113 |
| stump | 60% | 1204 -> 718 (1.7x) | 3.7 -> 3.0 | 268 -> 337 (1.26x) | -0.08 | +0.0026 |

- **Size:** 1.7-1.8x smaller outdoors (garden, bicycle, stump), 2.1-3.1x indoors. Memory (VRAM) follows the same ratio. This is far from compression methods (published ones reach 10x or more by quantizing and coding); pruning only removes Gaussians.
- **Speed:** 1.3-1.6x, less than the count suggests (42 % kept gives 1.5x, not 2.4x). The unpruned scenes already render at 154-440 FPS here, so the gain is a saved millisecond or two per frame, which matters for weak hardware or many views, not for this card.
- **Cost of the search:** about 0.1 s per evaluation (32 full-res views, counter) and 1,312 evaluations per run, so a few minutes of GPU per scene, plus the one-off feature computation. No training or fine-tuning.
- **Quality:** the average loss against the photo is under 0.7 dB, but the mean hides the worst view and unseen views: see I, J and L for how often the 40 / 35 floors hold (they do not on every scene).
- **What evolution adds over the 1-D sweep** is the gap between the sweep's and EA's rows in K and L: 0-9 points kept, so at most about 1.1x more speed. The cheap sweep already gives most of the benefit.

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

## Leave-one-scene-out on seven scenes (2026-12-03; 41 / 36)
Plan and success criteria written before the runs (`docs/archive/analysis_plans.md`, "does the EA earn its place?"). Weights evolved jointly on six scenes (1,312 evaluations,
every scene must hold both floors), then only the cutoff re-fit on the seventh (12 evaluations). 10 seeds; no run was infeasible in training.
`averaged`: no joint search, the mean of the other six scenes' own EA genomes, cutoff re-fit (one genome per scene). `python scripts/runs/summarize_earn.py`
prints these numbers and the criteria (its output: `loso/summary_earn.txt`); `loso/<scene>_t41_w36_7s/`.

**N. % kept on the held-out scene** (mean ± sample std; in brackets: runs passing 40 / 35, test -> all unseen views).

| Held-out scene | own `max` sweep | borrowed joint EA | borrowed joint CMA-ES | averaged | own EA | own CMA-ES |
|---|---|---|---|---|---|---|
| counter | 45.7 (1 -> 1 of 1) | 44.9 ± 2.5 (10 -> 8) | 42.4 ± 0.8 (10 -> 9) | 40.4 (1 -> 1) | 42.4 (10 -> 10) | 39.2 (10 -> 3) |
| bonsai | 53.5 (1 -> 1) | 48.9 ± 3.1 (6 -> 6) | 47.2 ± 2.0 (9 -> 9) | 42.8 (0 -> 0) | 44.0 (0 -> 0) | 41.1 (0 -> 0) |
| garden | 58.9 (1 -> 1) | 58.6 ± 0.9 (7 -> 7) | 57.8 ± 0.5 (10 -> 10) | 54.6 (1 -> 1) | 54.6 (5 -> 5) | 52.1 (6 -> 6) |
| bicycle | 56.9 (1 -> 1) | 59.3 ± 3.7 (8 -> 9) | 59.3 ± 1.6 (6 -> 10) | 54.5 (1 -> 1) | 55.3 (10 -> 3) | 52.6 (9 -> 0) |
| kitchen | 54.5 (1 -> 1) | 53.0 ± 3.9 (10 -> 6) | 50.1 ± 0.6 (10 -> 10) | 48.0 (1 -> 1) | 47.9 (8 -> 2) | 45.3 (3 -> 0) |
| room | 37.0 (0 -> 0) | 35.4 ± 3.7 (2 -> 2) | 32.3 ± 2.6 (0 -> 0) | 31.9 (0 -> 0) | 31.8 (0 -> 0) | 28.6 (0 -> 0) |
| stump | 60.4 (1 -> 0) | 66.0 ± 1.9 (10 -> 3) | 65.7 ± 0.9 (10 -> 4) | 64.0 (1 -> 0) | 59.7 (10 -> 2) | 57.5 (10 -> 3) |
| **Pass fractions summed (of 7)** | 6 -> 5 | 5.3 -> 4.1 | 5.5 -> 5.2 | 5 -> 4 | 4.3 -> 2.2 | 3.8 -> 1.2 |

Single-genome columns are out of 1, the others out of 10 runs. **Applied criteria (borrowed joint EA):**
- **Transfer does not win:** 2+ points under the scene's own sweep on 1 of 7 scenes (needed 5), and it passes on test views less often (5.3 against 6.0 of 7).
  Wilcoxon against the sweep, Holm over seven: bonsai -4.6 points (p = 0.023), stump +5.6 (p = 0.014), the other five not significant (p = 0.39).
- **Cost argument does not hold:** within 2 points of the scene's own EA on 0 of 7.
- **Control:** the averaged genomes keep 4.2 points fewer than the joint EA on average, so joint evolution adds nothing over averaging single-scene results in size.
  They are 2+ points under the sweep on 6 of 7 scenes and pass test views on 5 of 7 (fail bonsai, room). One genome per scene; repeated with ten averages in Q.

**Secondary and post hoc** (not covered by the criteria):
- Joint CMA-ES does better than joint EA: 2+ points under the sweep on 4 of 7 (counter, bonsai, kitchen, room; room fails the floors), worse than the sweep on bicycle and stump.
- Borrowed weights passed on all unseen views far more often than weights evolved on the scene itself (CMA-ES 5.2 against 1.2 of 7, EA 4.1 against 2.2),
  but only about as often as the scene's own `max` sweep (5.0), and while keeping more Gaussians. The equal-size comparison (P) shows most of that gap was less pruning.
- A joint `max` cutoff applied as it is keeps 60.4 % on the six folds that train on stump (stump sets it); with stump held out, 58.9 %, which misses stump's fitness-view floors.

## Fine-tuning pruned scenes (2026-12-02 and 12-04; one seed per scene)
Study 2 on counter and garden gave a hint; its two readings were then written down for the other five scenes before running them (`docs/archive/analysis_plans.md`).

**O. PSNR against the photos on test views, before -> after 3,000 steps** (fixed mask, no densification; `python -m easplatting.runs.finetune`;
50 and 40 %, SSIM and LPIPS in `finetune/<scene>.json`). EA = the weights of the scene's median-kept main-study EA seed, sweep = `max`, cutoff moved to each size.
"EA 30 % gap" = behind the unpruned scene fine-tuned the same way: PSNR, and how much higher (worse) LPIPS is.

| Scene | unpruned, fine-tuned | EA 30 % | sweep 30 % | EA 20 % | sweep 20 % | EA 30 % gap |
|---|---|---|---|---|---|---|
| bonsai | 32.27 | 29.44 -> 31.97 | 26.78 -> 31.18 | 25.96 -> 31.28 | 24.10 -> 29.79 | 0.30 dB, 3.7 % |
| bicycle | 25.22 | 22.57 -> 25.13 | 23.14 -> 25.13 | 18.18 -> 24.96 | 21.04 -> 24.77 | 0.09 dB, 7.5 % |
| kitchen | 31.16 | 28.66 -> 31.07 | 26.68 -> 30.97 | 25.53 -> 30.77 | 22.84 -> 30.51 | 0.08 dB, 5.8 % |
| room | 31.46 | 30.74 -> 31.32 | 29.89 -> 31.30 | 28.80 -> 31.10 | 27.51 -> 30.93 | 0.14 dB, 2.0 % |
| stump | 26.52 | 24.79 -> 26.51 | 24.87 -> 26.50 | 22.67 -> 26.40 | 22.54 -> 26.24 | 0.01 dB, 4.1 % |
| counter (hint) | 29.03 | 27.86 -> 28.92 | 27.31 -> 28.81 | 25.94 -> 28.58 | 25.18 -> 28.36 | 0.11 dB, 4.2 % |
| garden (hint) | 27.39 | 25.29 -> 27.33 | 24.37 -> 27.19 | 22.75 -> 27.12 | 21.56 -> 26.71 | 0.06 dB, 5.8 % |

**Written readings, on the five new scenes (needed 4 of 5):**
- **Near unpruned: supported, 4 of 5.** At 30 % kept the fine-tuned EA mask is within 0.2 dB of the fine-tuned unpruned scene everywhere but bonsai (0.30). At 20 % the gap is 0.11-0.99 dB.
- **EA over sweep: not supported, 1 of 5:** only bonsai has a 0.1 dB lead after fine-tuning at 3 or more sizes. At 50 % kept the two masks end within 0.06 dB of each other
  on all seven scenes; at 20 % the EA mask leads on all seven (0.17-1.49 dB).

**Descriptive:**
- The PSNR result does not carry over fully to LPIPS: at 30 % it stays 2.0-7.5 % worse than unpruned. On bicycle and stump LPIPS prefers the sweep mask at some sizes where PSNR prefers EA or ties.
- Fine-tuning barely moves the unpruned scenes (-0.08 to +0.04 dB), so the recovery is not just extra training. Against the untouched unpruned scene EA 30 % is 0.02-0.27 dB behind.
- Before fine-tuning the EA mask is not always the better one far below its evolved size (bicycle: 18.18 against 21.04 dB at 20 %).
- One seed per scene, no comparison with published pruning-with-fine-tuning methods. Bonsai's and room's own EA genomes miss 40 / 35 on test views to begin with.

## Pilot: fine-tuning inside the fitness (2026-12-04; counter, 30 % and 20 % kept)
Is an EA that briefly fine-tunes each candidate worth building? Criteria written before each run. 20 masks: the 10 EA weight sets, the `max` sweep, 9 random weight sets;
every 6th train view is never fine-tuned on. `python -m easplatting.runs.finetune_pilot`, `finetune_pilot/counter.json` (30 %), `finetune_pilot/keep20/counter.json` (`--keep 0.2`).

**R. Spearman rank correlation of the held-back train view score with the test PSNR after 3,000 steps** (all 20 masks / 11 non-random), and the readings.

| | 30 % kept | 20 % kept |
|---|---|---|
| no fine-tuning | 0.88 / 0.49 | 0.86 / 0.41 |
| after 200 steps | 0.90 / 0.67 | 0.96 / 0.87 |
| gain from picking by the 200-step score, dB (needed 0.05 and more than the seed range) | 0.00 | -0.00 |
| range of one mask over three seeds, dB | 0.06 | 0.07 |
| range of the 11 non-random masks after 3,000 steps, dB | 0.11 | 0.28 |
| **verdict** | **not worth building** | **not worth building** |

- **A short fine-tune predicts a long one: met at both sizes** (needed 0.8 and 0.6), weakly at 30 %, clearly at 20 %. The correlation over all 20 owes much to the random masks, and the 200-step run is
  the first 200 steps of the 3,000-step one (same seed), so they share some of their path.
- **It adds something: not met at either size.**
- **30 %: little to gain.** With that seed noise, a range of about 0.1 dB over 11 masks is what chance would give. One random weight set ranks first (28.85 dB), within noise of the best EA mask (28.84).
- **20 %: masks do differ** (0.28 dB), but the plain fitness already picks near the best: its choice ends at 28.51 dB, the 200-step choice at 28.51, the best mask at 28.53.
- Limits: one scene. The adds-something reading rests on one top pick; without fine-tuning the ranking among non-random masks is weak (0.41), so another set of masks might pick worse. Counter showed no
  EA / sweep flip before and after fine-tuning at 20 % (O; bicycle did). PSNRs run slightly under table O: fewer training views.

## Follow-ups on the borrowed-weight leads (2026-12-04; 41 / 36)
Criteria written and committed before the runs (`docs/archive/analysis_plans.md`). Same seven scenes the leads came from, so a check, not a test on new data.
`scripts/runs/run_followups.sh`; numbers from `summarize_earn.py`.

**P. At equal size.** The scene's own seed-k genome, and its `max` sweep, with the cutoff moved to keep exactly what borrowed (re-fit) seed k keeps; no search.
Runs passing 40 / 35 on all unseen views, of 10 (in brackets: on test views).

| Scene | CMA-ES kept | borrowed | own, at size | sweep, at size | EA kept | borrowed | own, at size | sweep, at size |
|---|---|---|---|---|---|---|---|---|
| counter | 42.4 | 9 (10) | 9 (10) | 0 (0) | 44.9 | 8 (10) | 10 (10) | 6 (6) |
| bonsai | 47.2 | 9 (9) | 4 (4) | 0 (0) | 48.9 | 6 (6) | 5 (5) | 1 (1) |
| garden | 57.8 | 10 (10) | 10 (10) | 9 (7) | 58.6 | 7 (7) | 8 (8) | 10 (10) |
| bicycle | 59.3 | 10 (6) | 9 (10) | 10 (9) | 59.3 | 9 (8) | 7 (10) | 9 (7) |
| kitchen | 50.1 | 10 (10) | 0 (7) | 0 (0) | 53.0 | 6 (10) | 5 (8) | 4 (4) |
| room | 32.3 | 0 (0) | 0 (0) | 1 (1) | 35.4 | 2 (2) | 0 (0) | 3 (3) |
| stump | 65.7 | 4 (10) | 10 (10) | 10 (10) | 66.0 | 3 (10) | 10 (10) | 10 (10) |
| **Summed (of 7)** | | 5.2 (5.5) | 4.2 (5.1) | 3.0 (2.7) | | 4.1 (5.3) | 4.5 (5.1) | 4.3 (4.1) |

- **Most of the earlier lead was less pruning:** own weights moved to the borrowed size pass 4.2 (CMA-ES) and 4.5 (EA) of 7, up from 1.2 and 2.2 at their own sizes.
- **EA: neither reading is met** (borrowed 4.1, own 4.5, sweep 4.3).
- **CMA-ES: both met, the one against own weights exactly at the threshold** (+1.0, needed +1.0; one run fewer would fail it) and mixed across scenes: bonsai and kitchen carry it, stump reverses it,
  and the worst unseen view is higher for borrowed weights on only 3 of 7 (bonsai, kitchen +10 dB, room). Against the sweep at the same size: +2.2.
  Four readings (two methods, two comparisons), no correction.

**Q. Ten averaged genomes per scene.** Seed k of the other six scenes' own EA genomes averaged, cutoff re-fit.

| Held-out scene | own `max` sweep | averages: % kept | against sweep (Holm p) | pass test / all unseen, of 10 | single average (N) |
|---|---|---|---|---|---|
| counter | 45.7 | 41.9 ± 2.2 | -3.9 (0.014) | 10 / 4 | 40.4 |
| bonsai | 53.5 | 43.6 ± 1.3 | -9.8 (0.014) | 0 / 0 | 42.8 |
| garden | 58.9 | 55.3 ± 2.0 | -3.6 (0.014) | 8 / 8 | 54.6 |
| bicycle | 56.9 | 55.5 ± 2.4 | -1.5 (0.11) | 8 / 5 | 54.5 |
| kitchen | 54.5 | 48.8 ± 1.3 | -5.7 (0.014) | 10 / 8 | 48.0 |
| room | 37.0 | 33.0 ± 2.1 | -4.0 (0.014) | 0 / 0 | 31.9 |
| stump | 60.4 | 64.5 ± 2.2 | +4.0 (0.014) | 10 / 3 | 64.0 |

- **Averaging does not transfer by study 1's rule:** 2+ points under the sweep on 5 of 7 (enough), but test passes summed 4.6 against the sweep's 6.0. All unseen views: 2.8 against 5.0.
- The averages keep 3.4 points fewer than the joint EA and pass less often (test 4.6 against 5.3, unseen 2.8 against 4.1): size traded for passes.

## Reading the run figures
- **`plots.png`:** A best feasible % kept vs evaluations | B every evaluation in the (% kept, mean PSNR) plane | C best genome per run |
  D the same genomes on fitness, all train and test views, and the worst test view.
- **`renders.jpg`** (`python -m easplatting.viz.strip results/<run>`, GPU): unpruned | best EA | importance sweep | opacity sweep, on the EA genome's worst and median test views,
  with renders, error maps and a zoom of the worst window. `images/` has each panel lossless at full resolution with an index (~17 MB per run, published only with `--publish-images`).
- Redo a run's figures without rerunning the search: `python -m easplatting.viz.plot_run results/<run>`.

## Presentation kit
**Story:** (1) prune pretrained 3DGS scenes by evolution, no retraining; (2) opacity / scale / anisotropy thresholds barely beat a 1-D sweep;
(3) an importance score is the big gain, but on 4 genes CMA-ES only ties a sweep; (4) full resolution, a worst-view floor and a safety margin keep results honest;
(5) over 10 per-Gaussian features evolution keeps 2.5-8 points fewer Gaussians than the best single score and holds 40 / 35 on test views in about half the runs,
but on all unseen views only the EA on counter (10 of 10), about half of garden and kitchen with coverage-picked views hold up; not bicycle, room or stump (I, L);
(6) CMA-ES vs EA: CMA-ES keeps 2.4-3.3 points fewer, the EA passes unseen views more often (18 vs 9 of 40; 4 vs 3 of 30 on new scenes), though not compared at equal size; (7) limits: fitness views decide how well it generalizes
(coverage-picked ones helped on bicycle and kitchen), and one bonsai view stays damaged. Photo metrics, size and FPS: K, L, M.
(8) Borrowed weights (N): joint leave-one-scene-out did **not** beat each scene's own sweep as planned. Its two leads were then checked (P, Q): averaged
genomes prune more than the sweep but pass less often; the better view generalization of borrowed weights was mostly less pruning (a marginal, scene-dependent edge remains for CMA-ES). (9) Fine-tuning (O), one seed: at 30 % kept, PSNR comes back to within 0.2 dB of unpruned on 4 of 5 new scenes (LPIPS stays a few % worse);
after fine-tuning the evolved mask beats the sweep mask clearly only at heavy pruning. Fine-tuning inside the search did not pass its pilot (R).

**Have:** `compare.png` (4-gene summary), `runs/*/plots.png`, `runs/*/renders.jpg` and `images/`, the tables above.
**Videos** (not committed): `python -m easplatting.viz.orbit --run <results folder> [--path flythrough]`. Demo: `results/weighted/counter_t41_w36/orbit.mp4` and
`flythrough.mp4` (the EA seed that keeps fewest, not the median one). **Show the flythrough:** it stays near the captured cameras (39.1 dB vs unpruned at its middle
frame); the orbit leaves them, where pruned and unpruned differ far more (28.1 dB at its middle frame). Also rendered: a no-margin bonsai genome (38.2% kept), which damages `DSCF5661`.

**Made (`figures/showcase/`, from `python -m easplatting.viz.showcase`; the genome is the median-kept EA run of the main study, not the best seed):**
- removed-only and error stills: `<scene>/stills_median.jpg`, `stills_worst.jpg` (median and worst test view of that genome)
- steps 100 -> 40% kept: `<scene>/steps.jpg`, and `counter/wipe.html` (open in a browser: wipe + kept slider; one genome's weights, only the cutoff moves)
- evolution animation (best mask per generation): `counter/evolution.gif`, `<scene>/evolution.jpg`
- method race with renders (sweep / random / CMA-ES / EA, median seed each, equal evaluations): `<scene>/race_median.jpg`, `race_worst.jpg`
- half-res vs full-res failure view: `bicycle/halfres_failure.jpg` (the half-res search's worst view at full res: 27.2 dB, a pass at half res)
- cross-scene table with thumbnails, PSNR vs photo and FPS: `cross_scene.jpg`
- per-view PSNR bars on every camera view, fitness / test / other-train coloured: `per_view_psnr.png`
- search curves of the main study (EA / CMA-ES / random against the sweep; no random runs on kitchen, room, stump): `search_curves.png`
- leave-one-scene-out (N): `transfer.png` (every run; hollow = misses 40 / 35 on test views), `<scene>/transfer_median.jpg`, `transfer_worst.jpg` (renders and error maps)
- fine-tuning (`python -m easplatting.viz.plot_earn finetune`; `--paper` adds `<name>_paper.png` without the in-image title): `finetune.png`, `finetune_<scene>.jpg` (bottom row zooms on the region pruning changed most)
- how each step works (`python -m easplatting.viz.explain`, `explain/`): the whole method (`pipeline.png`, `pipeline.gif`), one EA run generation by generation
  (`search_<scene>.gif`), which cameras are searched / held out (`views_<scene>.png`), leave one scene out (`loso.gif`), unpruned -> pruned -> fine-tuned
  (`finetune_<scene>.gif`, zoomed on the most changed region). Rendered (`scripts/runs/run_visuals.sh`): the genome's score blended per pixel next to `max` alone
  (`score_<scene>.jpg`, counter, garden, bicycle; contrast stretched per panel), the cutoff moving (`cutoff_counter.gif`), one genome scored view by view
  (`fitness_counter.gif`), a new camera path (`orbit_counter.gif`). Garden and bicycle GIFs are tracked as smaller copies (`*_small.gif`, `explain small`); full size in `results/showcase/explain/` (not tracked, ~12 MB a scene).
- pruned `.ply` for a web viewer: only exported (`results/showcase/counter_ga_pruned.ply`, 125 MB, git-ignored; 505,750 of 1,197,099 Gaussians). Not hosted: open it in any
  splat viewer (e.g. drag it into SuperSplat in a browser, nothing uploaded) or `python -m easplatting.viz.viewer`. Evolution GIF and wipe page are kept for counter only.
Label every figure with resolution and floors.
