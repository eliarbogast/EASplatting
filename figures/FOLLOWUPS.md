# Results: follow-up studies

Two studies run after [the main experiment](README.md), both at 41 / 36: borrowing weights from other scenes (N, then its two leads checked in P and Q),
and fine-tuning after pruning (O, then fine-tuning inside the fitness, R). Terms as in [`README.md`](README.md). Their plans and criteria were written
before the runs: [`docs/archive/analysis_plans.md`](../docs/archive/analysis_plans.md). Commands: `scripts/runs/run_earn.sh`, `run_followups.sh`,
`run_finetune_more.sh`, `run_finetune_pilot.sh`; numbers from `scripts/runs/summarize_earn.py`.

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
