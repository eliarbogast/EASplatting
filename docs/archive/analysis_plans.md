# Analysis plans, as written before their runs

Moved out of `../EA_PLAN.md` once run and applied; the text is unchanged. Results: `../../figures/README.md`.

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
**Run and applied 2026-12-04; results in `figures/README.md`, tables P and Q.**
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

## Analysis plan: fine-tuning on five more scenes (written 2026-12-04, before the runs)
**Run and applied 2026-12-04; results in `figures/README.md`, table O.**
Does the hint from table O (counter, garden) hold on bonsai, bicycle, kitchen, room and stump? Only these five count; the two that gave the hint do not.
- **Setting, as study 2 (frozen):** median-kept main-study GA seed's weights and the `max` sweep, cutoff moved to keep 50 / 40 / 30 / 20 %, plus the unpruned scene; 3,000 steps, fixed mask,
  scored against the photos on test views. One seed per scene. `scripts/runs/run_finetune_more.sh` -> `figures/finetune/<scene>.json`.
- **Reading 1 (near unpruned):** holds on a scene if the fine-tuned GA mask at 30 % kept is within 0.2 dB PSNR of the unpruned scene fine-tuned the same way. Supported if it holds on at least 4 of 5.
- **Reading 2 (GA over sweep):** holds on a scene if the GA mask ends at least 0.1 dB above the sweep mask at 3 or more of the 4 sizes. Supported if it holds on at least 4 of 5.
- **Secondary, descriptive:** the same 30 % and 20 % gaps in SSIM and LPIPS (reading 1 is about PSNR only).
- **Known before running:** bonsai's and room's own GA genomes miss 40 / 35 on test views, so recovery there says nothing about the search floors.

## Analysis plan: pilot for fine-tuning inside the fitness (written 2026-12-04, before the run)
**Run and applied 2026-12-04; results in `figures/README.md`, table R.**
Is it worth building a GA whose fitness fine-tunes each candidate briefly? `easplatting/runs/finetune_pilot.py`, queued by `scripts/runs/run_finetune_pilot.sh`.
- **Setting:** counter, 30 % kept. 20 masks: the 10 main-study GA weight sets, the `max` sweep and 9 random weight sets (generator seed 0). Every 6th train view is a selection view, never fine-tuned on.
  PSNR against the photos: selection views after 0 and 200 steps (what a fitness would see), test views after 3,000 steps (what we care about).
- **Reading 1 (a short fine-tune predicts a long one):** Spearman between the 200-step and 3,000-step scores at least 0.8 over all 20 and at least 0.6 over the 11 non-random masks.
- **Reading 2 (it adds something):** the mask with the best 200-step score ends at least 0.05 dB above the mask with the best 0-step score after 3,000 steps, and by more than the range of one mask fine-tuned with three seeds.
- **Worth building only if both hold.** Reported too: the same correlations for the 0-step score, and the 3,000-step spread over the non-random masks (room to gain). One scene, one size: decides only whether to build it.

## Analysis plan: the fine-tuning pilot at 20 % kept (written 2026-12-04, before the run)
**Run and applied 2026-12-04; results in `figures/README.md`, table R.**
The 30 % pilot (R) left 20 % open: there the GA mask still led the sweep after fine-tuning (O).
- **Setting:** as the 30 % pilot, only the size changes. `python -m easplatting.runs.finetune_pilot --scene counter --keep 0.2 --out figures/finetune_pilot/keep20`.
- **Readings and verdict:** unchanged (a short fine-tune predicts a long one; it adds something; worth building only if both hold).
- **Decision:** both hold: fine-tuning inside the fitness is worth building for heavy pruning, and comparing schedules comes next. Otherwise: drop it and fine-tune finals only.
- **Known limits:** the random masks will likely carry the all-20 correlation, so the 11 non-random one matters. Counter showed no GA / sweep ranking flip at 20 % in O (bicycle did),
  so "not met" here does not settle bicycle. One scene, one size.
