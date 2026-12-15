# How to measure fitness (assessment, 2026-11-11)

Moved out of `docs/EA_PLAN.md` on 2026-12-15; paths as they were then.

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
