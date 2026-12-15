# Writeup figures and captions

Draft captions for the final writeup; paths are relative to `figures/`. Numbers come from the tables in [`README.md`](README.md) (A-M), [`FOLLOWUPS.md`](FOLLOWUPS.md) (N-R) and [`archive/README.md`](archive/README.md) (E-H)
(the letters in brackets point to them and are not for the writeup). "EA" is our genetic algorithm (mutation, tournament selection,
elitism); CMA-ES is reported by name. `python -m easplatting.viz.plot_earn curves transfer finetune --paper` writes the `_paper` copies.

Shared terms to define once in the text, so captions can stay short:
quality = PSNR of the pruned render against the unpruned render; % kept = share of Gaussians left;
search floors 41 / 36 dB = mean / worst-view quality required on the 32 fitness views; pass = at least 40 / 35 dB on views the search never saw.
All renders are full resolution (Mip-NeRF 360, `images_4` outdoor, `images_2` indoor).

---

## Main text

**Figure 1 — Method overview** (`showcase/explain/pipeline.png`)
Post-hoc pruning of a pretrained 3D Gaussian Splatting scene by evolution, with no retraining. (1) A pretrained scene (counter shown).
(2) Each Gaussian is described by 10 features, each converted to a percentile rank. (3) A genome holds one weight per feature and a cutoff:
the weighted sum scores every Gaussian and the cutoff sets which are kept (the weights shown are the median-kept EA run on counter, 42 % kept).
(4) The pruned scene is rendered on 32 fitness views and compared with the unpruned render; a genome is feasible if the mean is at least 41 dB
and the worst view at least 36 dB. (5) The EA (a genetic algorithm: 32 parents, 64 children, tournament selection, elitism, 20 generations = 1,312 evaluations)
keeps the smallest feasible genome. (6) The final genome is checked on views the search never saw (pass: mean ≥ 40, worst ≥ 35 dB).

**Figure 2 — Which cameras the search sees** (`showcase/explain/views_counter.png`)
The 240 cameras of the counter scene seen from above, with viewing directions. Blue: the 32 fitness views the search renders.
Orange: the 30 test views (every 8th camera in name order), held out for reporting. Gray: the other 178 training views, which the search never renders;
together with the test views they form the "all unseen" set used in Fig. 4.

**Figure 3 — Search progress on seven scenes** (`showcase/search_curves.png`; without the in-image title: `showcase/search_curves_paper.png`)
Smallest feasible % kept found so far against the number of fitness evaluations (lower is better); lines are the median over seeds, bands the range over seeds
(CMA-ES and EA 10 seeds, random search 5; no random runs on kitchen, room and stump). Dashed: the best 1-D sweep over a single feature (`max`, the largest blend weight
of a Gaussian in any view). Both evolutionary methods end below the sweep on every scene, and CMA-ES ends below the EA on every scene
(by 2.4–3.3 points on the first four, Mann–Whitney, Holm p ≤ 0.0022). These are fitness-view results; Fig. 4 shows how they hold on unseen views. [A, L]

**Figure 4 — Quality on every camera view** (`showcase/per_view_psnr.png`)
PSNR against the unpruned render on every camera of each scene, for the median-kept EA genome (bars) and the 1-D `max` sweep (dots), which keeps more Gaussians on every scene.
Bar colour: fitness view (blue), test view (orange), other training view never rendered by the search (gray). Red dashed: the 35 dB worst-view floor.
The floor holds on the fitness views by construction, but a few unseen views fall below it, often neighbouring frames (bicycle, kitchen, room; bonsai's damaged test view around index 97).
Over all runs, EA genomes pass both floors on every unseen view in 18 of 40 runs on the first four scenes and 4 of 30 on the three new scenes,
against 25 of 40 and 18 of 30 on the test views alone. [I, L]

**Figure 5 — What pruning removes** (`showcase/counter/stills_median.jpg`, `showcase/bonsai/stills_worst.jpg`)
(a) Counter, its median test view: unpruned render (1,197,099 Gaussians), the EA genome keeping 42.2 % (41.2 dB against unpruned), a render of only the
57.8 % of Gaussians it removed, and the error against the unpruned render ×5. The removed Gaussians are spread over the whole scene (bright fragments on the bowl, mitt and tray),
and the remaining error sits mostly on edges. (b) Bonsai, the EA genome's worst test view (`DSCF5661`, 34.6 dB, below the 35 dB floor): the damage is visible in the window
and around the desk. All 10 CMA-ES seeds fall below 35 dB on this view (mean 32.4 dB), and the `sum` sweep fails it too, so the failure is not specific to evolution. [D]

**Figure 6 — Pruned scenes, size and speed** (`showcase/cross_scene.jpg`)
Unpruned and pruned renders of one test view per scene, for the median-kept EA seed. PSNR is against the photographs on all test views; FPS is the median single-view render
time on one RTX 5070 Ti. At 31–59 % kept the scenes lose 0.06–0.64 dB against the photographs and render 1.24–1.71× faster; the file shrinks in proportion to the Gaussians removed
(1.7–3.1× over the EA's 10 seeds). [K, L, M]

**Figure 7 — Leave one scene out** (`showcase/transfer.png`; without the in-image title: `showcase/transfer_paper.png`)
Weights evolved jointly on six scenes and applied to the seventh, with only the cutoff re-fit (12 evaluations). Each point is one run; hollow points miss 40 / 35 dB on that scene's test views.
Compared are the held-out scene's own 1-D sweep (black), borrowed EA and CMA-ES weights (10 seeds each), the average of the other six scenes' own EA genomes (square),
and the scene's own EA genomes (gray). Borrowed weights are 2 or more points below the scene's own sweep on only 1 of 7 scenes (the pre-registered criterion needed 5),
so transfer does not beat a per-scene sweep. [N]

**Figure 8 — Fine-tuning pruned scenes** (`showcase/finetune.png`; without the in-image title: `showcase/finetune_paper.png`)
Test PSNR against the photographs before (dashed) and after (solid) 3,000 steps of fine-tuning with a fixed mask, at 20–50 % kept, for the EA weights (blue) and the `max` sweep (orange);
one seed per scene. At 30 % kept the fine-tuned EA mask is within 0.2 dB of the equally fine-tuned unpruned scene on 4 of the 5 scenes tested after the plan was written (bonsai 0.30 dB).
After fine-tuning the EA mask leads the sweep mask on all seven scenes at 20 % kept (0.17–1.49 dB), but the two end within 0.06 dB at 50 %. [O]

**Figure 9 — Fine-tuning recovers detail** (`showcase/finetune_bonsai.jpg`)
Bonsai, one test view: photograph, unpruned render, the EA mask at 20 % kept, and the same mask after 3,000 fine-tuning steps; the bottom row zooms on the region pruning changed most.
Over the test views the pruned scene goes from 25.96 to 31.28 dB against the photographs (unpruned, fine-tuned: 32.27 dB). [O]

---

## Appendix / optional

**Figure A1 — One genome, cutoff moved** (`showcase/counter/steps.jpg`)
Counter, median test view: one EA genome's weights with only the cutoff moved, from 100 % to 40 % kept; the last panel is the genome's own cutoff (42 % kept, 41.2 dB against unpruned).
Quality falls smoothly (60.0 dB at 80 %, 46.0 dB at 50 %, 40.1 dB at 40 %), and the change is hard to see by eye until about 40 %.

**Figure A2 — What the genome scores** (`showcase/explain/score_counter.jpg`)
Counter, median test view: each Gaussian's evolved score, blended per pixel (yellow high, purple low), next to the `max` feature alone, and the pruned render at 42.2 % kept.
Contrast is stretched per panel, so colours compare within a panel only.

**Figure A3 — Methods on one view** (`showcase/counter/race_median.jpg`)
Counter, median test view: the median-kept run of each method at equal evaluations: 1-D sweep 45.7 %, random 49.3 %, CMA-ES 39.0 %, EA 42.2 % kept, with errors ×5 against unpruned.
At this size the differences are barely visible.

**Figure A4 — Why full resolution** (`showcase/bicycle/halfres_failure.jpg`)
Bicycle, a training view rendered at full resolution, for the early 4-gene genome. Searched with half-resolution views and scores, the genome keeps 53.3 % and looks feasible,
but at full resolution this view drops to 27.2 dB; searched at full resolution it keeps 56.2 % and holds 40.3 dB. Half resolution over-reports quality outdoors (up to 13 points kept). [G]

Left out: `archive/compare.png` (4-gene history, nine panels of mostly half-res settings; table G says it better), `evolution.jpg/gif`, `transfer_*.jpg`, `race_worst.jpg`,
the GIFs and videos (presentation only).

---

## Regenerating these images (on the machine with `results/` and the GPU)
Regenerated with "EA" labels and the two `_paper` copies on 2026-12-15 by:
```bash
python -m easplatting.viz.plot_earn curves transfer --paper    # search_curves_paper.png, transfer_paper.png
python -m easplatting.viz.plot_earn curves transfer            # search_curves.png, transfer.png (titled)
python -m easplatting.viz.showcase stills race halfres --scene counter bonsai bicycle   # GPU, through gpu-run
```
