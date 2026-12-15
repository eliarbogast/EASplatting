# Presentation and writeup figures

What is in this folder and how it was made. The figures picked for the writeup, with captions and the commands that regenerate them:
[`../CAPTIONS.md`](../CAPTIONS.md). The tables they come from: [`../README.md`](../README.md). Pruning videos: [`docs/RENDERS.md`](../../docs/RENDERS.md).

## Story for the talk
**Story** (letters are tables: A-M in [`../README.md`](../README.md), N-R in [`../FOLLOWUPS.md`](../FOLLOWUPS.md), E-H in [`../archive/`](../archive/README.md)): (1) prune pretrained 3DGS scenes by evolution, no retraining; (2) opacity / scale / anisotropy thresholds barely beat a 1-D sweep;
(3) an importance score is the big gain, but on 4 genes CMA-ES only ties a sweep; (4) full resolution, a worst-view floor and a safety margin keep results honest;
(5) over 10 per-Gaussian features evolution keeps 2.5-8 points fewer Gaussians than the best single score and holds 40 / 35 on test views in about half the runs,
but on all unseen views only the EA on counter (10 of 10), about half of garden and kitchen with coverage-picked views hold up; not bicycle, room or stump (I, L);
(6) CMA-ES vs EA: CMA-ES keeps 2.4-3.3 points fewer, the EA passes unseen views more often (18 vs 9 of 40; 4 vs 3 of 30 on new scenes), though not compared at equal size; (7) limits: fitness views decide how well it generalizes
(coverage-picked ones helped on bicycle and kitchen), and one bonsai view stays damaged. Photo metrics, size and FPS: K, L, M.
(8) Borrowed weights (N): joint leave-one-scene-out did **not** beat each scene's own sweep as planned. Its two leads were then checked (P, Q): averaged
genomes prune more than the sweep but pass less often; the better view generalization of borrowed weights was mostly less pruning (a marginal, scene-dependent edge remains for CMA-ES). (9) Fine-tuning (O), one seed: at 30 % kept, PSNR comes back to within 0.2 dB of unpruned on 4 of 5 new scenes (LPIPS stays a few % worse);
after fine-tuning the evolved mask beats the sweep mask clearly only at heavy pruning. Fine-tuning inside the search did not pass its pilot (R).

**Older figures:** the 4-gene `compare.png`, `runs/*/plots.png`, `runs/*/renders.jpg` and `images/` are in [`../archive/`](../archive/README.md).

## Videos
**Videos** (not committed): `python -m easplatting.viz.orbit --run <results folder> [--path flythrough]`. Demo: `results/weighted/counter_t41_w36/orbit.mp4` and
`flythrough.mp4` (the EA seed that keeps fewest, not the median one). **Show the flythrough:** it stays near the captured cameras (39.1 dB vs unpruned at its middle
frame); the orbit leaves them, where pruned and unpruned differ far more (28.1 dB at its middle frame). Also rendered: a no-margin bonsai genome (38.2% kept), which damages `DSCF5661`.

## What is here

**Made (from `python -m easplatting.viz.showcase`; the genome is the median-kept EA run of the main study, not the best seed):**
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
