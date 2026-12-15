# Archive

History only; nothing here is kept up to date. The working docs are one level up; the doc map is in the top-level `README.md`.

| File | What it is | Archived |
|---|---|---|
| [`bring_up/`](bring_up/README.md) | First real-GPU runs (bonsai vs NerfBaselines, truck vs gsplat's trainer), the fixes made during bring-up, raw `report.json` / per-view CSVs | 2026-11-02 |
| [`vacc.md`](vacc.md) | UVM VACC cluster notes (SLURM, partitions); written from public docs, never verified on the cluster | 2026-11-17 |
| [`ea_test.md`](ea_test.md) | The first end-to-end EA run on bonsai (Areeb's draft, `run_ea`), superseded by `python -m easplatting.runs.experiment` | 2026-11-18 |
| [`ea_plan_2026-11.md`](ea_plan_2026-11.md) | Early EA-plan material: the 17 open questions with today's answers, the parked decisions, the first prototype's findings | 2026-11-19 |
| [`ea_plan_2026-11-30.md`](ea_plan_2026-11-30.md) | The EA plan before the 2026-11-30 cleanup (longer status, finished next steps, old ideas list) | 2026-11-30 |
| [`figures_notes_2026-11-30.md`](figures_notes_2026-11-30.md) | Longer notes on the run figures and the fuller presentation kit | 2026-11-30 |
| [`run_weighted.sh`](run_weighted.sh) | All scenes, all methods, 10 seeds; superseded by `scripts/runs/run_main_plan.sh` | 2026-11-30 |
| [`figures_2026-12-01.md`](figures_2026-12-01.md) | Results doc while 40 / 35 was still the main setting (tables lettered differently) | 2026-12-01 |
| [`ea_plan_2026-12-01.md`](ea_plan_2026-12-01.md) | EA plan before adopting 41 / 36 and condensing the budget and fitness sections | 2026-12-01 |
| [`figures_2026-12-01_test_views.md`](figures_2026-12-01_test_views.md) | Results doc when "passes" counted test views only (before the all-unseen-views check, photo metrics and new scenes) | 2026-12-01 |
| [`analysis_plans.md`](analysis_plans.md) | Pre-run analysis plans and success criteria: GA vs CMA-ES, the two "earn its place" studies, their follow-ups and the later fine-tuning runs | 2026-12-04 |
| [`loso_four_scenes.md`](loso_four_scenes.md) | The preliminary four-scene leave-one-scene-out at 40 / 35 (old table H), superseded by the seven-scene one | 2026-12-04 |
| [`fitness_assessment_2026-11-11.md`](fitness_assessment_2026-11-11.md) | What PSNR / SSIM / LPIPS against the unpruned render mean for pruning (bonsai), and why PSNR alone is enough in the loop | 2026-12-15 |
| [`ea_plan_2026-12-15.md`](ea_plan_2026-12-15.md) | The EA plan before it was reorganized around the main experiment (longer fitness section, logging ideas, open questions since answered) | 2026-12-15 |
