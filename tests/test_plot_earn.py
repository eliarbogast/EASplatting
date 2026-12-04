"""the search curve helper and the fine-tuning readings."""

import importlib.util
from pathlib import Path

import numpy as np

from easplatting.viz.plot_earn import best_so_far


def test_best_so_far_counts_only_feasible_genomes():
    rows = [
        dict(eval=1, kept=0.2, fitness=-1001.0),
        dict(eval=2, kept=0.6, fitness=0.4),
        dict(eval=3, kept=0.7, fitness=0.3),
        dict(eval=4, kept=0.5, fitness=0.5),
    ]
    curve = best_so_far(rows[::-1])
    assert np.isnan(curve[0])
    assert curve[1:].tolist() == [60.0, 60.0, 50.0]


def test_the_fine_tuning_readings():
    path = Path(__file__).parents[1] / "scripts" / "runs" / "summarize_earn.py"
    spec = importlib.util.spec_from_file_location("summarize_earn", path)
    summary = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(summary)

    def run(psnr):
        return dict(after=dict(psnr=psnr, ssim=0.9, lpips=0.2))

    runs = dict(unpruned=run(29.0))
    for keep, ga, sweep in ((50, 29.0, 29.0), (40, 28.95, 28.8), (30, 28.8, 28.6)):
        runs[f"ga_{keep}"], runs[f"sweep_{keep}"] = run(ga), run(sweep)
    runs["ga_20"], runs["sweep_20"] = run(28.5), run(28.4)
    row = summary.finetune_readings(dict(runs=runs))
    assert row["near"] and row["ahead"]  # 0.2 behind passes, 3 of 4 leads of 0.1
    runs["ga_30"] = run(28.75)
    row = summary.finetune_readings(dict(runs=runs))
    assert not row["near"] and row["ahead"]
    runs["sweep_30"] = run(28.7)
    assert not summary.finetune_readings(dict(runs=runs))["ahead"]
