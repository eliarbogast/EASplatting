"""the weighted-feature genome and leave-one-scene-out plumbing, on CPU."""

import numpy as np
import torch

from easplatting.runs.loso import calibrate_cutoff, make_joint_fitness
from easplatting.runs.weighted import (
    FEATURES,
    make_sweep_mask,
    make_weighted_mask,
    percentile_rank,
    run_list,
)


def random_ranks(count=1000):
    torch.manual_seed(0)
    columns = [percentile_rank(torch.rand(count)) for _ in FEATURES]
    return torch.stack(columns, dim=1)


def test_all_weight_on_max_is_the_1d_sweep():
    ranks = random_ranks()
    genome = np.full(len(FEATURES) + 1, 0.5)  # 0.5 is a weight of zero
    genome[FEATURES.index("max")] = 1.0
    genome[-1] = 0.4
    weighted = make_weighted_mask(ranks)(genome)
    assert torch.equal(weighted, make_sweep_mask(ranks)([0.4]))
    genome[-1] = 0.0  # the off zone keeps everything
    assert make_weighted_mask(ranks)(genome).all()


def test_joint_fitness_needs_every_scene_to_be_feasible():
    good = lambda genome: (0.6, 0.4, 42.0)
    better = lambda genome: (0.8, 0.2, 44.0)
    bad = lambda genome: (-1002.0, 0.1, 38.0)
    fitness, kept, psnr = make_joint_fitness([good, better])(None)
    assert np.isclose(fitness, 0.7) and np.isclose(kept, 0.3) and psnr == 43.0
    assert make_joint_fitness([good, bad, better])(None)[0] == -1002.0


def test_calibration_finds_the_largest_feasible_cutoff():
    fit = lambda genome: (1.0 if genome[-1] <= 0.37 else -1001.0, 0.0, 0.0)
    genome = calibrate_cutoff(fit, [0.2, 0.9, 0.8])
    assert genome[:2].tolist() == [0.2, 0.9]
    assert 0.369 < genome[-1] <= 0.37


def test_run_list_runs_the_sweep_once():
    assert run_list("sweep,ga", 2) == [("sweep", 0), ("ga", 0), ("ga", 1)]
