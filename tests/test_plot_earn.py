"""the search curve helper."""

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
