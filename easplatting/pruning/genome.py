"""genome.py — turn a genome (3 or 4 numbers in [0, 1]) into pruning thresholds."""

import numpy as np


def decode(genome, bounds, dead_zone=0.05):
    # genome: fractions of the log10 ranges in bounds, 4th gene is importance
    # returns thresholds for thresholds.keep_mask

    # map each gene onto its log10 range
    min_opacity, max_scale, max_anisotropy = [
        10 ** (low + gene * (high - low)) for gene, (low, high) in zip(genome, bounds)
    ]

    # off zones: the outer 5% of a range removes nothing
    if genome[0] <= dead_zone:
        min_opacity = 0.0
    if genome[1] >= 1 - dead_zone:
        max_scale = np.inf
    if genome[2] >= 1 - dead_zone:
        max_anisotropy = np.inf
    thresholds = (min_opacity, max_scale, max_anisotropy)

    # importance is linear: remove the lowest fraction, off at the bottom
    if len(genome) > 3:
        min_importance = 0.0 if genome[3] <= dead_zone else float(genome[3])
        thresholds += (min_importance,)
    return thresholds
