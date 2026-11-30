"""thresholds.py — pruning genes as threshold -> keep-mask logic (CPU).

Keep: opacity >= min, max scale <= max, anisotropy <= max, importance rank >= min.
"Off" (0 / inf) must be exactly reachable: the anisotropy slider's end is not off.
"""

import math

import torch


def gene_stats(act, importance=None):
    # per-Gaussian quantities; importance is stored as a percentile rank
    smax, smin = act["scales"].amax(-1), act["scales"].amin(-1)
    stats = dict(
        opacity=act["opacities"],
        max_scale=smax,
        anisotropy=smax / smin.clamp(min=1e-12),
    )
    if importance is not None:
        rank = torch.empty(len(importance), device=importance.device)
        rank[importance.argsort()] = torch.arange(
            len(importance), device=importance.device, dtype=torch.float32
        )
        stats["importance"] = rank / len(importance)
    return stats


def _quantile(t, q, max_n=1_000_000):
    # torch.quantile with a stride subsample (it refuses tensors of more than ~16M elements).
    return float(torch.quantile(t.float()[:: max(1, len(t) // max_n)], q))


def slider_bounds(stats, margin=0.01):
    # log10 ranges from the scene; anisotropy stops at the 99.9th percentile
    lg = lambda t: torch.log10(t.clamp(min=1e-12))
    op, ms, an = lg(stats["opacity"]), lg(stats["max_scale"]), lg(stats["anisotropy"])
    return dict(
        min_opacity=(float(op.min()) - margin, math.log10(0.5)),
        max_scale=(_quantile(ms, 0.5), float(ms.max()) + margin),
        max_anisotropy=(0.0, _quantile(an, 0.999) + margin),
    )


def keep_mask(stats, min_opacity, max_scale, max_anisotropy, min_importance=0.0):
    # thresholds are activated linear values; min_importance 0 is off
    mask = (
        (stats["opacity"] >= min_opacity)
        & (stats["max_scale"] <= max_scale)
        & (stats["anisotropy"] <= max_anisotropy)
    )
    if min_importance > 0:
        mask &= stats["importance"] >= min_importance
    return mask
