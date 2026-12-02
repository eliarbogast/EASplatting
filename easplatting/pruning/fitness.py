"""fitness.py — feasibility-first fitness for pruning genomes."""

import numpy as np
import torch

from easplatting.pruning.genome import decode
from easplatting.scene.gs_loader import prune
from easplatting.scene.metrics import psnr_fast
from easplatting.scene.render import render_views
from easplatting.pruning.thresholds import keep_mask


class Individual:

    def __init__(self, fitness_function, genome_length):
        self.genome = np.random.rand(genome_length)
        self.fitness_function = fitness_function
        self.fitness = 0
        self.kept = 1.0
        self.psnr = 0.0

    def eval_fitness(self):
        self.fitness, self.kept, self.psnr = self.fitness_function(self.genome)


def make_fitness_function(
    scene,
    stats,
    bounds,
    cameras,
    baselines,
    tau,
    worst_tau=None,
):
    # the genome is decoded into thresholds
    def mask_function(genome):
        return keep_mask(stats, *decode(genome, bounds))

    return make_mask_fitness(scene, mask_function, cameras, baselines, tau, worst_tau)


def make_mask_fitness(
    scene,
    mask_function,
    cameras,
    baselines,
    tau,
    worst_tau=None,
    batch_size=None,
):
    # batch_size: render and score this many views at a time to save gpu memory,
    # the images are never all held at once and baselines may stay on the cpu
    # mask_function(genome) -> keep-mask, so any genome encoding works
    # tau: mean PSNR floor vs the unpruned renders, worst_tau: worst view floor
    # returns fitness_function(genome) -> (fitness, kept, mean PSNR)
    def fitness_function(genome):
        mask = mask_function(genome)
        kept = mask.sum().item() / mask.numel()
        if mask.sum() < 1000:  # degenerate, skip rendering
            return -999999.0, kept, 0.0

        pruned = prune(scene, mask)
        if batch_size is None:
            views = psnr_fast(render_views(pruned, cameras), baselines, max_db=60)
        else:
            scores = []
            for start in range(0, len(cameras), batch_size):
                chunk = list(range(start, min(start + batch_size, len(cameras))))
                images = render_views(pruned, cameras, chunk, batch_size=batch_size)
                target = baselines[start : start + len(chunk)].to(images.device)
                scores.append(psnr_fast(images, target, max_db=60))
            views = torch.cat(scores)
        psnr = views.mean().item()
        shortfall = tau - psnr
        if worst_tau is None:
            shortfall = max(shortfall, 0.0)
        else:
            shortfall = max(shortfall, worst_tau - views.min().item())

        # feasible: fewer Gaussians is better
        if shortfall <= 0:
            return 1.0 - kept, kept, psnr
        # infeasible: always worse than feasible
        return -1000.0 - shortfall, kept, psnr

    return fitness_function


def make_objective_function(scene, stats, bounds, cameras, baselines):
    # objective_function(genome) -> (kept, mean PSNR, worst PSNR, share), unconstrained
    # share: fraction of the removed Gaussians that the importance gene removes

    def objective_function(genome):
        thresholds = decode(genome, bounds)
        mask = keep_mask(stats, *thresholds)
        kept = mask.sum().item() / mask.numel()
        if mask.sum() < 1000:  # degenerate, skip rendering
            return kept, 0.0, 0.0, 0.0
        rendered = render_views(prune(scene, mask), cameras)
        views = psnr_fast(rendered, baselines, max_db=60)

        share = 0.0
        if len(thresholds) > 3 and thresholds[3] > 0:
            removed = ~mask
            by_importance = (stats["importance"] < thresholds[3]) & removed
            share = by_importance.sum().item() / max(removed.sum().item(), 1)
        return kept, views.mean().item(), views.min().item(), share

    return objective_function
