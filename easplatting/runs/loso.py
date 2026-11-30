"""loso.py — leave-one-scene-out transfer of the weighted-feature genome.

    python -m easplatting.runs.loso --held-out bonsai --seeds 10

Evolve on three scenes (all must meet both floors), then apply to the fourth:
zero_shot (genome as it is) and calibrated (only the cutoff re-fit on its fitness views).
"sweep" transfers a single cutoff on "max" as the 1-D baseline.
The held-out scene still needs its own features from its train views.
Writes results/loso/<held out>/; finished runs are skipped.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from easplatting.runs.experiment import Log
from easplatting.runs.weighted import (
    FEATURES,
    SCENES,
    add_search_arguments,
    evaluate_mask,
    finished_runs,
    make_eval_sets,
    make_sweep_mask,
    make_weighted_mask,
    prepare_scene,
    run_list,
    run_tag,
    save_run,
    scene_fitness,
    search,
)


def make_joint_fitness(fitness_functions):
    # fitness_functions: one per training scene, all taking the same genome
    def fitness_function(genome):
        results = [fit(genome) for fit in fitness_functions]
        fitness, kept, psnr = (list(values) for values in zip(*results))

        # feasible only if every scene is, otherwise the worst shortfall counts
        if min(fitness) >= 0:
            joint = float(np.mean(fitness))
        else:
            joint = min(fitness)
        return joint, float(np.mean(kept)), float(np.mean(psnr))

    return fitness_function


def calibrate_cutoff(fit, genome, steps=12):
    # largest cutoff (the last gene) that still meets the floors, by bisection
    genome = np.array(genome, dtype=float)
    low, high = 0.0, 1.0
    for _ in range(steps):
        genome[-1] = (low + high) / 2
        if fit(genome)[0] >= 0:
            low = genome[-1]
        else:
            high = genome[-1]
    genome[-1] = low
    return genome


def floors_held(row, name, tau, worst_tau, tolerance=0.02):
    mean_ok = row[f"{name}_psnr"] >= tau - tolerance
    return mean_ok and row[f"{name}_worst"] >= worst_tau - tolerance


def mask_builder(method, ctx):
    if method == "sweep":
        return make_sweep_mask(ctx["ranks"])
    return make_weighted_mask(ctx["ranks"])


def train(args, scene_names, todo):
    # evolve on the training scenes, only these are on the gpu
    scenes = [
        prepare_scene(name, args.views, args.tau, args.worst_tau)
        for name in scene_names
    ]
    trained = []
    for method, seed in todo:
        genome_length = 1 if method == "sweep" else len(FEATURES) + 1
        joint = make_joint_fitness(
            [scene_fitness(ctx, mask_builder(method, ctx)) for ctx in scenes]
        )
        fit = Log(joint, method, seed)
        start = time.perf_counter()
        search(method, fit, genome_length, args.evals, seed)
        best = max(fit.rows, key=lambda row: row["fitness"])
        run = dict(
            method=method,
            seed=seed,
            evals=len(fit.rows),
            seconds=round(time.perf_counter() - start, 1),
            feasible=best["fitness"] >= 0,
            genome=best["genome"],
            train_kept=best["kept"],
        )
        trained.append((run, fit.rows))
        print(
            f"train {method:>6} seed {seed}: mean kept {100 * best['kept']:5.1f}%"
            f"  {run['seconds']}s",
            flush=True,
        )
    return trained


def transfer(args, ctx, eval_sets, run):
    # apply a trained genome to the unseen scene
    mask_function = mask_builder(run["method"], ctx)
    fit = scene_fitness(ctx, mask_function)
    genomes = dict(
        zero_shot=np.array(run["genome"]),
        calibrated=calibrate_cutoff(fit, run["genome"]),
    )
    for name, genome in genomes.items():
        row = evaluate_mask(ctx, mask_function(genome), eval_sets)
        row["genome"] = [round(float(g), 5) for g in genome]
        for views in ("fit", "test"):
            row[f"{views}_ok"] = floors_held(row, views, args.tau, args.worst_tau)
        run[name] = row
    return run


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--held-out", required=True, choices=SCENES)
    add_search_arguments(parser)
    args = parser.parse_args()
    out = Path(args.out or f"results/loso/{args.held_out}{run_tag(args)}")
    out.mkdir(parents=True, exist_ok=True)

    runs = finished_runs(out)
    done = {(run["method"], run["seed"]) for run in runs}
    todo = [run for run in run_list(args.methods, args.seeds) if run not in done]
    if not todo:
        return

    # train a seed's methods together to load scenes once
    seeds = sorted({seed for _, seed in todo})
    train_names = [name for name in SCENES if name != args.held_out]
    for seed in seeds:
        trained = train(args, train_names, [run for run in todo if run[1] == seed])
        torch.cuda.empty_cache()

        ctx = prepare_scene(args.held_out, args.views, args.tau, args.worst_tau)
        eval_sets = make_eval_sets(ctx)
        for run, rows in trained:
            runs.append(transfer(args, ctx, eval_sets, run))
            save_run(out, args, runs, rows)
            for name in ("zero_shot", "calibrated"):
                row = run[name]
                print(
                    f"{args.held_out} {run['method']:>6} seed {seed} {name:>10}:"
                    f" kept {100 * row['kept']:5.1f}%  test {row['test_psnr']:5.2f}"
                    f" (worst {row['test_worst']:5.2f})  floors held: {row['fit_ok']}",
                    flush=True,
                )
        del ctx, eval_sets
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
