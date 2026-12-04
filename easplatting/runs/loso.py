"""loso.py — leave-one-scene-out transfer of the weighted-feature genome.

    python -m easplatting.runs.loso --held-out bonsai --seeds 10

Evolve on three scenes (all must meet both floors), then apply to the fourth:
--all-scenes trains on the other six of seven scenes (folder suffix _7s); the method "mean"
averages the training scenes' own GA genomes instead of searching, and "mean_seed"
averages only seed k of each training scene, so every seed is a different average.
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
    NEW_SCENES,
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


AVERAGES = ("mean", "mean_seed")  # transfer methods without a search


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
    for ctx in scenes:
        ctx["batch_size"] = args.batch_size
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
            peak_gb=(
                round(torch.cuda.max_memory_allocated() / 1e9, 2)
                if torch.cuda.is_available()
                else 0.0
            ),
        )
        trained.append((run, fit.rows))
        print(
            f"train {method:>6} seed {seed}: mean kept {100 * best['kept']:5.1f}%"
            f"  {run['seconds']}s",
            flush=True,
        )
    return trained


def mean_genome(train_names, tag, method="mean", seed=0):
    # the average of the training scenes' own ga genomes, no new search
    # "mean": every run of a scene, "mean_seed": only its run with this seed
    genomes = []
    for name in train_names:
        runs = finished_runs(Path(f"results/weighted/{name}{tag}"))
        own = [
            r["genome"]
            for r in runs
            if r["method"] == "ga"
            and r["feasible"]
            and (method == "mean" or r["seed"] == seed)
        ]
        if not own:
            raise FileNotFoundError(f"no ga runs in results/weighted/{name}{tag}")
        # every scene counts the same
        genomes.append(np.mean(own, axis=0))
    run = dict(
        method=method,
        seed=seed,
        evals=0,
        seconds=0.0,
        feasible=True,
        genome=[float(g) for g in np.mean(genomes, axis=0)],
    )
    return run, []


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
            row[f"{views}_ok"] = floors_held(
                row, views, args.tau, args.worst_tau, args.tolerance
            )
            # the pass rule, 1 dB under the search floors
            row[f"{views}_pass"] = floors_held(row, views, 40.0, 35.0, 0.0)
        run[name] = row
    return run


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--held-out", required=True, choices=SCENES + NEW_SCENES)
    parser.add_argument(
        "--all-scenes", action="store_true", help="train on the other six of seven"
    )
    parser.add_argument("--tolerance", type=float, default=0.0, help="floors, dB")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="views per render in the joint search, small to fit six scenes",
    )
    add_search_arguments(parser)
    args = parser.parse_args()
    scene_set = SCENES + NEW_SCENES if args.all_scenes else SCENES
    if args.held_out not in scene_set:
        parser.error(f"{args.held_out} needs --all-scenes")
    suffix = run_tag(args) + ("_7s" if args.all_scenes else "")
    out = Path(args.out or f"results/loso/{args.held_out}{suffix}")
    out.mkdir(parents=True, exist_ok=True)

    runs = finished_runs(out)
    done = {(run["method"], run["seed"]) for run in runs}
    todo = [run for run in run_list(args.methods, args.seeds) if run not in done]
    if not todo:
        return

    # averages need no search and share one load of the held-out scene,
    # searches are grouped by seed so the training scenes load once for all methods
    train_names = [name for name in scene_set if name != args.held_out]
    batches = [[run for run in todo if run[0] in AVERAGES]]
    searches = [run for run in todo if run[0] not in AVERAGES]
    for seed in sorted({seed for _, seed in searches}):
        batches.append([run for run in searches if run[1] == seed])
    for wanted in filter(None, batches):
        searched = [run for run in wanted if run[0] not in AVERAGES]
        trained = train(args, train_names, searched) if searched else []
        trained += [
            mean_genome(train_names, run_tag(args), method, seed)
            for method, seed in wanted
            if method in AVERAGES
        ]
        torch.cuda.empty_cache()

        ctx = prepare_scene(args.held_out, args.views, args.tau, args.worst_tau)
        eval_sets = make_eval_sets(ctx)
        for run, rows in trained:
            runs.append(transfer(args, ctx, eval_sets, run))
            save_run(out, args, runs, rows)
            for name in ("zero_shot", "calibrated"):
                row = run[name]
                print(
                    f"{args.held_out} {run['method']:>6} seed {run['seed']} {name:>10}:"
                    f" kept {100 * row['kept']:5.1f}%  test {row['test_psnr']:5.2f}"
                    f" (worst {row['test_worst']:5.2f})  floors held: {row['fit_ok']}",
                    flush=True,
                )
        del ctx, eval_sets
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
