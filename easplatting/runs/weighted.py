"""weighted.py — evolve a weighted-feature importance score on one scene.

    python -m easplatting.runs.weighted --scene bonsai --seeds 10

genome: one weight per feature plus one cutoff, all in [0, 1]
keep: percentile rank of the weighted sum of feature ranks >= cutoff
All weight on "max" is the 1-D sweep. Full-res, 32 views. Floors default to 40 / 35 dB;
--drop leaves features out of the genome, --view-select coverage picks the fitness views
by camera coverage instead of evenly spaced.
the main runs pass --tau 41 --worst-tau 36 (scripts/runs/run_overnight.sh).
Writes results/weighted/<scene>/; finished runs are skipped.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from easplatting.search.cmaes import cma_es
from easplatting.search.ea import evolutionary_algorithm
from easplatting.runs.experiment import Log, importance_scores, run_sweep, setup_scene
from easplatting.pruning.fitness import make_mask_fitness
from easplatting.scene.gs_loader import prune
from easplatting.scene.metrics import psnr_fast
from easplatting.scene.render import (
    coverage_indices,
    gaussian_contributions,
    render_views,
    select_indices,
)

SCENES = ["bonsai", "counter", "garden", "bicycle"]
NEW_SCENES = ["kitchen", "room", "stump"]  # confirmation scenes, not in loso
FEATURES = [
    "max",
    "opacity",
    "volume",
    "views",
    "camdist",
    "sum",
    "density",
    "lg",
    "fisher",
    "learned2",
]
DEAD_ZONE = 0.05  # cutoffs below this remove nothing
GA_VARIANTS = {
    "ga": dict(),  # mutation only, fixed step size
    "ga_sa": dict(self_adaptive=True),
    "ga_cx": dict(crossover_rate=0.5),
    "ga_sacx": dict(self_adaptive=True, crossover_rate=0.5),
    "ga_cx003": dict(crossover_rate=0.5, mutation_size=0.03),
    "ga_cx02": dict(crossover_rate=0.5, mutation_size=0.2),
    "ga_cxdecay": dict(crossover_rate=0.5, mutation_size=0.3, final_mutation_size=0.01),
    "ga_c32": dict(num_children=32),  # twice the generations at the same budget
}


def percentile_rank(values):
    rank = torch.empty(len(values), device=values.device)
    order = torch.arange(len(values), device=values.device, dtype=torch.float32)
    rank[values.argsort()] = order
    return rank / len(values)


def visible_views(scene_name, scene, views):
    # number of train views each gaussian shows up in, cached like the scores
    cache = Path("results/cache") / f"{scene_name}_feat_views_res1.pt"
    if not cache.exists():
        count = gaussian_contributions(scene, views, batch_size=4)["visible_views"]
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(count.cpu(), cache)
    return torch.load(cache, map_location=scene["means"].device)


def camera_distance(means, centers, chunk=500_000):
    # distance from each gaussian to the nearest train camera
    centers = centers.to(means.device)
    distances = [torch.cdist(part, centers).amin(dim=1) for part in means.split(chunk)]
    return torch.cat(distances)


def feature_values(name, scene_name, scene, cams, train_idx):
    if name == "opacity":
        return scene["opacities"]
    if name == "volume":
        return torch.log(scene["scales"].clamp(min=1e-12)).sum(dim=-1)
    if name == "camdist":
        return camera_distance(scene["means"], cams.subset(train_idx).centers())
    if name == "views":
        return visible_views(scene_name, scene, cams.subset(train_idx))
    scores = importance_scores(scene_name, scene, cams, train_idx, name, scale=1.0)
    return scores.to(scene["means"].device)


def feature_ranks(scene_name, ctx, names=FEATURES):
    # (N, features) percentile ranks
    scene, cams, train_idx = ctx["scene"], ctx["cams"], ctx["train_idx"]
    ranks = []
    for name in names:
        values = feature_values(name, scene_name, scene, cams, train_idx)
        ranks.append(percentile_rank(values.float()))
    return torch.stack(ranks, dim=1)


def fitness_indices(cams, train_idx, num_views=32, view_select="spread"):
    # the train views the search sees
    if view_select == "coverage":
        return coverage_indices(cams, train_idx, num_views)
    return select_indices(len(cams), "train", k=num_views)


def prepare_scene(
    scene_name, num_views=32, tau=40.0, worst_tau=35.0, view_select="spread"
):
    # everything one scene needs: features, fitness views and their unpruned renders
    ctx = setup_scene(scene_name, 4, "max", 1.0)
    scene, cams, train_idx = ctx["scene"], ctx["cams"], ctx["train_idx"]

    ctx["fit_idx"] = fitness_indices(cams, train_idx, num_views, view_select)
    views = cams.subset(ctx["fit_idx"])
    ctx["name"] = scene_name
    ctx["ranks"] = feature_ranks(scene_name, ctx)
    ctx["views"] = views
    ctx["baselines"] = render_views(scene, views)
    ctx["tau"] = tau
    ctx["worst_tau"] = worst_tau
    torch.cuda.empty_cache()  # the next scene may need the room
    return ctx


def make_weighted_mask(ranks):
    num_features = ranks.shape[1]

    def mask_function(genome):
        weights = torch.tensor(
            2 * np.asarray(genome[:num_features]) - 1,
            dtype=torch.float32,
            device=ranks.device,
        )
        cutoff = float(genome[num_features])
        if cutoff <= DEAD_ZONE:
            cutoff = 0.0
        return percentile_rank(ranks @ weights) >= cutoff

    return mask_function


def run_mask(ranks, method, genome, features=FEATURES):
    # the mask of a finished run; ranks holds every feature, a genome may use fewer
    if method.startswith("sweep"):
        return make_sweep_mask(ranks, *sweep_settings(method))(genome)
    columns = [FEATURES.index(name) for name in features]
    return make_weighted_mask(ranks[:, columns])(genome)


def make_sweep_mask(ranks, feature="max", keep_low=False):
    # the 1-D baseline: a cutoff on one feature alone, "max" by default
    values = ranks[:, FEATURES.index(feature)]
    if keep_low:
        values = 1 - values

    def mask_function(genome):
        cutoff = float(genome[0])
        if cutoff <= DEAD_ZONE:
            cutoff = 0.0
        return values >= cutoff

    return mask_function


def sweep_settings(method):
    # "sweep", "sweep_<feature>" or "sweep_<feature>_low" -> (feature, keep_low)
    parts = method.split("_")
    return (parts[1] if len(parts) > 1 else "max"), parts[-1] == "low"


def scene_fitness(ctx, mask_function):
    return make_mask_fitness(
        ctx["scene"],
        mask_function,
        ctx["views"],
        ctx["baselines"],
        ctx["tau"],
        ctx["worst_tau"],
        ctx.get("batch_size"),
    )


def search(method, fit, genome_length, evals, seed):
    # every searcher gets the same number of evaluations
    np.random.seed(seed)
    if method in GA_VARIANTS:
        settings = dict(num_parents=32, num_children=64)
        settings.update(GA_VARIANTS[method])
        spare = evals - settings["num_parents"]
        evolutionary_algorithm(
            fitness_function=fit,
            total_generations=spare // settings["num_children"],
            genome_length=genome_length,
            **settings,
        )
    elif method in ("cmaes", "cmaes_rs"):
        # cmaes_rs starts at a random point instead of the middle
        start = np.random.rand(genome_length) if method == "cmaes_rs" else None
        cma_es(
            fitness_function=fit,
            total_generations=evals // 32,
            population_size=32,
            genome_length=genome_length,
            start_mean=start,
        )
    elif method == "random":
        for _ in range(evals):
            fit(np.random.rand(genome_length))
    elif method.startswith("sweep"):
        run_sweep(fit, 1, 0, points=64, refine=12)
    else:
        raise ValueError(method)


def make_eval_sets(ctx):
    # the fitness views, 48 spread train views (a few are also fitness views) and
    # the test views, all full res
    scene, cams, train_idx = ctx["scene"], ctx["cams"], ctx["train_idx"]
    held_idx = [train_idx[i] for i in select_indices(len(train_idx), "all", k=48)]
    sets = {"fit": (ctx["views"], ctx["baselines"])}
    for name, idx in (("train", held_idx), ("test", ctx["test_idx"])):
        views = cams.subset(idx)
        sets[name] = (views, render_views(scene, views, batch_size=4))
    return sets


def evaluate_mask(ctx, mask, eval_sets):
    row = dict(kept=mask.float().mean().item())
    pruned = prune(ctx["scene"], mask)
    for name, (views, baselines) in eval_sets.items():
        rendered = render_views(pruned, views, batch_size=4)
        psnr = psnr_fast(rendered, baselines, max_db=60)
        row[f"{name}_psnr"] = psnr.mean().item()
        row[f"{name}_worst"] = psnr.min().item()
    return row


def finished_runs(out):
    path = out / "summary.json"
    if not path.exists():
        return []
    return json.loads(path.read_text())["runs"]


def save_run(out, args, runs, rows, features=FEATURES):
    # written after every run, so a stopped batch loses at most one run
    with open(out / "log.jsonl", "a") as f:
        f.write("".join(json.dumps(row) + "\n" for row in rows))
    summary = dict(args=vars(args), features=features, runs=runs)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


def run_list(methods, seeds):
    runs = []
    for method in methods.split(","):
        # sweeps and loso's mean genome are deterministic
        if method.startswith("sweep") or method == "mean":
            runs.append((method, 0))
        else:
            runs += [(method, seed) for seed in range(seeds)]
    return runs


def add_search_arguments(parser):
    parser.add_argument("--methods", default="sweep,cmaes,ga,random")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--evals", type=int, default=1312)
    parser.add_argument("--views", type=int, default=32)
    parser.add_argument("--tau", type=float, default=40.0)
    parser.add_argument("--worst-tau", type=float, default=35.0)
    parser.add_argument("--out", default=None)


def run_tag(args):
    # non default settings get their own folder
    tag = ""
    if args.tau != 40.0 or args.worst_tau != 35.0:
        tag += f"_t{args.tau:g}_w{args.worst_tau:g}"
    if args.views != 32:
        tag += f"_v{args.views}"
    if args.evals != 1312:
        tag += f"_e{args.evals}"
    for name in getattr(args, "drop", []):
        tag += f"_no{name}"
    if getattr(args, "view_select", "spread") == "coverage":
        tag += "_cov"
    return tag


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--scene", default="bonsai", choices=SCENES + NEW_SCENES)
    add_search_arguments(parser)
    parser.add_argument(
        "--features-only",
        action="store_true",
        help="compute and cache this scene's features, then stop",
    )
    parser.add_argument("--drop", nargs="+", default=[], choices=FEATURES)
    parser.add_argument(
        "--view-select", default="spread", choices=["spread", "coverage"]
    )
    args = parser.parse_args()
    if args.drop and "sweep" in args.methods:
        parser.error(
            "--drop is for the weighted searches: set --methods without sweeps"
        )
    features = [name for name in FEATURES if name not in args.drop]
    if args.features_only:
        prepare_scene(args.scene, args.views)
        print(f"{args.scene}: features cached", flush=True)
        return
    out = Path(args.out or f"results/weighted/{args.scene}{run_tag(args)}")
    out.mkdir(parents=True, exist_ok=True)

    ctx = prepare_scene(
        args.scene, args.views, args.tau, args.worst_tau, args.view_select
    )
    eval_sets = make_eval_sets(ctx)
    runs = finished_runs(out)
    done = {(run["method"], run["seed"]) for run in runs}

    for method, seed in run_list(args.methods, args.seeds):
        if (method, seed) in done:
            continue
        if method.startswith("sweep"):
            mask_function = make_sweep_mask(ctx["ranks"], *sweep_settings(method))
            genome_length = 1
        else:
            columns = [FEATURES.index(name) for name in features]
            mask_function = make_weighted_mask(ctx["ranks"][:, columns])
            genome_length = len(features) + 1

        # the search
        fit = Log(scene_fitness(ctx, mask_function), method, seed)
        start = time.perf_counter()
        search(method, fit, genome_length, args.evals, seed)

        # record the best genome and how it does on held out views
        best = max(fit.rows, key=lambda row: row["fitness"])
        run = dict(
            method=method,
            seed=seed,
            evals=len(fit.rows),
            seconds=round(time.perf_counter() - start, 1),
            feasible=best["fitness"] >= 0,
            genome=best["genome"],
            kept=best["kept"],
            fit_psnr=best["psnr"],
        )
        if run["feasible"]:
            run.update(evaluate_mask(ctx, mask_function(best["genome"]), eval_sets))
        runs.append(run)
        save_run(out, args, runs, fit.rows, features)
        print(
            f"{args.scene} {method:>6} seed {seed}: kept {100 * run['kept']:5.1f}%"
            f"  test {run.get('test_psnr', 0):5.2f}"
            f" (worst {run.get('test_worst', 0):5.2f})  {run['seconds']}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
