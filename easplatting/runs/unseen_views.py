"""unseen_views.py — score finished weighted genomes on every camera view.

    python -m easplatting.runs.unseen_views --scene bonsai --tags _t41_w36

The search sees only its fitness views; every other view (test and unused train) is
unseen by it, though the per-Gaussian features are computed from all train views.
Scores the CMA-ES and GA genomes against the unpruned render, plus (main tag only) the
"max" sweep and the best single-score sweep.
--loso scores the re-fit genomes of the seven-scene leave-one-scene-out instead,
--averages its "mean_seed" genomes, and --equal the scene's own genomes and "max"
sweep with the cutoff moved to keep what each borrowed run keeps.
Writes figures/unseen_views/<scene><tag>[_loso|_averages|_equal].json; finished files
are skipped.
"""

import argparse
import json
from pathlib import Path

import torch

from easplatting.runs.weighted import (
    SCENES,
    NEW_SCENES,
    fitness_indices,
    prepare_scene,
    run_mask,
)
from easplatting.scene.gs_loader import prune
from easplatting.scene.metrics import psnr_fast
from easplatting.scene.render import render_views

MAIN = "_t41_w36"


def load_summary(path):
    return json.loads(Path(path).read_text())


def best_single(scene, tag=MAIN):
    # the single-score sweep keeping fewest on the fitness views
    runs = load_summary(f"results/single_sweeps/{scene}{tag}/summary.json")["runs"]
    return min((r for r in runs if r["feasible"]), key=lambda r: r["kept"])


def finished_genomes(scene, tag, methods=("cmaes", "ga")):
    # (method, seed, genome, features) of one results folder
    summary = load_summary(f"results/weighted/{scene}{tag}/summary.json")
    return [
        (r["method"], r["seed"], r["genome"], summary["features"])
        for r in summary["runs"]
        if r["method"] in methods and r["feasible"]
    ]


def loso_genomes(scene, tag=MAIN, methods=("cmaes", "ga", "mean")):
    # the re-fit genomes borrowed from the other six scenes
    summary = load_summary(f"results/loso/{scene}{tag}_7s/summary.json")
    return [
        (r["method"], r["seed"], r["calibrated"]["genome"], summary["features"])
        for r in summary["runs"]
        if r["method"] in methods and r["feasible"]
    ]


def resized(genome, kept):
    # keep is "percentile rank >= cutoff", so a cutoff of 1 - kept keeps that share
    return list(genome[:-1]) + [1 - kept]


def equal_size_genomes(scene, tag=MAIN):
    # own genome and "max" sweep of seed k at the size borrowed seed k ends up with
    borrowed = load_summary(f"results/loso/{scene}{tag}_7s/summary.json")
    own = {(g[0], g[1]): g for g in finished_genomes(scene, tag)}
    genomes = []
    for run in borrowed["runs"]:
        method, seed = run["method"], run["seed"]
        if method not in ("cmaes", "ga") or not run["feasible"]:
            continue
        kept = run["calibrated"]["kept"]
        _, _, genome, features = own[method, seed]
        genomes.append((f"{method}_own", seed, resized(genome, kept), features))
        # the "sweep_max" prefix is what makes run_mask cut on "max" alone
        genomes.append((f"sweep_max_{method}", seed, resized([0.0], kept), features))
    return genomes


def baseline_genomes(scene):
    # the "max" sweep, and the best single score if that is another one
    summary = load_summary(f"results/weighted/{scene}{MAIN}/summary.json")
    sweep = next(r for r in summary["runs"] if r["method"] == "sweep")
    genomes = [("sweep", 0, sweep["genome"], summary["features"])]
    single = best_single(scene)
    if single["method"] != "sweep_max":
        genomes.append((single["method"], 0, single["genome"], summary["features"]))
    return genomes


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--scene", default="bonsai", choices=SCENES + NEW_SCENES)
    parser.add_argument("--tags", nargs="+", default=[MAIN], help="folder suffixes")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--loso", action="store_true", help="score the seven-scene transfer genomes"
    )
    group.add_argument(
        "--averages", action="store_true", help="score the per-seed averaged genomes"
    )
    group.add_argument(
        "--equal", action="store_true", help="own genomes at the borrowed sizes"
    )
    args = parser.parse_args()
    out = Path("figures/unseen_views")
    out.mkdir(parents=True, exist_ok=True)
    # transfer genomes go to their own file, they use the main fitness views
    chosen = [name for name in ("loso", "averages", "equal") if getattr(args, name)]
    suffix = f"_{chosen[0]}" if chosen else ""
    tags = [
        t for t in args.tags if not (out / f"{args.scene}{t}{suffix}.json").exists()
    ]
    if not tags:
        return

    ctx = prepare_scene(args.scene)
    scene, cams, train_idx = ctx["scene"], ctx["cams"], ctx["train_idx"]
    genomes, fit = {}, {}
    for tag in tags:
        run_args = load_summary(f"results/weighted/{args.scene}{tag}/summary.json")
        run_args = run_args["args"]
        view_select = run_args.get("view_select", "spread")
        fit[tag] = fitness_indices(cams, train_idx, run_args["views"], view_select)
        if args.loso:
            genomes[tag] = loso_genomes(args.scene, tag)
        elif args.averages:
            genomes[tag] = loso_genomes(args.scene, tag, ("mean_seed",))
        elif args.equal:
            genomes[tag] = equal_size_genomes(args.scene, tag)
        else:
            genomes[tag] = finished_genomes(args.scene, tag)
        if tag == MAIN and not suffix:
            genomes[tag] += baseline_genomes(args.scene)

    # masks stay on the cpu, one pruned copy at a time fits on the gpu
    keys = [(tag, genome) for tag in tags for genome in genomes[tag]]
    masks = [run_mask(ctx["ranks"], g[0], g[2], g[3]).cpu() for _, g in keys]
    values = [[] for _ in keys]
    for start in range(0, len(cams), 8):
        views = cams.subset(list(range(start, min(start + 8, len(cams)))))
        unpruned = render_views(scene, views, batch_size=4)
        for i, mask in enumerate(masks):
            pruned = prune(scene, mask.to(scene["means"].device))
            images = render_views(pruned, views, batch_size=4)
            values[i] += psnr_fast(images, unpruned, max_db=60).tolist()
            del pruned, images
        torch.cuda.empty_cache()

    for tag in tags:
        runs = [
            dict(
                method=genome[0],
                seed=genome[1],
                kept=round(mask.float().mean().item(), 5),
                psnr=[round(v, 3) for v in psnr],
            )
            for (key, genome), mask, psnr in zip(keys, masks, values)
            if key == tag
        ]
        report = dict(
            scene=args.scene,
            tag=tag,
            names=[Path(str(name)).stem for name in cams.names],
            fit=[int(i) for i in fit[tag]],
            test=[int(i) for i in ctx["test_idx"]],
            runs=runs,
        )
        (out / f"{args.scene}{tag}{suffix}.json").write_text(json.dumps(report))
        print(f"{args.scene}{tag}: {len(runs)} genomes, {len(cams)} views", flush=True)


if __name__ == "__main__":
    main()
