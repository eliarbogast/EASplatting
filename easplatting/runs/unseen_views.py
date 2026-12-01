"""unseen_views.py — score finished weighted genomes on every camera view.

    python -m easplatting.runs.unseen_views --scene bonsai --tags _t41_w36

The search sees only its fitness views; every other view (test and unused train) is
unseen by it, though the per-Gaussian features are computed from all train views.
Scores the CMA-ES and GA genomes against the unpruned render, plus (main tag only) the
"max" sweep and the best single-score sweep.
Writes figures/unseen_views/<scene><tag>.json; finished files are skipped.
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
    args = parser.parse_args()
    out = Path("figures/unseen_views")
    out.mkdir(parents=True, exist_ok=True)
    tags = [t for t in args.tags if not (out / f"{args.scene}{t}.json").exists()]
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
        genomes[tag] = finished_genomes(args.scene, tag)
        if tag == MAIN:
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
        (out / f"{args.scene}{tag}.json").write_text(json.dumps(report))
        print(f"{args.scene}{tag}: {len(runs)} genomes, {len(cams)} views", flush=True)


if __name__ == "__main__":
    main()
