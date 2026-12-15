"""finetune_pilot.py — is fine-tuning inside the GA's fitness worth building? (GPU)

    python -m easplatting.runs.finetune_pilot --scene counter

20 masks of one size: the scene's own 10 GA weight sets, the "max" sweep and 9 random
weight sets, all with the cutoff at --keep. Each is scored against the photos after 0
and --short steps on selection views (every 6th train view, never fine-tuned on) and
after --long steps on test views. One mask is repeated with other seeds for the noise.
Writes figures/finetune_pilot/<scene>.json; finished entries are skipped.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from easplatting.runs.experiment import scene_paths, setup_scene
from easplatting.runs.finetune import camera_extent, finetune, load_photos
from easplatting.runs.weighted import NEW_SCENES, SCENES, feature_ranks, run_mask
from easplatting.scene.gs_loader import activate, load_scene, prune
from easplatting.scene.metrics import ImageMetrics
from easplatting.scene.render import render_views


def split_train(count, every=6):
    # positions inside the train views: (fine-tuned on, kept aside for selection)
    select = list(range(0, count, every))
    tune = [i for i in range(count) if i % every]
    return tune, select


def pilot_genomes(summary, keep, randoms=9):
    # (name, method, genome); the cutoff alone fixes the size
    runs = sorted(
        (r for r in summary["runs"] if r["method"] == "ga" and r["feasible"]),
        key=lambda r: r["seed"],
    )
    genomes = [(f"ga_{r['seed']}", "ga", list(r["genome"])) for r in runs]
    genomes.append(("sweep", "sweep", [0.0]))
    generator = np.random.default_rng(0)
    for k in range(randoms):
        genome = generator.random(len(summary["features"]) + 1).tolist()
        genomes.append((f"random_{k}", "random", genome))
    for _, _, genome in genomes:
        genome[-1] = 1 - keep
    return genomes


def median_ga(summary):
    runs = sorted(
        (r for r in summary["runs"] if r["method"] == "ga" and r["feasible"]),
        key=lambda r: r["kept"],
    )
    return f"ga_{runs[(len(runs) - 1) // 2]['seed']}"


def readings(report):
    # the written criteria (docs/archive/analysis_plans.md)
    masks = report["masks"]
    names = list(masks)
    evolved = [n for n in names if masks[n]["method"] != "random"]

    def values(key, chosen):
        return np.array([masks[n][key] for n in chosen])

    def rho(key, chosen):
        return float(spearmanr(values(key, chosen), values("long", chosen)).statistic)

    picked = {key: names[int(values(key, names).argmax())] for key in ("none", "short")}
    gain = masks[picked["short"]]["long"] - masks[picked["none"]]["long"]
    repeats = list(report["repeats"].values())
    repeats.append(masks[report["repeated"]]["long"])
    noise = max(repeats) - min(repeats)
    predicts = rho("short", names) >= 0.8 and rho("short", evolved) >= 0.6
    adds = gain >= 0.05 and gain > noise
    return dict(
        rho_short_all=rho("short", names),
        rho_short_evolved=rho("short", evolved),
        rho_none_all=rho("none", names),
        rho_none_evolved=rho("none", evolved),
        picked=picked,
        gain=gain,
        noise=noise,
        spread_evolved=float(np.ptp(values("long", evolved))),
        predicts=bool(predicts),
        adds=bool(adds),
        worth_building=bool(predicts and adds),
    )


def view_psnr(metrics, raw, cams, photos):
    images = render_views(activate(raw), cams, batch_size=4, out_device="cpu")
    return float(np.mean(metrics(images, photos.float() / 255, lpips=False)["psnr"]))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--scene", default="counter", choices=SCENES + NEW_SCENES)
    parser.add_argument("--keep", type=float, default=0.3)
    parser.add_argument("--short", type=int, default=200)
    parser.add_argument("--long", type=int, default=3000)
    parser.add_argument("--repeat-seeds", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--out", default="figures/finetune_pilot")
    args = parser.parse_args()
    out = Path(args.out) / f"{args.scene}.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    summary = json.loads(
        Path(f"results/weighted/{args.scene}_t41_w36/summary.json").read_text()
    )
    settings = dict(scene=args.scene, keep=args.keep, short=args.short, long=args.long)
    report = (
        json.loads(out.read_text())
        if out.exists()
        else dict(settings, repeated=median_ga(summary), masks={}, repeats={})
    )
    if any(report[name] != value for name, value in settings.items()):
        parser.error(f"{out} was made with other settings, use another --out")
    genomes = pilot_genomes(summary, args.keep)

    ctx = setup_scene(args.scene, 4, "max", 1.0)
    ranks = feature_ranks(args.scene, ctx)
    masks = {
        name: run_mask(ranks, method, genome, summary["features"]).cpu()
        for name, method, genome in genomes
    }
    cams, train_idx, test_idx = ctx["cams"], ctx["train_idx"], ctx["test_idx"]
    del ctx, ranks
    torch.cuda.empty_cache()

    train_cams, test_cams = cams.subset(train_idx), cams.subset(test_idx)
    train_photos, test_photos = load_photos(train_cams), load_photos(test_cams)
    tune, select = split_train(len(train_idx))
    tune_cams, select_cams = train_cams.subset(tune), train_cams.subset(select)
    tune_photos, select_photos = train_photos[tune], train_photos[select]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    raw = load_scene(scene_paths(args.scene)[0], device=device)
    metrics = ImageMetrics(device=device)
    extent = camera_extent(train_cams)

    def tuned(pruned, steps, seed=0):
        params, _ = finetune(pruned, tune_cams, tune_photos, steps, extent, seed)
        return {**pruned, **params}

    for name, method, genome in genomes:
        if name in report["masks"]:
            continue
        pruned = prune(raw, masks[name].to(device))
        short = tuned(pruned, args.short)
        row = dict(
            method=method,
            genome=genome,
            kept=masks[name].float().mean().item(),
            none=view_psnr(metrics, pruned, select_cams, select_photos),
            short=view_psnr(metrics, short, select_cams, select_photos),
        )
        del short
        long = tuned(pruned, args.long)
        row["long"] = view_psnr(metrics, long, test_cams, test_photos)
        report["masks"][name] = row
        out.write_text(json.dumps(report, indent=1))
        print(
            f"{args.scene} {name:>9}: selection {row['none']:.2f} ->"
            f" {row['short']:.2f} ({args.short} steps), test {row['long']:.2f}"
            f" ({args.long})",
            flush=True,
        )
        del pruned, long
        torch.cuda.empty_cache()

    for seed in args.repeat_seeds:
        if str(seed) in report["repeats"]:
            continue
        pruned = prune(raw, masks[report["repeated"]].to(device))
        long = tuned(pruned, args.long, seed)
        report["repeats"][str(seed)] = view_psnr(metrics, long, test_cams, test_photos)
        out.write_text(json.dumps(report, indent=1))
        del pruned, long
        torch.cuda.empty_cache()

    report["readings"] = readings(report)
    out.write_text(json.dumps(report, indent=1))
    for name, value in report["readings"].items():
        print(f"  {name}: {value}")


if __name__ == "__main__":
    main()
