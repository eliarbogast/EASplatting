"""worst_views.py — which test views miss the worst-view floor, and does it matter?

    python -m easplatting.runs.worst_views --scene bonsai [--tag _v64]

Scores the finished CMA-ES and sweep genomes on every test view, against the unpruned
render and against the photo. Writes results/worst_views/<scene><tag>/.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from easplatting.runs.weighted import (
    SCENES,
    make_sweep_mask,
    make_weighted_mask,
    prepare_scene,
)
from easplatting.scene.cameras import load_image
from easplatting.scene.gs_loader import prune
from easplatting.scene.metrics import psnr_fast
from easplatting.scene.render import render_views, save_png, select_indices


def photo_psnr(images, photos):
    return psnr_fast(images, photos, max_db=60)


def nearest_camera(cams, fit_cams):
    # distance and viewing angle from each camera to its closest fitness camera
    distance = torch.cdist(cams.centers(), fit_cams.centers())
    nearest = distance.argmin(dim=1)
    forward = cams.viewmats[:, 2, :3]
    fit_forward = fit_cams.viewmats[nearest, 2, :3]
    cosine = (forward * fit_forward).sum(dim=1).clamp(-1, 1)
    return distance.amin(dim=1), torch.rad2deg(torch.acos(cosine))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--scene", default="bonsai", choices=SCENES)
    parser.add_argument("--tag", default="", help="run folder suffix, such as _v64")
    parser.add_argument("--worst-tau", type=float, default=35.0)
    parser.add_argument("--strips", type=int, default=3)
    parser.add_argument("--single", help="also check this feature's single sweep")
    args = parser.parse_args()

    name = args.scene + args.tag
    out = Path(f"results/worst_views/{name}")
    out.mkdir(parents=True, exist_ok=True)
    summary = json.loads(Path(f"results/weighted/{name}/summary.json").read_text())
    runs = [r for r in summary["runs"] if r["method"] in ("cmaes", "sweep")]

    ctx = prepare_scene(args.scene)
    scene, cams = ctx["scene"], ctx["cams"]
    test_cams = cams.subset(ctx["test_idx"])
    fit_cams = cams.subset(select_indices(len(cams), "train", k=32))
    distance, angle = nearest_camera(test_cams, fit_cams)

    # the unpruned render and the photo of every test view
    unpruned = render_views(scene, test_cams, batch_size=4, out_device="cpu")
    photos = torch.stack(
        [load_image(path, size=test_cams.size) for path in test_cams.image_paths]
    )
    unpruned_photo = photo_psnr(unpruned, photos)

    # every genome on every test view
    rows, masks = [], []
    for run in runs:
        if run["method"] == "sweep":
            mask = make_sweep_mask(ctx["ranks"])(run["genome"])
        else:
            mask = make_weighted_mask(ctx["ranks"])(run["genome"])
        masks.append(mask)
        pruned = render_views(
            prune(scene, mask), test_cams, batch_size=4, out_device="cpu"
        )
        rows.append(
            dict(
                method=run["method"],
                seed=run["seed"],
                kept=mask.float().mean().item(),
                vs_unpruned=psnr_fast(pruned, unpruned, max_db=60).tolist(),
                vs_photo=photo_psnr(pruned, photos).tolist(),
            )
        )

    cma = [row for row in rows if row["method"] == "cmaes"]
    sweep = next(row for row in rows if row["method"] == "sweep")
    vs_unpruned = torch.tensor([row["vs_unpruned"] for row in cma])  # (seeds, views)
    delta = torch.tensor([row["vs_photo"] for row in cma]) - unpruned_photo
    sweep_delta = torch.tensor(sweep["vs_photo"]) - unpruned_photo
    below = (vs_unpruned < args.worst_tau).sum(dim=0)

    # the views CMA-ES does worst on
    order = vs_unpruned.mean(dim=0).argsort().tolist()
    print(f"{args.scene}: {len(order)} test views, {len(cma)} CMA-ES genomes")
    print(
        f"median to nearest fitness camera: distance {distance.median():.3f},"
        f" angle {angle.median():.1f} deg"
    )
    print(
        "view         name  cma_vs_unpr  seeds<tau  sweep_vs_unpr"
        "  photo_unpr  cma_dPhoto  sweep_dPhoto    dist  angle"
    )
    shown = [i for i in order if below[i] > 0] or order[: args.strips]
    for i in shown:
        print(
            f"{i:4d} {Path(str(test_cams.names[i])).stem:>12}"
            f"  {vs_unpruned[:, i].mean():11.2f}  {int(below[i]):9d}"
            f"  {sweep['vs_unpruned'][i]:13.2f}  {unpruned_photo[i]:10.2f}"
            f"  {delta[:, i].mean():+10.3f}  {sweep_delta[i]:+12.3f}"
            f"  {distance[i]:6.3f}  {angle[i]:5.1f}"
        )
    worst = Counter(order_row.argmin().item() for order_row in vs_unpruned)
    print(f"worst view per CMA-ES seed (view: seeds): {dict(worst)}")
    print(
        f"all test views, change in PSNR vs photo: cma {delta.mean():+.3f}"
        f" (lowest view {delta.mean(dim=0).min():+.3f}),"
        f" sweep {sweep_delta.mean():+.3f} (lowest view {sweep_delta.min():+.3f})"
    )

    if args.single:
        singles = Path(f"results/single_sweeps/{name}/summary.json")
        run = next(
            r
            for r in json.loads(singles.read_text())["runs"]
            if r["method"] == f"sweep_{args.single}"
        )
        mask = make_sweep_mask(ctx["ranks"], args.single)(run["genome"])
        pruned = render_views(
            prune(scene, mask), test_cams, batch_size=4, out_device="cpu"
        )
        values = psnr_fast(pruned, unpruned, max_db=60)
        for i in values.argsort()[:3].tolist():
            print(
                f"{args.single} sweep: view {i} {Path(str(test_cams.names[i])).stem}"
                f" {values[i]:.2f} dB"
            )

    # strips: photo | unpruned | pruned (smallest genome) | difference x5
    best = min(range(len(rows)), key=lambda i: rows[i]["kept"])
    pruned = prune(scene, masks[best])
    for i in order[: args.strips]:
        image = render_views(pruned, test_cams, [i], out_device="cpu")[0]
        error = ((image - unpruned[i]).abs() * 5).clamp(0, 1)
        strip = torch.cat([photos[i], unpruned[i], image, error], dim=1)
        save_png(strip, out / f"{Path(str(test_cams.names[i])).stem}.png")

    report = dict(
        scene=args.scene,
        worst_tau=args.worst_tau,
        names=[str(name) for name in test_cams.names],
        distance=distance.tolist(),
        angle=angle.tolist(),
        unpruned_vs_photo=unpruned_photo.tolist(),
        strip_genome=dict(method=rows[best]["method"], seed=rows[best]["seed"]),
        runs=rows,
    )
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(f"report and strips -> {out}")


if __name__ == "__main__":
    main()
