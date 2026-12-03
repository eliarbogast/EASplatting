"""finetune.py — proof of concept: fine-tune pruned scenes against the train photos (GPU).

    python -m easplatting.runs.finetune --scene counter

The mask stays fixed (no densification); positions, colour, opacity, scale and rotation
are trained with 0.8 L1 + 0.2 D-SSIM on the train views. Masks: the median-kept GA run's
weights and the "max" sweep with the cutoff moved to each --keep fraction, plus the
unpruned scene trained the same way. Scored against the photos on test views only.
Writes figures/finetune/<scene>.json; finished entries are skipped.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from easplatting.runs.experiment import scene_paths, setup_scene
from easplatting.runs.weighted import NEW_SCENES, SCENES, feature_ranks, run_mask
from easplatting.scene.cameras import load_image
from easplatting.scene.gs_loader import activate, load_scene, prune
from easplatting.scene.metrics import ImageMetrics, summarize
from easplatting.scene.render import _rasterize, render_views, save_png

# inria's rates, the position rate at its final value (times the scene extent)
RATES = dict(
    means=1.6e-6,
    sh0=2.5e-3,
    shN=1.25e-4,
    opacities=0.05,
    scales=5e-3,
    quats=1e-3,
)


def ssim(pred, gt, size=11, sigma=1.5):
    # differentiable ssim for the loss only, images (H, W, 3)
    offsets = torch.arange(size, device=pred.device) - size // 2
    line = torch.exp(-(offsets.float() ** 2) / (2 * sigma**2))
    line = line / line.sum()
    window = (line[:, None] * line[None, :]).expand(3, 1, size, size)
    x, y = (image.permute(2, 0, 1)[None] for image in (pred, gt))

    def blur(image):
        return F.conv2d(image, window, padding=size // 2, groups=3)

    mean_x, mean_y = blur(x), blur(y)
    var_x = blur(x * x) - mean_x**2
    var_y = blur(y * y) - mean_y**2
    cov = blur(x * y) - mean_x * mean_y
    c1, c2 = 0.01**2, 0.03**2
    value = ((2 * mean_x * mean_y + c1) * (2 * cov + c2)) / (
        (mean_x**2 + mean_y**2 + c1) * (var_x + var_y + c2)
    )
    return value.mean()


def camera_extent(cams):
    # as inria: 1.1 times the largest distance of a camera from their mean
    centers = cams.centers()
    return 1.1 * (centers - centers.mean(dim=0)).norm(dim=1).max().item()


def render_train(params, cams, i):
    # one view with gradients, black background like everywhere else
    device = params["means"].device
    width, height = cams.subset([i]).size
    colors, _, _ = _rasterize(
        activate(params),
        cams.viewmats[i : i + 1].to(device),
        cams.Ks[i : i + 1].to(device),
        width,
        height,
    )
    return colors[0, ..., :3]


def finetune(raw, cams, photos, steps, extent, seed=0):
    # photos: uint8 (V, H, W, 3) on the cpu, one per camera
    device = raw["means"].device
    params = {name: raw[name].detach().clone().requires_grad_(True) for name in RATES}
    groups = [
        dict(params=[params[name]], lr=rate * (extent if name == "means" else 1.0))
        for name, rate in RATES.items()
    ]
    optimizer = torch.optim.Adam(groups, eps=1e-15)
    generator = np.random.default_rng(seed)
    order, losses = [], []
    for step in range(steps):
        # every view once before any repeats
        if not order:
            order = list(generator.permutation(len(cams)))
        i = int(order.pop())
        target = photos[i].to(device).float() / 255
        image = render_train(params, cams, i)
        loss = 0.8 * (image - target).abs().mean() + 0.2 * (1 - ssim(image, target))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return {name: value.detach() for name, value in params.items()}, losses


def load_photos(cams):
    # uint8 keeps a few hundred full res photos in memory
    return torch.stack(
        [
            (load_image(path, size=cams.size) * 255).round().to(torch.uint8)
            for path in cams.image_paths
        ]
    )


def score(metrics, raw, cams, photos):
    images = render_views(activate(raw), cams, batch_size=4, out_device="cpu")
    return summarize(metrics(images, photos.float() / 255))


def save_view(raw, cams, i, path):
    # one test view as a png, for the figures
    save_png(render_views(activate(raw), cams, [i])[0], path)


def cases(keeps):
    # (name, method, target kept fraction)
    out = [("unpruned", None, 1.0)]
    for keep in keeps:
        out += [
            (f"{method}_{100 * keep:g}", method, keep) for method in ("ga", "sweep")
        ]
    return out


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--scene", default="counter", choices=SCENES + NEW_SCENES)
    parser.add_argument("--keep", nargs="+", type=float, default=[0.5, 0.4, 0.3, 0.2])
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--out", default="figures/finetune")
    args = parser.parse_args()
    out = Path(args.out) / f"{args.scene}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    report = (
        json.loads(out.read_text())
        if out.exists()
        else dict(scene=args.scene, steps=args.steps, runs={})
    )
    if report["steps"] != args.steps:
        parser.error(f"{out} was made with {report['steps']} steps, use another --out")
    todo = [case for case in cases(args.keep) if case[0] not in report["runs"]]
    if not todo:
        return

    # masks from the main study's genomes, with only the cutoff moved
    summary = json.loads(
        Path(f"results/weighted/{args.scene}_t41_w36/summary.json").read_text()
    )
    runs = sorted(
        (r for r in summary["runs"] if r["method"] == "ga" and r["feasible"]),
        key=lambda r: r["kept"],
    )
    ga = runs[(len(runs) - 1) // 2]
    ctx = setup_scene(args.scene, 4, "max", 1.0)
    ranks = feature_ranks(args.scene, ctx)
    masks = {}
    for name, method, keep in todo:
        if method is None:
            masks[name] = torch.ones(len(ranks), dtype=torch.bool)
            continue
        genome = list(ga["genome"]) if method == "ga" else [0.0]
        genome[-1] = 1 - keep
        masks[name] = run_mask(ranks, method, genome, summary["features"]).cpu()
    cams, train_idx, test_idx = ctx["cams"], ctx["train_idx"], ctx["test_idx"]
    del ctx, ranks
    torch.cuda.empty_cache()

    train_cams, test_cams = cams.subset(train_idx), cams.subset(test_idx)
    train_photos, test_photos = load_photos(train_cams), load_photos(test_cams)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    raw = load_scene(scene_paths(args.scene)[0], device=device)
    metrics = ImageMetrics(device=device)
    extent = camera_extent(train_cams)
    images = Path("results/finetune_images") / args.scene
    view = len(test_cams) // 2
    save_png(test_photos[view].float() / 255, images / "photo.png")
    for name, method, keep in todo:
        mask = masks[name].to(device)
        pruned = prune(raw, mask)
        before = score(metrics, pruned, test_cams, test_photos)
        save_view(pruned, test_cams, view, images / f"{name}_before.png")
        start = time.perf_counter()
        tuned, losses = finetune(pruned, train_cams, train_photos, args.steps, extent)
        seconds = time.perf_counter() - start
        save_view({**pruned, **tuned}, test_cams, view, images / f"{name}_after.png")
        report["runs"][name] = dict(
            method=method or "unpruned",
            kept=mask.float().mean().item(),
            gaussians=int(mask.sum()),
            ga_seed=ga["seed"],
            before=before,
            after=score(metrics, {**pruned, **tuned}, test_cams, test_photos),
            seconds=round(seconds, 1),
            first_loss=float(np.mean(losses[:100])),
            last_loss=float(np.mean(losses[-100:])),
        )
        out.write_text(json.dumps(report, indent=1))
        row = report["runs"][name]
        print(
            f"{args.scene} {name:>10}: kept {100 * row['kept']:5.1f}%"
            f"  psnr {row['before']['psnr']} -> {row['after']['psnr']}"
            f"  {row['seconds']}s",
            flush=True,
        )
        del pruned, tuned
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
