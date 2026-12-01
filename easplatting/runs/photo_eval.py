"""photo_eval.py — quality against the photos, size and speed of finished genomes.

    python -m easplatting.runs.photo_eval --scene bonsai [--extra _t41_w36_nosum]

On the test views: PSNR / SSIM / LPIPS-VGG against the photos, Gaussians kept, and FPS,
for the unpruned scene, the "max" sweep, the best single-score sweep and every CMA-ES
and GA genome of the main study (all seeds, none picked). FPS needs an idle GPU.
Writes figures/photo_eval/<scene>.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from easplatting.runs.unseen_views import MAIN, baseline_genomes, finished_genomes
from easplatting.runs.weighted import SCENES, NEW_SCENES, prepare_scene, run_mask
from easplatting.scene.cameras import load_image
from easplatting.scene.gs_loader import prune
from easplatting.scene.metrics import ImageMetrics
from easplatting.scene.render import measure_fps, render_views

# position, 48 colour coefficients, opacity, scale, rotation and unused normals
BYTES_PER_GAUSSIAN = 248


def pruned_scene(scene, mask):
    if mask is None:
        return scene
    return prune(scene, mask.to(scene["means"].device))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--scene", default="bonsai", choices=SCENES + NEW_SCENES)
    parser.add_argument("--extra", nargs="*", default=[], help="more folder suffixes")
    parser.add_argument("--rounds", type=int, default=3, help="timing rounds")
    args = parser.parse_args()

    ctx = prepare_scene(args.scene)
    scene, cams = ctx["scene"], ctx["cams"]
    test_cams = cams.subset(ctx["test_idx"])
    photos = torch.stack(
        [load_image(path, size=test_cams.size) for path in test_cams.image_paths]
    )

    # name, seed, mask (none is the unpruned scene)
    entries = [("unpruned", 0, None)]
    genomes = [("", g) for g in baseline_genomes(args.scene)]
    for tag in [MAIN] + args.extra:
        suffix = tag.replace(MAIN, "", 1)
        genomes += [(suffix, g) for g in finished_genomes(args.scene, tag)]
    for suffix, (method, seed, genome, features) in genomes:
        mask = run_mask(ctx["ranks"], method, genome, features).cpu()
        entries.append((method + suffix, seed, mask))

    metrics = ImageMetrics(lpips_net="vgg")
    rows = []
    for name, seed, mask in entries:
        splats = pruned_scene(scene, mask)
        images = render_views(splats, test_cams, batch_size=4, out_device="cpu")
        values = metrics(images, photos)
        count = splats["means"].shape[0]
        rows.append(
            dict(
                method=name,
                seed=seed,
                gaussians=count,
                kept=round(count / scene["means"].shape[0], 5),
                megabytes=round(count * BYTES_PER_GAUSSIAN / 1e6, 1),
                psnr=float(np.mean(values["psnr"])),
                ssim=float(np.mean(values["ssim"])),
                lpips=float(np.mean(values["lpips"])),
            )
        )
        print(
            f"{args.scene} {name:>12} {seed}: kept {100 * rows[-1]['kept']:5.1f}%"
            f"  psnr {rows[-1]['psnr']:.3f}  ssim {rows[-1]['ssim']:.4f}"
            f"  lpips {rows[-1]['lpips']:.4f}",
            flush=True,
        )
        del splats, images

    # timing in rounds over all entries, so slow drift hits every method alike
    metrics._lpips = None
    del photos
    torch.cuda.empty_cache()
    times = [[] for _ in entries]
    for _ in range(args.rounds):
        for i, (_, _, mask) in enumerate(entries):
            splats = pruned_scene(scene, mask)
            timing = measure_fps(splats, test_cams, n_iters=3 * len(test_cams))
            times[i].append(timing["ms_per_frame"])
            del splats
    for row, ms in zip(rows, times):
        row["ms_per_frame"] = float(np.median(ms))
        row["fps"] = 1000 / row["ms_per_frame"]

    out = Path("figures/photo_eval")
    out.mkdir(parents=True, exist_ok=True)
    report = dict(
        scene=args.scene,
        size=list(test_cams.size),
        test_views=len(test_cams),
        gpu=torch.cuda.get_device_name(),
        rows=rows,
    )
    (out / f"{args.scene}.json").write_text(json.dumps(report, indent=1))
    print(f"-> {out}/{args.scene}.json", flush=True)


if __name__ == "__main__":
    main()
