"""orbit.py — presentation video: unpruned vs best genome vs the removed Gaussians (GPU).

    python -m easplatting.viz.orbit --run results/weighted/bonsai
    python -m easplatting.viz.orbit --run results/weighted/bonsai --path flythrough

--run: any folder with a summary.json from weighted.py or experiment.py.
--path orbit circles the scene, flythrough moves smoothly along the train cameras.
The camera path is new, so the PSNR on screen is not the search's or the test PSNR.
Writes <run>/<path>.mp4 and a preview <run>/<path>.png (middle frame).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from easplatting.scene.cameras import Cameras
from easplatting.runs.experiment import setup_scene
from easplatting.pruning.genome import decode
from easplatting.scene.gs_loader import prune
from easplatting.scene.metrics import psnr_fast
from easplatting.scene.render import render_views
from easplatting.pruning.thresholds import keep_mask
from easplatting.runs.weighted import feature_ranks, make_sweep_mask, make_weighted_mask


def best_run(summary, method=None):
    # the feasible run that keeps the fewest gaussians
    runs = [run for run in summary["runs"] if run["feasible"]]
    if method is not None:
        runs = [run for run in runs if run["method"] == method]
    if not runs:
        raise SystemExit("no feasible run to show")
    return min(runs, key=lambda run: run["kept"])


def load_genome_mask(summary, run):
    args = summary["args"]
    scene_name = args["scene"]

    # weighted feature genome
    if "features" in summary:
        ctx = setup_scene(scene_name, 4, "max", 1.0)
        ranks = feature_ranks(scene_name, ctx, summary["features"])
        if run["method"] == "sweep":
            mask_function = make_sweep_mask(ranks)
        else:
            mask_function = make_weighted_mask(ranks)
        return ctx, mask_function(run["genome"])

    # threshold genome
    ctx = setup_scene(
        scene_name,
        args["genes"],
        args.get("importance", "sum"),
        args.get("score_scale", 0.5),
    )
    thresholds = decode(run["genome"], ctx["bounds"])
    return ctx, keep_mask(ctx["stats"], *thresholds)


def normalize(vector):
    return vector / np.linalg.norm(vector)


def look_at(position, forward, down):
    # world to camera matrix, opencv axes: x right, y down, z forward
    forward = normalize(forward)
    right = normalize(np.cross(down, forward))
    rotation = np.stack([right, np.cross(forward, right), forward])
    viewmat = np.eye(4)
    viewmat[:3, :3] = rotation
    viewmat[:3, 3] = -rotation @ position
    return viewmat


def focus_point(centers, forwards):
    # the point closest to every camera's line of sight
    total = np.zeros((3, 3))
    target = np.zeros(3)
    for center, forward in zip(centers, forwards):
        projector = np.eye(3) - np.outer(forward, forward)
        total += projector
        target += projector @ center
    return np.linalg.lstsq(total, target, rcond=None)[0]


def camera_axes(cams):
    viewmats = cams.viewmats.double().numpy()
    centers = cams.centers().double().numpy()
    downs = viewmats[:, 1, :3]
    forwards = viewmats[:, 2, :3]
    return centers, downs, forwards


def orbit_path(
    cams,
    frames,
    radius_scale=1.0,
    height_scale=1.0,
    degrees=360.0,
    start=0.0,
):
    # a circle (or an arc) around the focus point at the typical camera distance and height
    centers, downs, forwards = camera_axes(cams)
    up = -normalize(downs.mean(axis=0))
    focus = focus_point(centers, forwards)
    offsets = centers - focus
    heights = offsets @ up
    flat = offsets - np.outer(heights, up)
    radius = radius_scale * np.median(np.linalg.norm(flat, axis=1))
    height = height_scale * np.median(heights)
    first = normalize(flat[0])
    second = np.cross(up, first)

    viewmats = []
    angles = np.radians(start + np.linspace(0, degrees, frames, endpoint=False))
    for angle in angles:
        around = np.cos(angle) * first + np.sin(angle) * second
        position = focus + radius * around + height * up
        viewmats.append(look_at(position, focus - position, -up))
    return np.stack(viewmats)


def spline(points, frames):
    # closed catmull-rom curve through the points
    count = len(points)
    out = []
    for t in np.linspace(0, count, frames, endpoint=False):
        i = int(t)
        u = t - i
        p0, p1, p2, p3 = (points[(i + k - 1) % count] for k in range(4))
        out.append(
            0.5
            * (
                2 * p1
                + (p2 - p0) * u
                + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u**2
                + (3 * p1 - p0 - 3 * p2 + p3) * u**3
            )
        )
    return np.stack(out)


def flythrough_path(cams, frames, keyframes=12):
    # smooth motion through evenly spaced train cameras (sorted by name)
    keyframes = min(keyframes, len(cams))
    picks = np.linspace(0, len(cams), keyframes, endpoint=False).astype(int)
    centers, downs, forwards = camera_axes(cams.subset(picks))
    path = zip(spline(centers, frames), spline(forwards, frames), spline(downs, frames))
    return np.stack([look_at(c, forward, down) for c, forward, down in path])


def path_cameras(viewmats, template):
    # every frame uses the intrinsics and size of one dataset camera
    count = len(viewmats)
    return Cameras(
        names=[f"frame_{i:04d}" for i in range(count)],
        viewmats=torch.from_numpy(viewmats).float(),
        Ks=template.Ks[:1].repeat(count, 1, 1),
        widths=[template.widths[0]] * count,
        heights=[template.heights[0]] * count,
        image_paths=[None] * count,
    )


def to_panel(image, width, lines):
    # one render, resized, with its caption in the top left corner
    pixels = (image.clamp(0, 1) * 255).round().byte().cpu().numpy()
    height = round(width * pixels.shape[0] / pixels.shape[1])
    panel = Image.fromarray(pixels).resize((width, height), Image.LANCZOS)
    draw = ImageDraw.Draw(panel, "RGBA")
    size = max(width // 36, 10)
    font = ImageFont.load_default(size=size)
    margin = size // 2
    box_width = max(draw.textlength(line, font=font) for line in lines)
    draw.rectangle(
        (0, 0, box_width + 2 * margin, len(lines) * size * 1.3 + 2 * margin),
        fill=(0, 0, 0, 170),
    )
    for i, line in enumerate(lines):
        draw.text(
            (margin, margin + i * size * 1.3), line, font=font, fill=(255, 255, 255)
        )
    return panel


def make_frame(unpruned, pruned, removed, psnr, info, width):
    panels = [
        to_panel(unpruned, width, ["unpruned", f"{info['total']:,} gaussians"]),
        to_panel(
            pruned,
            width,
            [
                f"best genome ({info['method']})",
                f"{info['count']:,} gaussians, {info['kept']:.1f}% kept",
                f"this frame: {psnr:.1f} dB vs unpruned",
                info["test"],
            ],
        ),
        to_panel(
            removed,
            width,
            ["removed only", f"{100 - info['kept']:.1f}% of the gaussians"],
        ),
    ]
    # video encoders want sides that divide by 16
    height = panels[0].height // 16 * 16
    frame = Image.new("RGB", (3 * width, height))
    for i, panel in enumerate(panels):
        frame.paste(panel, (i * width, 0))
    return np.asarray(frame)


def render_frames(scene, mask, cams, info, width):
    pruned_scene = prune(scene, mask)
    removed_scene = prune(scene, ~mask)
    for i in range(len(cams)):
        # rendered at full resolution so the psnr is honest, resized afterwards
        unpruned, pruned, removed = (
            render_views(splats, cams, [i])[0]
            for splats in (scene, pruned_scene, removed_scene)
        )
        psnr = psnr_fast(pruned[None], unpruned[None], max_db=60).item()
        yield make_frame(unpruned, pruned, removed, psnr, info, width)


def write_video(frames, count, out, fps):
    import imageio.v2 as imageio

    writer = imageio.get_writer(out, fps=fps, codec="libx264", quality=8)
    for i, frame in enumerate(frames):
        writer.append_data(frame)
        if i == count // 2:
            Image.fromarray(frame).save(out.with_suffix(".png"))
    writer.close()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", required=True, help="folder with a summary.json")
    parser.add_argument("--method", default=None, help="default: whichever is best")
    parser.add_argument("--path", default="orbit", choices=["orbit", "flythrough"])
    parser.add_argument("--seconds", type=float, default=12.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--panel-width", type=int, default=640)
    parser.add_argument("--radius-scale", type=float, default=1.0, help="orbit only")
    parser.add_argument(
        "--height-scale",
        type=float,
        default=1.0,
        help="orbit only, above 1 looks down more",
    )
    args = parser.parse_args()

    summary = json.loads((Path(args.run) / "summary.json").read_text())
    run = best_run(summary, args.method)
    ctx, mask = load_genome_mask(summary, run)
    train = ctx["cams"].subset(ctx["train_idx"])

    frames = int(args.seconds * args.fps)
    if args.path == "orbit":
        viewmats = orbit_path(train, frames, args.radius_scale, args.height_scale)
    else:
        viewmats = flythrough_path(train, frames)
    cams = path_cameras(viewmats, train)

    test = "no held-out numbers"
    if "test_psnr" in run:
        test = f"test views: {run['test_psnr']:.1f} dB, worst {run['test_worst']:.1f}"
    info = dict(
        method=run["method"],
        total=mask.numel(),
        count=int(mask.sum()),
        kept=100 * mask.float().mean().item(),
        test=test,
    )

    out = Path(args.run) / f"{args.path}.mp4"
    write_video(
        render_frames(ctx["scene"], mask, cams, info, args.panel_width),
        frames,
        out,
        args.fps,
    )
    print(f"wrote {out} and {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
