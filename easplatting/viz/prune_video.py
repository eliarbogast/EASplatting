"""prune_video.py — presentation videos of a scene being pruned while the camera moves (GPU).

    python -m easplatting.viz.prune_video sweep --scene counter
    python -m easplatting.viz.prune_video overshoot evolution --scene counter --layout split
    python -m easplatting.viz.prune_video sweep --scene counter --preview

sweep:     the genome's cutoff eases from 100% kept down to the genome's size, then holds.
overshoot: on past the genome to --floor % kept (where it breaks), then back.
evolution: the best genome after each GA generation, crossfaded.
Layouts: single (pruned), split (unpruned | pruned), removed (pruned | removed only).

Against noise and chop: Gaussians fade out over --fade seconds instead of popping
(the keep mask averaged over a moving time window), the cutoff and the generations
ease in and out, the camera arcs at constant speed, frames are rendered --supersample
times larger and averaged down, the overlay has a fixed box and fixed-width numbers,
the on-screen PSNR is smoothed, and the video is H.264 at --crf (16: near lossless).
The genome is the median-kept GA run of the main study, as in showcase.py. The camera
path is new, so the PSNR on screen is neither the search's nor the test PSNR.
Writes results/showcase/prune_video/<scene>_<shot>_<layout>.mp4 and a .jpg still.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from easplatting.runs.weighted import run_mask
from easplatting.scene.cameras import Cameras
from easplatting.scene.gs_loader import prune
from easplatting.scene.metrics import psnr_fast
from easplatting.scene.render import render_views
from easplatting.viz.explain import genome_score
from easplatting.viz.orbit import orbit_path
from easplatting.viz.showcase import MAIN, Scene

OUT = Path("results/showcase/prune_video")
SH_C0 = 0.28209479
TINT = torch.tensor([1.0, 0.45, 0.1])
TINT_RGB = tuple(int(255 * c) for c in TINT)
PARENTS, CHILDREN = 32, 64
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"


# timing


def ease(x):
    # smootherstep: zero speed and acceleration at both ends
    x = np.clip(x, 0, 1)
    return x * x * x * (x * (6 * x - 15) + 10)


def timeline(segments, fps):
    # (seconds, start, end) pieces, eased each, one value per frame
    values = []
    for seconds, start, end in segments:
        count = max(1, round(seconds * fps))
        values.extend(start + (end - start) * ease(np.arange(count) / count))
    values.append(segments[-1][2])
    return np.asarray(values)


def soft_keep(keep, values, frame, fade_frames):
    # the keep mask averaged over the last fade_frames frames, eased: fades, not pops
    if fade_frames < 1:
        return keep(values[frame]).float()
    picks = [max(frame - j, 0) for j in range(fade_frames + 1)]
    total = sum(keep(values[p]).float() for p in picks)
    weight = total / len(picks)
    return weight * weight * (3 - 2 * weight)


def faded(splats, weight, tint=False):
    # opacity times the weight; fading Gaussians turn orange first if tint
    live = weight > 0
    out = dict(splats, opacities=splats["opacities"] * weight)
    if tint:
        amount = ((1 - weight) * 3).clamp(max=1)[:, None]
        amount = torch.where((weight < 1)[:, None], amount, torch.zeros_like(amount))
        colors = splats["colors"].clone()
        orange = (TINT.to(colors) - 0.5) / SH_C0
        colors[:, 0] = colors[:, 0] * (1 - amount) + orange * amount
        colors[:, 1:] = colors[:, 1:] * (1 - amount[:, :, None])
        out["colors"] = colors
    return prune(out, live)


# cameras and rendering


def video_cameras(viewmats, template, width, supersample):
    # every frame with one dataset camera's focal length, centred, sides divisible by 16
    scale = width / template.widths[0]
    height = int(template.heights[0] * scale) // 16 * 16
    K = template.Ks[0].clone()
    K[0, 0] *= scale * supersample
    K[1, 1] *= scale * supersample
    K[0, 2] = width * supersample / 2
    K[1, 2] = height * supersample / 2
    count = len(viewmats)
    return Cameras(
        names=[f"frame_{i:04d}" for i in range(count)],
        viewmats=torch.from_numpy(viewmats).float(),
        Ks=K[None].repeat(count, 1, 1),
        widths=[width * supersample] * count,
        heights=[height * supersample] * count,
        image_paths=[None] * count,
    )


def render_frame(splats, cams, i, supersample):
    # rendered large, averaged down: less shimmer on small Gaussians
    image = render_views(splats, cams, [i])
    if supersample > 1:
        image = F.avg_pool2d(image.permute(0, 3, 1, 2), supersample)
        image = image.permute(0, 2, 3, 1)
    return image[0]


# overlay


def font(size):
    try:
        return ImageFont.truetype(MONO, size)
    except OSError:
        return ImageFont.load_default(size=size)


def to_image(image):
    return Image.fromarray((image.clamp(0, 1) * 255).round().byte().cpu().numpy())


def overlay(panel, lines, bar=None):
    # a box of fixed size in the top left; bar = (fraction, marker) in [0, 1]
    width = panel.width
    size = max(width // 48, 10)
    margin = size // 2
    text = font(size)
    box = (0, 0, int(width * 0.42), int(4 * size * 1.35 + 2 * margin + size))
    draw = ImageDraw.Draw(panel, "RGBA")
    draw.rectangle(box, fill=(0, 0, 0, 160))
    for i, line in enumerate(lines):
        draw.text(
            (margin, margin + i * size * 1.35), line, font=text, fill=(255, 255, 255)
        )
    if bar is not None:
        fraction, marker = bar
        left, right = margin, box[2] - margin
        top = box[3] - margin - size // 2
        draw.rectangle((left, top, right, top + size // 2), fill=(255, 255, 255, 60))
        draw.rectangle(
            (left, top, left + (right - left) * fraction, top + size // 2),
            fill=(255, 255, 255, 220),
        )
        if marker is not None:
            x = left + (right - left) * marker
            draw.rectangle((x - 1, top - 3, x + 1, top + size // 2 + 3), fill=TINT_RGB)
    return panel


def compose(panels):
    frame = Image.new("RGB", (sum(p.width for p in panels), panels[0].height))
    for i, panel in enumerate(panels):
        frame.paste(panel, (i * panels[0].width, 0))
    return frame


# the shots


def sweep_shot(sc, fps, overshoot=False, floor=0.1):
    # kept fraction over time and its keep mask
    score = genome_score(sc).to(sc.scene["means"].device)
    target = sc.mask.float().mean().item()
    segments = [(1.5, 1.0, 1.0), (6.0, 1.0, target), (2.5, target, target)]
    if overshoot:
        segments += [(4.0, target, floor), (1.5, floor, floor), (3.0, floor, target)]
        segments += [(2.5, target, target)]
    values = timeline(segments, fps)

    def keep(kept):
        return score >= 1 - kept

    def lines(frame, kept):
        return [
            f"{sc.name}: one evolved genome",
            f"{kept * 100:5.1f}% of {len(score):,} kept",
        ]

    return values, keep, lines, target


def evolution_shot(sc, fps, step=0.5):
    # generation index over time and that generation's best genome
    path = Path(f"results/weighted/{sc.name}{MAIN}/log.jsonl")
    rows = [json.loads(line) for line in path.open()]
    rows = [r for r in rows if r["method"] == "ga" and r["seed"] == sc.run["seed"]]
    rows.sort(key=lambda r: r["eval"])
    count = (len(rows) - PARENTS) // CHILDREN
    masks, bests = [], []
    for g in range(count + 1):
        best = max(rows[: PARENTS + CHILDREN * g], key=lambda r: r["fitness"])
        mask = run_mask(sc.ranks, "ga", best["genome"], sc.summary["features"])
        masks.append(mask.to(sc.scene["means"].device))
        bests.append(best)
    segments = [(1.5, 0, 0), (step * count, 0, count), (3.0, count, count)]
    values = timeline(segments, fps)

    def keep(g):
        return masks[int(round(g))]

    def lines(frame, kept):
        g = int(round(values[frame]))
        state = "passes" if bests[g]["fitness"] >= 0 else "misses"
        return [
            f"{sc.name}: GA seed {sc.run['seed']}, generation {g:3d}",
            f"best genome {state} the floors",
            f"{kept * 100:5.1f}% of {len(masks[0]):,} kept",
        ]

    return values, keep, lines, masks[-1].float().mean().item()


def make_video(sc, shot, args):
    fps = args.fps
    if shot == "evolution":
        values, keep, lines, target = evolution_shot(sc, fps)
    else:
        values, keep, lines, target = sweep_shot(
            sc, fps, overshoot=shot == "overshoot", floor=args.floor / 100
        )
    frames = len(values)
    train = sc.ctx["cams"].subset(sc.ctx["train_idx"])
    degrees = args.degrees_per_second * frames / fps
    viewmats = orbit_path(
        train,
        frames,
        args.radius_scale,
        args.height_scale,
        degrees=degrees,
        start=args.start,
    )
    cams = video_cameras(viewmats, train, args.width, args.supersample)
    fade = round(args.fade * fps)
    show_psnr = args.layout == "split" or args.psnr
    test = ""
    if "test_psnr" in sc.run:
        # the final genome's test-view numbers, not this frame's
        test = f"final: test {sc.run['test_psnr']:.1f} dB, worst {sc.run['test_worst']:.1f}"

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{sc.name}_{shot}_{args.layout}.mp4"
    if args.preview:
        out = out.with_name(out.stem + "_preview.mp4")
    writer = video_writer(out, fps, args.crf)
    psnr = None
    for i in range(frames):
        weight = soft_keep(keep, values, i, fade)
        pruned = render_frame(
            faded(sc.scene, weight, args.tint), cams, i, args.supersample
        )
        kept = weight.mean().item()
        text = lines(i, kept)
        if show_psnr:
            reference = render_frame(sc.scene, cams, i, args.supersample)
            value = psnr_fast(pruned[None], reference[None], max_db=60).item()
            # smoothed over about a third of a second, so it reads instead of flickers
            psnr = value if psnr is None else psnr + (value - psnr) * 3 / fps
            text.append(f"{psnr:4.1f} dB vs unpruned (this frame)")
        elif test:
            text.append(test)
        panels = [overlay(to_image(pruned), text, (kept, target))]
        if args.layout == "split":
            panels.insert(
                0,
                overlay(
                    to_image(reference), ["unpruned", f"{len(weight):,} Gaussians"]
                ),
            )
        if args.layout == "removed":
            gone = render_frame(faded(sc.scene, 1 - weight), cams, i, args.supersample)
            panels.append(
                overlay(to_image(gone), ["removed only", f"{(1 - kept) * 100:5.1f}%"])
            )
        frame = compose(panels)
        writer.append_data(np.asarray(frame))
        if i == frames - 1:
            frame.save(out.with_suffix(".jpg"), quality=92)
        if args.frames:
            folder = out.with_suffix("")
            folder.mkdir(exist_ok=True)
            frame.save(folder / f"{i:05d}.png")
    writer.close()
    print(f"wrote {out} ({frames} frames, {frames / fps:.1f} s)")


def video_writer(out, fps, crf):
    import imageio.v2 as imageio

    # constant quality h264, yuv420p plays everywhere (slides, browsers, phones)
    return imageio.get_writer(
        out,
        fps=fps,
        codec="libx264",
        quality=None,
        macro_block_size=16,
        ffmpeg_params=["-crf", str(crf), "-preset", "slow", "-pix_fmt", "yuv420p"],
    )


SHOTS = ["sweep", "overshoot", "evolution"]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("shots", nargs="+", choices=SHOTS)
    parser.add_argument("--scene", default="counter")
    parser.add_argument(
        "--layout", default="single", choices=["single", "split", "removed"]
    )
    parser.add_argument("--width", type=int, default=1920, help="per panel")
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--supersample", type=int, default=2)
    parser.add_argument("--fade", type=float, default=0.5, help="seconds per Gaussian")
    parser.add_argument(
        "--tint", action="store_true", help="fading Gaussians go orange"
    )
    parser.add_argument("--psnr", action="store_true", help="PSNR line (split has it)")
    parser.add_argument("--floor", type=float, default=10, help="overshoot, % kept")
    parser.add_argument("--degrees-per-second", type=float, default=12)
    parser.add_argument("--start", type=float, default=0, help="degrees")
    parser.add_argument("--radius-scale", type=float, default=1.0)
    parser.add_argument("--height-scale", type=float, default=1.0)
    parser.add_argument("--crf", type=int, default=16)
    parser.add_argument("--frames", action="store_true", help="also every frame as png")
    parser.add_argument(
        "--preview",
        action="store_true",
        help="quick check: 960 wide, 30 fps, no supersampling",
    )
    args = parser.parse_args()
    if args.preview:
        args.width, args.fps, args.supersample = 960, 30, 1

    sc = Scene(args.scene)
    for shot in args.shots:
        make_video(sc, shot, args)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
