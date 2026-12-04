"""explain.py — visuals of what each step of the experiment does, in figures/showcase/explain/.

    CPU:  python -m easplatting.viz.explain pipeline search views loso finetune --scene counter
    GPU:  python -m easplatting.viz.explain score cutoff fitness orbit --scene counter

pipeline: the whole method on one page, and a gif that walks through it.
search:   one GA run, generation by generation (genomes, weights, best size).
views:    where the fitness, test and remaining cameras are.
loso:     leave one scene out, one held-out scene per frame.
finetune: unpruned -> pruned -> fine-tuned on one test view.
score:    the Gaussians coloured by the genome's score, next to "max" alone.
cutoff:   the cutoff moving, with what stays and what goes.
fitness:  how one genome is scored, fitness view by fitness view.
orbit:    a short orbit as a gif, kept and removed Gaussians.
small:    (CPU) smaller copies of the gifs in results/showcase/explain/.
The genome is the median-kept GA run of the main study, as in showcase.py.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image, ImageDraw

from easplatting.runs.weighted import FEATURES, percentile_rank
from easplatting.scene.cameras import load_cameras, split_indices
from easplatting.scene.gs_loader import prune
from easplatting.scene.metrics import psnr_fast
from easplatting.scene.render import render_views, select_indices
from easplatting.viz.orbit import orbit_path, path_cameras, to_panel
from easplatting.viz.plot_earn import most_changed
from easplatting.viz.plot_run import AQUA, BLUE, GRAY, INK, ORANGE, SURFACE, _style
from easplatting.viz.showcase import LABEL, Scene, error_map, median_run, sheet

MAIN = "_t41_w36"
SHOWCASE = Path("figures/showcase")
OUT = SHOWCASE / "explain"
FULL = Path("results/showcase/explain")  # full size gifs kept out of git
SCENES = ["bonsai", "counter", "garden", "bicycle", "kitchen", "room", "stump"]
PARENTS, CHILDREN = 32, 64
SH_C0 = 0.28209479


def load(path):
    return json.loads(Path(path).read_text())


def ga_run(scene):
    summary = load(f"results/weighted/{scene}{MAIN}/summary.json")
    return summary, median_run(summary, "ga")


def ga_rows(scene, seed):
    path = Path(f"results/weighted/{scene}{MAIN}/log.jsonl")
    rows = [json.loads(line) for line in path.open()]
    rows = [r for r in rows if r["method"] == "ga" and r["seed"] == seed]
    return sorted(rows, key=lambda r: r["eval"])


def generations(rows):
    # the rows seen after each generation
    count = (len(rows) - PARENTS) // CHILDREN
    return [rows[: PARENTS + CHILDREN * g] for g in range(count + 1)]


def canvas_image(fig):
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())


def save_gif(frames, name, duration, hold=1):
    OUT.mkdir(parents=True, exist_ok=True)
    frames = frames + [frames[-1]] * (hold - 1)
    frames[0].save(
        OUT / name,
        save_all=True,
        append_images=frames[1:],
        duration=duration,
        loop=0,
        optimize=True,
    )
    print(f"wrote {OUT / name}")


def weight_bars(ax, genome, title):
    weights = 2 * np.asarray(genome[: len(FEATURES)]) - 1
    y = np.arange(len(FEATURES))
    ax.barh(y, weights, color=np.where(weights >= 0, BLUE, ORANGE), height=0.7)
    ax.set_yticks(y, FEATURES, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(-1, 1)
    ax.axvline(0, color=INK, lw=0.8)
    _style(ax, title)


# the whole method

BOXES = [
    # column, row, title, caption
    (0, 1, "1  Pretrained scene", "3D Gaussian Splatting, never retrained"),
    (1, 1, "2  Describe every Gaussian", "10 features, each as a percentile rank"),
    (2, 1, "3  Genome -> keep mask", "10 weights score each Gaussian, 1 cutoff cuts"),
    (2, 0, "4  Render and compare", "32 views vs unpruned: mean >= 41, worst >= 36 dB"),
    (1, 0, "5  Evolve", "among genomes that pass, keep the smallest"),
    (0, 0, "6  Check unseen views", "pass: mean >= 40, worst >= 35 dB"),
]


def box_origin(column, row):
    return 0.015 + column * 0.33, 0.04 + row * 0.47


def pipeline_figure(scene):
    summary, run = ga_run(scene)
    rows = ga_rows(scene, run["seed"])
    fig = plt.figure(figsize=(16, 9), facecolor=SURFACE)
    for column, row, title, caption in BOXES:
        x, y = box_origin(column, row)
        fig.add_artist(
            FancyBboxPatch(
                (x, y),
                0.30,
                0.40,
                boxstyle="round,pad=0.004,rounding_size=0.012",
                transform=fig.transFigure,
                fill=False,
                edgecolor=GRAY,
                lw=1.2,
            )
        )
        fig.text(x + 0.012, y + 0.368, title, fontsize=15, color=INK, weight="bold")
        fig.text(x + 0.012, y + 0.015, caption, fontsize=10.5, color=INK)

    def inside(box, left=0.012, bottom=0.05, width=0.276, height=0.30):
        x, y = box_origin(*BOXES[box][:2])
        return fig.add_axes((x + left, y + bottom, width, height))

    # 1 and 6: thumbnails and per-view quality
    ax = inside(0)
    ax.imshow(Image.open(SHOWCASE / scene / "thumb_unpruned.jpg"))
    ax.axis("off")

    ax = inside(1)
    ax.axis("off")
    meaning = dict(
        max="largest blend weight in any view",
        opacity="how solid",
        volume="how big",
        views="views it appears in",
        camdist="distance to nearest camera",
        sum="total blend weight",
        density="blend weight per volume",
        lg="hits x opacity x volume",
        fisher="sensitivity of the photo loss",
        learned2="gradient of a keep gate",
    )
    for i, name in enumerate(FEATURES):
        ax.text(0.02, 0.95 - i * 0.1, name, fontsize=11, color=BLUE, weight="bold")
        ax.text(0.28, 0.95 - i * 0.1, meaning[name], fontsize=11, color=INK)

    ax = inside(2, left=0.06, bottom=0.08, width=0.225, height=0.25)
    weight_bars(ax, run["genome"], "")
    ax.set_title(
        f"cutoff -> keeps {100 * run['kept']:.0f}% on {scene}", fontsize=10, color=INK
    )

    ax = inside(3)
    ax.imshow(Image.open(SHOWCASE / scene / "thumb_pruned.jpg"))
    ax.axis("off")

    ax = inside(4, left=0.045, bottom=0.085, width=0.24, height=0.255)
    sizes = []
    for seen in generations(rows):
        sizes.append(100 * max(seen, key=lambda r: r["fitness"])["kept"])
    ax.plot(range(len(sizes)), sizes, color=BLUE, lw=2.5)
    _style(ax, "")
    ax.set_xlabel("generation", fontsize=9)
    ax.set_ylabel("% kept, best genome", fontsize=9)

    ax = inside(5, left=0.045, bottom=0.085, width=0.24, height=0.255)
    data = load(f"figures/unseen_views/{scene}{MAIN}.json")
    ga = next(
        r for r in data["runs"] if r["method"] == "ga" and r["seed"] == run["seed"]
    )
    fit, test = set(data["fit"]), set(data["test"])
    colors = [
        BLUE if i in fit else ORANGE if i in test else GRAY
        for i in range(len(ga["psnr"]))
    ]
    ax.bar(range(len(ga["psnr"])), ga["psnr"], color=colors, width=1.0)
    ax.axhline(35, color=INK, ls="--", lw=1)
    ax.set_ylim(30, max(ga["psnr"]) + 1)
    _style(ax, "")
    ax.set_xlabel("blue searched, orange test, gray other views", fontsize=9)
    ax.set_ylabel("dB vs unpruned", fontsize=9)

    def arrow(start, end, **style):
        fig.add_artist(
            FancyArrowPatch(
                start,
                end,
                transform=fig.transFigure,
                arrowstyle="-|>",
                mutation_scale=22,
                color=INK,
                lw=1.8,
                **style,
            )
        )

    arrow((0.318, 0.71), (0.343, 0.71))
    arrow((0.648, 0.71), (0.673, 0.71))
    arrow((0.825, 0.505), (0.825, 0.452))
    arrow((0.673, 0.24), (0.648, 0.24))
    arrow((0.343, 0.24), (0.318, 0.24))
    arrow((0.60, 0.452), (0.672, 0.548), linestyle="--")
    fig.text(0.545, 0.468, "new genomes", fontsize=11, color=INK)
    fig.suptitle(
        "Evolving which Gaussians to delete", fontsize=19, color=INK, weight="bold"
    )
    return fig


def pipeline(scene):
    fig = pipeline_figure(scene)
    full = canvas_image(fig)
    OUT.mkdir(parents=True, exist_ok=True)
    full.save(OUT / "pipeline.png")
    print(f"wrote {OUT / 'pipeline.png'}")
    plt.close(fig)
    width, height = full.size
    frames = []
    for active in range(len(BOXES)):
        faded = Image.blend(full, Image.new("RGB", full.size, SURFACE), 0.8)
        # steps already shown stay readable, the current one is sharp
        for box in range(active + 1):
            x, y = box_origin(*BOXES[box][:2])
            area = (
                int((x - 0.008) * width),
                int((1 - y - 0.41) * height),
                int((x + 0.308) * width),
                int((1 - y + 0.01) * height),
            )
            region = full.crop(area)
            if box < active:
                region = Image.blend(region, faded.crop(area), 0.45)
            faded.paste(region, area)
        frames.append(faded.resize((1200, 675), Image.LANCZOS))
    frames.append(full.resize((1200, 675), Image.LANCZOS))
    save_gif(frames, "pipeline.gif", 1800, hold=3)


# one GA run


def search(scene):
    _, run = ga_run(scene)
    rows = ga_rows(scene, run["seed"])
    frames, sizes = [], []
    steps = generations(rows)
    for g, seen in enumerate(steps):
        best = max(seen, key=lambda r: r["fitness"])
        sizes.append(100 * best["kept"])
        fig = plt.figure(figsize=(12, 6), facecolor=SURFACE, dpi=90)
        grid = fig.add_gridspec(2, 2, width_ratios=(1.35, 1), hspace=0.55, wspace=0.3)
        ax = fig.add_subplot(grid[:, 0])
        new = seen if g == 0 else seen[-CHILDREN:]
        old = seen[: len(seen) - len(new)]
        for group, size, alpha in ((old, 10, 0.25), (new, 24, 0.95)):
            for ok, color in ((True, BLUE), (False, ORANGE)):
                points = [r for r in group if (r["fitness"] >= 0) == ok]
                ax.scatter(
                    [100 * r["kept"] for r in points],
                    [r["psnr"] for r in points],
                    s=size,
                    color=color,
                    alpha=alpha,
                    lw=0,
                )
        ax.plot(100 * best["kept"], best["psnr"], "*", ms=18, color=INK)
        ax.axhline(41, color=INK, ls="--", lw=1)
        ax.set_xlim(20, 102)
        ax.set_ylim(25, 61)
        _style(ax, "every genome tried (blue passes both floors, orange misses one)")
        ax.set_xlabel("% of Gaussians kept")
        ax.set_ylabel("mean PSNR on fitness views, dB")
        weight_bars(fig.add_subplot(grid[0, 1]), best["genome"], "best genome: weights")
        ax = fig.add_subplot(grid[1, 1])
        ax.plot(range(len(sizes)), sizes, color=BLUE, lw=2.5)
        ax.set_xlim(0, len(steps) - 1)
        ax.set_ylim(35, 102)
        _style(ax, f"best passing genome: {sizes[-1]:.1f}% kept")
        ax.set_xlabel("generation")
        fig.suptitle(
            f"{scene}: GA seed {run['seed']}, generation {g}, {len(seen)} evaluations; {LABEL}",
            x=0.01,
            ha="left",
            color=INK,
            weight="bold",
        )
        fig.subplots_adjust(left=0.065, right=0.98, top=0.87, bottom=0.1)
        frames.append(canvas_image(fig))
        plt.close(fig)
    save_gif(frames, f"search_{scene}.gif", 500, hold=8)


# the cameras


def top_down(cams):
    # camera centres and view directions on the plane they mostly spread over
    centers = cams.centers().double().numpy()
    forward = cams.viewmats[:, 2, :3].double().numpy()
    middle = centers.mean(axis=0)
    _, _, axes = np.linalg.svd(centers - middle, full_matrices=False)
    return (centers - middle) @ axes[:2].T, forward @ axes[:2].T


def view_roles(count):
    _, test = split_indices(count)
    fit = select_indices(count, "train", k=32)
    other = [i for i in range(count) if i not in set(test) | set(fit)]
    return dict(fit=fit, test=test, other=other)


def views(scene):
    images = (
        "images_2" if scene in ("bonsai", "counter", "kitchen", "room") else "images_4"
    )
    cams = load_cameras(f"data/360_v2/{scene}", images=images)
    points, forward = top_down(cams)
    forward /= np.linalg.norm(forward, axis=1, keepdims=True).clip(1e-6)
    roles = view_roles(len(cams))
    fig, ax = plt.subplots(figsize=(9, 8), facecolor=SURFACE)
    for role, color, label in (
        ("other", GRAY, "train views the search never renders"),
        ("fit", BLUE, "fitness views: the search sees these"),
        ("test", ORANGE, "test views: held out for the report"),
    ):
        idx = roles[role]
        ax.quiver(
            points[idx, 0],
            points[idx, 1],
            forward[idx, 0],
            forward[idx, 1],
            color=color,
            scale=28,
            width=0.003,
        )
        ax.scatter(
            points[idx, 0],
            points[idx, 1],
            s=30,
            color=color,
            label=f"{label} ({len(idx)})",
        )
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.01), frameon=False)
    ax.set_title(
        f"{scene}: {len(cams)} cameras seen from above (arrows: viewing direction)",
        color=INK,
        loc="left",
    )
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / f"views_{scene}.png", dpi=120, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {OUT / f'views_{scene}.png'}")


# leave one scene out


def loso_numbers(scene):
    borrowed = load(f"results/loso/{scene}{MAIN}_7s/summary.json")["runs"]
    rows = [r["calibrated"] for r in borrowed if r["method"] == "ga" and r["feasible"]]
    sweep = next(
        r
        for r in load(f"results/weighted/{scene}{MAIN}/summary.json")["runs"]
        if r["method"] == "sweep"
    )
    return dict(
        kept=100 * float(np.mean([r["kept"] for r in rows])),
        passed=sum(r["test_pass"] for r in rows),
        seeds=len(rows),
        sweep=100 * sweep["kept"],
    )


def loso(scene=None):
    frames = []
    for held in SCENES:
        numbers = loso_numbers(held)
        fig = plt.figure(figsize=(12, 6), facecolor=SURFACE, dpi=90)
        others = [s for s in SCENES if s != held]
        for i, name in enumerate(others):
            ax = fig.add_axes(
                (0.02 + (i % 3) * 0.17, 0.52 - (i // 3) * 0.30, 0.16, 0.25)
            )
            ax.imshow(Image.open(SHOWCASE / name / "thumb_unpruned.jpg"))
            ax.set_title(name, fontsize=10, color=INK)
            ax.axis("off")
        ax = fig.add_axes((0.62, 0.34, 0.36, 0.45))
        ax.imshow(Image.open(SHOWCASE / held / "thumb_unpruned.jpg"))
        ax.set_title(f"held out: {held}", fontsize=13, color=ORANGE, weight="bold")
        ax.axis("off")
        fig.add_artist(
            FancyArrowPatch(
                (0.535, 0.55),
                (0.61, 0.55),
                transform=fig.transFigure,
                arrowstyle="-|>",
                mutation_scale=25,
                color=INK,
                lw=2,
            )
        )
        fig.text(
            0.02,
            0.84,
            "1. evolve one set of weights on these six",
            color=BLUE,
            fontsize=13,
        )
        fig.text(
            0.62,
            0.84,
            "2. keep the weights, re-fit only the cutoff",
            color=ORANGE,
            fontsize=13,
        )
        fig.text(
            0.62,
            0.19,
            f"borrowed weights: {numbers['kept']:.1f}% kept (mean of {numbers['seeds']} seeds)\n"
            f"pass on its test views: {numbers['passed']} of {numbers['seeds']} seeds\n"
            f"its own 1-D sweep: {numbers['sweep']:.1f}% kept",
            color=INK,
            fontsize=12,
            linespacing=1.7,
        )
        fig.suptitle(
            "Leave one scene out",
            x=0.02,
            ha="left",
            color=INK,
            fontsize=16,
            weight="bold",
        )
        fig.text(0.02, 0.05, LABEL, color=INK, fontsize=10)
        frames.append(canvas_image(fig))
        plt.close(fig)
    save_gif(frames, "loso.gif", 2200)


# fine-tuning


def finetune(scene, case="ga_20"):
    folder = Path(f"results/finetune_images/{scene}")
    if not (folder / "photo.png").exists():
        return
    runs = load(f"figures/finetune/{scene}.json")["runs"]
    states = [
        ("unpruned", "unpruned_before", runs["unpruned"]["before"], "100%"),
        ("pruned", f"{case}_before", runs[case]["before"], "20%"),
        ("pruned, then fine-tuned", f"{case}_after", runs[case]["after"], "20%"),
    ]
    images = [Image.open(folder / f"{n}.png").convert("RGB") for _, n, _, _ in states]
    full_w, full_h = images[0].size
    zoom_w, zoom_h = full_w // 5, full_h // 5
    x, y = most_changed(images[0], images[1], zoom_w, zoom_h)
    width = 520
    height = round(width * full_h / full_w)
    frames = []
    for image, (label, _, score, kept) in zip(images, states):
        marked = image.copy()
        ImageDraw.Draw(marked).rectangle(
            (x, y, x + zoom_w, y + zoom_h), outline=(255, 255, 255), width=full_w // 300
        )
        left = to_panel(
            torch.from_numpy(np.asarray(marked).copy()).float() / 255,
            width,
            [
                label,
                f"{kept} of the Gaussians",
                f"{score['psnr']:.2f} dB vs photos (all test views)",
            ],
        )
        zoom = image.crop((x, y, x + zoom_w, y + zoom_h))
        enlarged = zoom.resize((width, height), Image.LANCZOS)
        right = to_panel(
            torch.from_numpy(np.asarray(enlarged).copy()).float() / 255,
            width,
            ["zoom: region pruning changed most"],
        )
        title = f"{scene}: fine-tuned 3000 steps, 1 seed; full res"
        frames.append(sheet([left, right], 2, title))
    save_gif(frames, f"finetune_{scene}.gif", 1300)


# smaller copies


def shrink_gif(source, target, scale=0.65, colors=96):
    # fewer pixels and colours, the same frames and timing
    gif = Image.open(source)
    frames, durations = [], []
    for k in range(gif.n_frames):
        gif.seek(k)
        durations.append(gif.info.get("duration", 100))
        size = (round(gif.width * scale), round(gif.height * scale))
        frame = gif.convert("RGB").resize(size, Image.LANCZOS)
        frames.append(frame.quantize(colors, dither=Image.Dither.NONE))
    frames[0].save(
        target,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


def small(scene):
    for kind in ("cutoff", "fitness", "orbit"):
        source = FULL / f"{kind}_{scene}.gif"
        if source.exists():
            target = OUT / f"{kind}_{scene}_small.gif"
            shrink_gif(source, target)
            print(f"wrote {target}")


# renders (GPU)


def colormap(values, name="viridis"):
    table = torch.tensor(
        plt.get_cmap(name)(np.linspace(0, 1, 256))[:, :3],
        dtype=torch.float32,
        device=values.device,
    )
    return table[(values.clamp(0, 1) * 255).long()]


def recolored(splats, rgb):
    # the same Gaussians, each painted one flat colour
    colors = torch.zeros_like(splats["colors"])
    colors[:, 0] = (rgb.to(colors.dtype) - 0.5) / SH_C0
    return dict(splats, colors=colors)


def genome_score(sc):
    columns = [FEATURES.index(n) for n in sc.summary["features"]]
    weights = torch.tensor(
        2 * np.asarray(sc.run["genome"][: len(columns)]) - 1,
        dtype=torch.float32,
        device=sc.ranks.device,
    )
    return percentile_rank(sc.ranks[:, columns] @ weights)


def render(splats, cams, i):
    return render_views(splats, cams, [i])[0]


def heatmap(splats, values, cams, i):
    # the blend of the per-Gaussian values in each pixel, stretched to the 2-98 % range
    painted = recolored(splats, values[:, None].expand(-1, 3))
    image = render(painted, cams, i)[..., 0]
    sample = image.flatten()[::7]
    low, high = (torch.quantile(sample, q) for q in (0.02, 0.98))
    return colormap((image - low) / (high - low).clamp(min=1e-6))


def score(sc, width=640):
    i = sc.views["median"]
    device = sc.scene["means"].device
    scores = dict(genome=genome_score(sc), max=sc.ranks[:, FEATURES.index("max")])
    panels = [to_panel(render(sc.scene, sc.cams, i), width, ["unpruned"])]
    for key, label in (("genome", "genome score"), ("max", "'max' alone (the sweep)")):
        panels.append(
            to_panel(
                heatmap(sc.scene, scores[key].to(device), sc.cams, i),
                width,
                [
                    label,
                    "blended per pixel: yellow high, purple low",
                    "contrast stretched",
                ],
            )
        )
    kept = 100 * sc.mask.float().mean().item()
    panels.append(
        to_panel(render(sc.pruned, sc.cams, i), width, [f"pruned: {kept:.1f}% kept"])
    )
    OUT.mkdir(parents=True, exist_ok=True)
    sheet(panels, 2, f"{sc.caption(i)}; {LABEL}").save(
        OUT / f"score_{sc.name}.jpg", quality=90
    )
    print(f"wrote {OUT / f'score_{sc.name}.jpg'}")


def cutoff(sc, width=300):
    i = sc.views["median"]
    reference = render(sc.scene, sc.cams, i)
    frames = []
    for target in [1.0, 0.9, 0.8, 0.7, 0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2]:
        mask = sc.run_mask(sc.run, cutoff=1 - target)
        image = render(prune(sc.scene, mask), sc.cams, i)
        gone = render(prune(sc.scene, ~mask), sc.cams, i)
        kept = 100 * mask.float().mean().item()
        psnr = psnr_fast(image[None], reference[None], max_db=60).item()
        panels = [
            to_panel(image, width, [f"{kept:.0f}% kept", f"{psnr:.1f} dB vs unpruned"]),
            to_panel(gone, width, ["removed only"]),
            to_panel(error_map(image, reference), width, ["error x5"]),
        ]
        frames.append(
            sheet(panels, 3, f"{sc.name}: one genome, cutoff moving; {LABEL}")
        )
    save_gif(frames + frames[-2:0:-1], f"cutoff_{sc.name}.gif", 450)


def fitness(sc, width=280):
    fit = select_indices(len(sc.ctx["cams"]), "train", k=32)
    cams = sc.ctx["cams"].subset(fit)
    values, frames = [], []
    for i in range(len(cams)):
        reference = render(sc.scene, cams, i)
        image = render(sc.pruned, cams, i)
        values.append(psnr_fast(image[None], reference[None], max_db=60).item())
        panels = [
            to_panel(reference, width, ["unpruned", f"view {i + 1} of {len(cams)}"]),
            to_panel(image, width, ["pruned", f"{values[-1]:.1f} dB"]),
            to_panel(error_map(image, reference), width, ["error x5"]),
        ]
        top = sheet(panels, 3, f"{sc.name}: fitness views; {LABEL}")
        fig, ax = plt.subplots(
            figsize=(top.width / 100, 2.6), dpi=100, facecolor=SURFACE
        )
        ax.bar(range(len(values)), values, color=BLUE, width=0.8)
        ax.axhline(36, color=ORANGE, ls="--", lw=1.5)
        ax.axhline(41, color=AQUA, ls="--", lw=1.5)
        ax.set_xlim(-1, len(cams))
        ax.set_ylim(30, 60)
        _style(
            ax,
            f"mean {np.mean(values):.1f} dB (floor 41, green), "
            f"worst {min(values):.1f} dB (floor 36, orange)",
        )
        fig.tight_layout()
        chart = canvas_image(fig)
        plt.close(fig)
        frame = Image.new("RGB", (top.width, top.height + chart.height))
        frame.paste(top, (0, 0))
        frame.paste(chart, (0, top.height))
        frames.append(frame)
    save_gif(frames, f"fitness_{sc.name}.gif", 300, hold=12)


def orbit(sc, width=280, count=32):
    train = sc.ctx["cams"].subset(sc.ctx["train_idx"])
    cams = path_cameras(orbit_path(train, count), train)
    removed = prune(sc.scene, ~sc.mask)
    kept = 100 * sc.mask.float().mean().item()
    frames = []
    for i in range(count):
        panels = [
            to_panel(render(sc.scene, cams, i), width, ["unpruned"]),
            to_panel(render(sc.pruned, cams, i), width, [f"{kept:.0f}% kept"]),
            to_panel(render(removed, cams, i), width, ["removed only"]),
        ]
        frames.append(sheet(panels, 3, f"{sc.name}: new camera path; {LABEL}"))
    save_gif(frames, f"orbit_{sc.name}.gif", 120)


CPU = dict(
    pipeline=pipeline,
    search=search,
    views=views,
    loso=loso,
    finetune=finetune,
    small=small,
)
GPU = dict(score=score, cutoff=cutoff, fitness=fitness, orbit=orbit)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("what", nargs="+", choices=list(CPU) + list(GPU))
    parser.add_argument("--scene", nargs="+", default=["counter"], choices=SCENES)
    args = parser.parse_args()

    renders = [w for w in args.what if w in GPU]
    for name in args.scene:
        for w in args.what:
            if w in CPU and not (w in ("pipeline", "loso") and name != args.scene[0]):
                CPU[w](name)
        if renders:
            sc = Scene(name)
            for w in renders:
                GPU[w](sc)
            del sc
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
