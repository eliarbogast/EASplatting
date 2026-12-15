"""plot_earn.py — search curves and the plots of the two follow-up studies (CPU).

    python -m easplatting.viz.plot_earn curves transfer finetune

curves: best feasible % kept against evaluations, weighted genome, main study.
transfer: leave-one-scene-out on seven scenes, % kept per scene and arm.
finetune: photo PSNR against % kept before and after fine-tuning, plus render crops.
Writes figures/showcase/; whatever has no data yet is skipped.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from PIL import Image

from easplatting.viz.plot_run import AQUA, BLUE, GRAY, INK, ORANGE, SURFACE, _style

SCENES = ["bonsai", "counter", "garden", "bicycle", "kitchen", "room", "stump"]
TAG = "_t41_w36"
OUT = Path("figures/showcase")
METHODS = (("cmaes", "CMA-ES", AQUA), ("ga", "EA", BLUE), ("random", "random", ORANGE))
NOTE = "full res, search floors 41 / 36 dB on 32 views"
# --paper: no title inside the image (the caption carries it), written as <name>_paper.png
PAPER = False


def load(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def best_so_far(rows):
    # % kept of the best feasible genome after each evaluation, nan before the first
    rows = sorted(rows, key=lambda row: row["eval"])
    kept = [100 * r["kept"] if r["fitness"] >= 0 else np.inf for r in rows]
    best = np.minimum.accumulate(kept)
    return np.where(np.isfinite(best), best, np.nan)


def grid(title):
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.5), facecolor=SURFACE)
    if not PAPER:
        fig.suptitle(
            title,
            x=0.01,
            ha="left",
            color=INK,
            fontsize=12,
            fontweight="bold",
        )
    return fig, list(axes.flat)


def save(fig, axes, used, handles, name):
    for ax in axes[used:]:
        ax.axis("off")
    axes[used].legend(handles=handles, loc="center", frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 1 if PAPER else 0.95))
    if PAPER:
        name = name.replace(".png", "_paper.png")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=130, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {OUT / name}")


def curves():
    fig, axes = grid(f"Search progress: % of Gaussians kept (lower is better); {NOTE}")
    used = 0
    for scene in SCENES:
        folder = Path(f"results/weighted/{scene}{TAG}")
        if not (folder / "log.jsonl").exists():
            continue
        rows = [json.loads(line) for line in (folder / "log.jsonl").open()]
        ax, used = axes[used], used + 1
        sweep = next(
            r for r in load(folder / "summary.json")["runs"] if r["method"] == "sweep"
        )
        low = high = 100 * sweep["kept"]
        for method, _, color in METHODS:
            seeds = sorted({r["seed"] for r in rows if r["method"] == method})
            if not seeds:
                continue
            runs = [
                best_so_far(
                    [r for r in rows if r["method"] == method and r["seed"] == s]
                )
                for s in seeds
            ]
            length = min(len(run) for run in runs)
            table = np.stack([run[:length] for run in runs])
            # only where every seed has a feasible genome
            ready = ~np.isnan(table).any(axis=0)
            x = np.arange(1, length + 1)[ready]
            table = table[:, ready]
            ax.plot(x, np.median(table, axis=0), color=color, lw=2)
            ax.fill_between(
                x, table.min(axis=0), table.max(axis=0), color=color, alpha=0.18, lw=0
            )
            low = min(low, table.min())
        ax.axhline(100 * sweep["kept"], color=INK, ls="--", lw=1)
        _style(ax, scene)
        ax.set_ylim(low - 2, high + 15)
        ax.set_xlabel("evaluations")
        ax.set_ylabel("% kept")
    if not used:
        plt.close(fig)
        return
    handles = [
        Line2D([], [], color=c, lw=2, label=f"{n}: median, seed range")
        for _, n, c in METHODS
    ]
    handles.append(Line2D([], [], color=INK, ls="--", label="1-D sweep (final)"))
    save(fig, axes, used, handles, "search_curves.png")


def transfer_arms(scene):
    # (label, color, marker, [(kept %, passes on test views)]) of one held-out scene
    borrowed = load(f"results/loso/{scene}{TAG}_7s/summary.json")
    own = load(f"results/weighted/{scene}{TAG}/summary.json")
    if not borrowed or not own:
        return None

    def point(row):
        return 100 * row["kept"], row["test_psnr"] >= 40 and row["test_worst"] >= 35

    def picked(runs, method, view=None):
        runs = [r for r in runs if r["method"] == method and r["feasible"]]
        return [point(r[view] if view else r) for r in runs]

    return [
        ("own 1-D sweep", INK, "D", picked(own["runs"], "sweep")),
        ("borrowed EA", BLUE, "o", picked(borrowed["runs"], "ga", "calibrated")),
        ("borrowed CMA-ES", AQUA, "o", picked(borrowed["runs"], "cmaes", "calibrated")),
        (
            "averaged EA genomes",
            ORANGE,
            "s",
            picked(borrowed["runs"], "mean", "calibrated"),
        ),
        ("own EA", GRAY, "^", picked(own["runs"], "ga")),
    ]


def transfer():
    fig, axes = grid(
        "Leave one scene out: % kept on the unseen scene, cutoff re-fit"
        " (hollow = misses 40 / 35 dB on test views); full res, search floors 41 / 36"
    )
    used, handles = 0, {}
    for scene in SCENES:
        arms = transfer_arms(scene)
        if arms is None:
            continue
        ax, used = axes[used], used + 1
        for x, (label, color, marker, points) in enumerate(arms):
            handles[label] = Line2D(
                [], [], color=color, marker=marker, ls="", label=label
            )
            for k, (kept, passes) in enumerate(points):
                jitter = (
                    0.5 * (k / max(len(points) - 1, 1) - 0.5) if len(points) > 1 else 0
                )
                ax.plot(
                    x + jitter,
                    kept,
                    marker=marker,
                    ms=7,
                    mew=1.5,
                    color=color,
                    mfc=color if passes else "none",
                )
        _style(ax, scene)
        ax.set_xticks([])
        ax.set_xlim(-0.6, len(arms) - 0.4)
        ax.set_ylabel("% kept")
    if not used:
        plt.close(fig)
        return
    save(fig, axes, used, list(handles.values()), "transfer.png")


def finetune():
    reports = [load(Path(f"figures/finetune/{scene}.json")) for scene in SCENES]
    reports = [report for report in reports if report]
    if not reports:
        return
    fig, axes = grid(
        "Fine-tuning pruned scenes: test PSNR against photos, dashed = before,"
        " solid = after; 1 seed per scene, full res"
    )
    for ax, report in zip(axes, reports):
        runs = report["runs"]
        for method, label, color in (
            ("ga", "EA weights", BLUE),
            ("sweep", "max sweep", ORANGE),
        ):
            picked = sorted(
                (r for r in runs.values() if r["method"] == method),
                key=lambda r: r["kept"],
            )
            kept = [100 * r["kept"] for r in picked]
            for when, style in (("before", "--"), ("after", "-")):
                ax.plot(
                    kept,
                    [r[when]["psnr"] for r in picked],
                    style,
                    color=color,
                    marker="o",
                    lw=2,
                    label=f"{label}, {when}",
                )
        if "unpruned" in runs:
            for when, style in (("before", ":"), ("after", "-")):
                ax.axhline(
                    runs["unpruned"][when]["psnr"],
                    color=INK,
                    ls=style,
                    lw=1,
                    label=f"unpruned, {when}",
                )
        _style(ax, f"{report['scene']}, {report['steps']} steps")
        ax.set_xlabel("% of Gaussians kept")
        ax.set_ylabel("PSNR, dB")
    handles = axes[0].get_legend_handles_labels()[0]
    save(fig, axes, len(reports), handles, "finetune.png")
    for report in reports:
        crops(report["scene"])


def most_changed(a, b, width, height, step=8):
    # corner of the window where two images differ most
    diff = np.abs(np.asarray(a, float) - np.asarray(b, float)).sum(axis=2)
    total = np.zeros((diff.shape[0] + 1, diff.shape[1] + 1))
    total[1:, 1:] = diff.cumsum(axis=0).cumsum(axis=1)
    window = (
        total[height:, width:]
        - total[:-height, width:]
        - total[height:, :-width]
        + total[:-height, :-width]
    )[::step, ::step]
    y, x = np.unravel_index(window.argmax(), window.shape)
    return int(x * step), int(y * step)


def crops(scene, case="ga_20", width=520):
    # photo | unpruned | pruned and fine-tuned, the saved test view, with a zoom row
    folder = Path(f"results/finetune_images/{scene}")
    names = ["photo", "unpruned_before", f"{case}_before", f"{case}_after"]
    if not all((folder / f"{n}.png").exists() for n in names):
        return
    images = [Image.open(folder / f"{n}.png").convert("RGB") for n in names]
    full_w, full_h = images[0].size
    zoom_w, zoom_h = full_w // 5, full_h // 5
    x, y = most_changed(images[1], images[2], zoom_w, zoom_h)
    height = round(width * full_h / full_w)
    fig, axes = plt.subplots(
        2, 4, figsize=(16, 2 * 16 / 4 * height / width + 0.9), facecolor=SURFACE
    )
    titles = ["photo", "unpruned", "20 % kept", "20 % kept, fine-tuned"]
    for column, (image, title) in enumerate(zip(images, titles)):
        full, zoom = axes[0, column], axes[1, column]
        full.imshow(image)
        full.add_patch(
            plt.Rectangle((x, y), zoom_w, zoom_h, fill=False, color="white", lw=1.5)
        )
        full.set_title(title, loc="left", fontsize=10, color=INK)
        zoom.imshow(
            image.crop((x, y, x + zoom_w, y + zoom_h)).resize(
                (width, height), Image.LANCZOS
            )
        )
        full.axis("off")
        zoom.axis("off")
    fig.suptitle(
        "bottom: zoom on the region pruning changed most",
        x=0.01,
        ha="left",
        fontsize=9,
        color=INK,
    )
    fig.tight_layout()
    fig.savefig(OUT / f"finetune_{scene}.jpg", dpi=140, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {OUT / f'finetune_{scene}.jpg'}")


PLOTS = dict(curves=curves, transfer=transfer, finetune=finetune)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("what", nargs="+", choices=list(PLOTS))
    parser.add_argument(
        "--paper",
        action="store_true",
        help="no title inside the image, written as <name>_paper.png",
    )
    args = parser.parse_args()
    global PAPER
    PAPER = args.paper
    for name in args.what:
        PLOTS[name]()


if __name__ == "__main__":
    main()
