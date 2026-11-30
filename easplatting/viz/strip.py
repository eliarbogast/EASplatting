"""strip.py — renders of the best genomes of each method (GPU).

    python -m easplatting.viz.strip results/<run>
    python -m easplatting.viz.strip --all

Columns: unpruned, GA, importance sweep, opacity sweep. Two test views (GA's worst and
median) with renders, error maps and a 4x zoom. Writes renders.jpg and images/.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from easplatting.pruning.genome import decode
from easplatting.scene.gs_loader import prune
from easplatting.scene.metrics import psnr_fast
from easplatting.scene.render import render_views
from easplatting.pruning.thresholds import keep_mask

SURFACE, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"
CAPTION = {
    "ga": "GA best",
    "sweep_importance": "importance sweep",
    "sweep_opacity": "opacity sweep",
}
ERR_MAX = 0.25  # |difference| that maps to the brightest color
KEY = {
    "ga": "ga_best",
    "sweep_importance": "importance_sweep",
    "sweep_opacity": "opacity_sweep",
}
ZOOM = 4  # the zoom window is 1/ZOOM of the image in each dimension


def pick_genomes(runs):
    # {method: run summary} of the feasible run with the fewest Gaussians, for each method that is shown.
    best = {}
    for r in runs:
        if (
            r["method"] in CAPTION
            and r["feasible"]
            and (r["method"] not in best or r["kept"] < best[r["method"]]["kept"])
        ):
            best[r["method"]] = r
    return {m: best[m] for m in CAPTION if m in best}


def worst_window(err, zoom=ZOOM):
    # Top-left (y, x) and size (h, w) of the window with the largest mean error in an (H, W) error map.
    H, W = err.shape
    h, w = H // zoom, W // zoom
    pooled = F.avg_pool2d(
        err[None, None], (h, w), stride=(max(h // 8, 1), max(w // 8, 1))
    )[0, 0]
    iy, ix = divmod(int(pooled.argmax()), pooled.shape[1])
    return iy * max(h // 8, 1), ix * max(w // 8, 1), h, w


def _png(t, path):
    # Lossless PNG from a float (H, W, 3) or (H, W) tensor in [0, 1] (8-bit, no resizing).
    Image.fromarray((t.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy()).save(path)


def save_images(img_dir, view, vname, test_name, cols, imgs, ref, window):
    # Every render, error map and zoom crop of one view as its own lossless full-resolution PNG; returns index records.
    y, x, h, w = window
    records = []
    for (cname, run), img in zip(cols, imgs):
        base = f"{view}__" + ("unpruned" if run is None else KEY[run["method"]])
        if run is None:
            label, p = "unpruned (reference)", None
        else:
            p = psnr_fast(img[None], ref[None], max_db=60).item()
            base += f"__{100 * run['kept']:.1f}pct_kept__{p:.1f}dB"
            label = f"{cname}: {100 * run['kept']:.1f}% of Gaussians kept, {p:.1f} dB PSNR vs unpruned"
            _png(
                (img - ref).abs().mean(-1).clamp(0, ERR_MAX) / ERR_MAX,
                img_dir / f"{base}__error.png",
            )
        _png(img, img_dir / f"{base}.png")
        _png(img[y : y + h, x : x + w], img_dir / f"{base}__zoom{ZOOM}x.png")
        records.append(
            dict(
                view=view,
                view_name=vname,
                test_image=test_name,
                column=cname,
                label=label,
                file=f"{base}.png",
                error=None if run is None else f"{base}__error.png",
                zoom=f"{base}__zoom{ZOOM}x.png",
                kept_pct=None if run is None else round(100 * run["kept"], 2),
                psnr_db=None if p is None else round(p, 2),
                size_px=[img.shape[1], img.shape[0]],
                zoom_box_xywh=[x, y, w, h],
            )
        )
    return records


def write_index(img_dir, title, records):
    (img_dir / "index.json").write_text(json.dumps(records, indent=1))
    lines = [
        f"# {title}",
        "",
        "Lossless full-resolution PNGs (8-bit, not resized). Error map: black = identical, white = pixel error >= "
        f"{ERR_MAX:g} of full brightness. `zoom{ZOOM}x` = the yellow box of `../renders.jpg` (the window, 1/{ZOOM} of the image's width and height, where the GA genome's error is "
        "highest, the same for every column of a view) cut out at native pixels; the overview shows it {ZOOM}x larger. PSNR is against the unpruned render of the same view.",
        "",
    ]
    for view in dict.fromkeys(r["view"] for r in records):
        rs = [r for r in records if r["view"] == view]
        lines += [
            f"## {rs[0]['view_name']} (test image `{rs[0]['test_image']}`, {rs[0]['size_px'][0]}x{rs[0]['size_px'][1]})",
            "",
            "| | render | error map | zoom |",
            "|---|---|---|---|",
        ]
        for r in rs:
            cell = lambda f: (
                f'<a href="{f}"><img src="{f}" width="260"></a>' if f else ""
            )
            lines.append(
                f"| **{r['label']}**<br>`{r['file']}` | {cell(r['file'])} | {cell(r['error'])} | {cell(r['zoom'])} |"
            )
        lines.append("")
    (img_dir / "README.md").write_text("\n".join(lines))


@torch.no_grad()
def render_strip(run_dir, ctx=None, out=None):
    from easplatting.runs.experiment import setup_scene

    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text())
    args, picks = summary["args"], pick_genomes(summary["runs"])
    if "ga" not in picks:
        return None
    ctx = ctx or setup_scene(
        args["scene"],
        args["genes"],
        args.get("importance", "sum"),
        args.get("score_scale", 0.5),
    )
    scene, stats, bounds, cams = ctx["scene"], ctx["stats"], ctx["bounds"], ctx["cams"]
    test = cams.subset(ctx["test_idx"])
    base = render_views(scene, test, batch_size=4)

    def pruned(run):
        return prune(scene, keep_mask(stats, *decode(run["genome"], bounds)))

    ga_psnr = psnr_fast(
        render_views(pruned(picks["ga"]), test, batch_size=4), base, max_db=60
    )
    order = ga_psnr.argsort()
    views = [
        ("worst test view", int(order[0])),
        ("median test view", int(order[len(order) // 2])),
    ]

    cols = [("unpruned", None)] + [(CAPTION[m], r) for m, r in picks.items()]
    n = len(cols)
    img_dir = (Path(out).parent if out else run_dir) / "images"
    img_dir.mkdir(exist_ok=True)
    records = []
    fig, axes = plt.subplots(
        3 * len(views),
        n,
        figsize=(3.6 * n, 2.0 * 3 * len(views) + 0.8),
        facecolor=SURFACE,
        constrained_layout=True,
    )
    fig.suptitle(
        f"{args['scene']}: what the best genomes look like ({run_dir.name})",
        x=0.01,
        ha="left",
        fontsize=11,
        color=INK,
        fontweight="bold",
    )
    for vi, (vname, v) in enumerate(views):
        ref = base[v]
        imgs = [
            (
                ref
                if run is None
                else render_views(pruned(run), test, [v], batch_size=1)[0]
            )
            for _, run in cols
        ]
        y, x, h, w = worst_window(
            (imgs[1] - ref).abs().mean(-1)
        )  # window chosen on the GA genome's error
        stem = Path(str(test.names[v])).stem
        records += save_images(
            img_dir,
            f"{vname.split()[0]}_view_{stem}",
            vname,
            stem,
            cols,
            imgs,
            ref,
            (y, x, h, w),
        )
        for ci, ((cname, run), img) in enumerate(zip(cols, imgs)):
            top, err_ax, zoom_ax = (
                axes[3 * vi, ci],
                axes[3 * vi + 1, ci],
                axes[3 * vi + 2, ci],
            )
            for a in (top, err_ax, zoom_ax):
                a.set_xticks([])
                a.set_yticks([])
                for sp in a.spines.values():
                    sp.set_visible(False)
            if run is None:
                caption = "unpruned (reference)"
                err_ax.text(
                    0.04,
                    0.5,
                    f"error row: |pruned - unpruned|\nblack = identical\nwhite = off by >= {ERR_MAX:g}\n(of full brightness)\n\nzoom row: {ZOOM}x crop of the\nyellow box (worst spot of\nthe GA genome)",
                    fontsize=8.5,
                    color=INK2,
                    va="center",
                    transform=err_ax.transAxes,
                )
            else:
                p = psnr_fast(img[None], ref[None], max_db=60).item()
                caption = f"{cname}: {100 * run['kept']:.1f}% kept, {p:.1f} dB"
                err = (img - ref).abs().mean(-1).clamp(0, ERR_MAX) / ERR_MAX
                err_ax.imshow(err.cpu().numpy(), cmap="gray", vmin=0, vmax=1)
            top.imshow(img.clamp(0, 1).cpu().numpy())
            top.add_patch(
                Rectangle((x, y), w, h, fill=False, edgecolor="#f5d90a", linewidth=1.6)
            )
            top.set_title(caption, fontsize=9, color=INK, loc="left")
            zoom_ax.imshow(img[y : y + h, x : x + w].clamp(0, 1).cpu().numpy())
            if ci == 0:
                top.set_ylabel(
                    f"{vname}\n#{Path(str(test.names[v])).stem}",
                    fontsize=8.5,
                    color=INK2,
                )
    write_index(
        img_dir, f"{args['scene']}: individual renders ({run_dir.name})", records
    )
    out = Path(out or run_dir / "renders.jpg")
    fig.savefig(out, dpi=100, facecolor=SURFACE, pil_kwargs=dict(quality=85))
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("run", nargs="?", help="results/<run> directory")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    runs = (
        sorted(p.parent for p in Path("results").glob("*/summary.json"))
        if a.all
        else [Path(a.run)]
    )
    from easplatting.runs.experiment import setup_scene

    ctxs = {}
    for r in runs:
        args = json.loads((r / "summary.json").read_text())["args"]
        key = (
            args["scene"],
            args["genes"],
            args.get("importance", "sum"),
            args.get("score_scale", 0.5),
        )
        if key not in ctxs:
            ctxs.clear()  # one scene on the GPU at a time
            ctxs[key] = setup_scene(*key)
        print(render_strip(r, ctxs[key]), flush=True)


if __name__ == "__main__":
    main()
