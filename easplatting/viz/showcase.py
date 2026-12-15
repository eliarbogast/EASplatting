"""showcase.py — presentation figures from the finished runs, written to figures/showcase/.

    GPU:  python -m easplatting.viz.showcase stills steps evolution race --scene counter
          python -m easplatting.viz.showcase halfres          (bicycle, 4-gene runs)
          python -m easplatting.viz.showcase export --scene counter   (pruned .ply, results/showcase/)
    CPU:  python -m easplatting.viz.showcase table bars

The genome shown is the median-kept feasible GA run of the main study (results/weighted/<scene>_t41_w36),
not the best seed; the views are the median and the worst test view of that genome.
Everything is full resolution, against the unpruned render, search floors 41 / 36, pass 40 / 35.
"""

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from easplatting.runs.experiment import scene_paths, setup_scene
from easplatting.runs.weighted import SCENES, NEW_SCENES, feature_ranks, run_mask
from easplatting.scene.gs_loader import load_scene, prune, save_ply
from easplatting.scene.metrics import psnr_fast
from easplatting.scene.render import render_views
from easplatting.viz.orbit import load_genome_mask, to_panel

MAIN = "_t41_w36"
OUT = Path("figures/showcase")
LABEL = "full res, search floors 41 / 36 dB, pass 40 / 35 dB"
ALL = SCENES + NEW_SCENES


def load_summary(scene):
    return json.loads(Path(f"results/weighted/{scene}{MAIN}/summary.json").read_text())


def median_run(summary, method):
    # the feasible run of the middle kept fraction
    runs = [r for r in summary["runs"] if r["method"] == method and r["feasible"]]
    runs.sort(key=lambda r: r["kept"])
    return runs[(len(runs) - 1) // 2] if runs else None


def render_one(splats, cams, i):
    return render_views(splats, cams, [i])[0]


def view_psnr(splats, reference, cams, i):
    image = render_one(splats, cams, i)
    return psnr_fast(image[None], reference[None], max_db=60).item()


def error_map(image, reference):
    return ((image - reference).abs() * 5).clamp(0, 1)


def to_pil(image, width):
    pixels = (image.clamp(0, 1) * 255).round().byte().cpu().numpy()
    height = round(width * pixels.shape[0] / pixels.shape[1])
    return Image.fromarray(pixels).resize((width, height), Image.LANCZOS)


def sheet(panels, columns, title):
    # panels in a grid under a one line title
    width, height = panels[0].size
    rows = -(-len(panels) // columns)
    font = ImageFont.load_default(size=max(width // 32, 12))
    band = int(font.size * 2)
    out = Image.new("RGB", (columns * width, rows * height + band), (252, 252, 251))
    ImageDraw.Draw(out).text(
        (band // 4, band // 4), title, font=font, fill=(11, 11, 11)
    )
    for i, panel in enumerate(panels):
        out.paste(panel, ((i % columns) * width, band + (i // columns) * height))
    return out


class Scene:
    # one scene with the median GA genome and the views to show

    def __init__(self, name):
        self.name = name
        self.summary = load_summary(name)
        self.ctx = setup_scene(name, 4, "max", 1.0)
        self.scene = self.ctx["scene"]
        self.cams = self.ctx["cams"].subset(self.ctx["test_idx"])
        self.ranks = feature_ranks(name, self.ctx)
        self.run = median_run(self.summary, "ga")
        self.mask = self.run_mask(self.run)
        self.pruned = prune(self.scene, self.mask)
        self.views = self.pick_views()

    def run_mask(self, run, cutoff=None):
        genome = list(run["genome"])
        if cutoff is not None:
            genome[-1] = cutoff
        return run_mask(self.ranks, run["method"], genome, self.summary["features"]).to(
            self.scene["means"].device
        )

    def pick_views(self):
        # the median and the worst test view of the genome
        values = []
        for i in range(len(self.cams)):
            reference = render_one(self.scene, self.cams, i)
            values.append(view_psnr(self.pruned, reference, self.cams, i))
        order = np.argsort(values)
        return dict(
            median=int(order[len(order) // 2]), worst=int(order[0]), values=values
        )

    def caption(self, i):
        name = Path(str(self.cams.names[i])).stem
        return f"{self.name}, test view {name}, {self.cams.widths[i]}x{self.cams.heights[i]}"


def stills(sc, width=800):
    # unpruned | pruned | removed only | error x5, for the median and the worst view
    out = OUT / sc.name
    out.mkdir(parents=True, exist_ok=True)
    kept = 100 * sc.mask.float().mean().item()
    removed = prune(sc.scene, ~sc.mask)
    for tag in ("median", "worst"):
        i = sc.views[tag]
        reference = render_one(sc.scene, sc.cams, i)
        image = render_one(sc.pruned, sc.cams, i)
        gone = render_one(removed, sc.cams, i)
        psnr = sc.views["values"][i]
        panels = [
            to_panel(reference, width, ["unpruned", f"{len(sc.mask):,} gaussians"]),
            to_panel(
                image,
                width,
                [
                    "pruned (EA genome)",
                    f"{kept:.1f}% kept",
                    f"{psnr:.1f} dB vs unpruned",
                ],
            ),
            to_panel(
                gone, width, ["removed only", f"{100 - kept:.1f}% of the gaussians"]
            ),
            to_panel(error_map(image, reference), width, ["error x5 vs unpruned"]),
        ]
        title = f"{sc.caption(i)} ({tag}); {LABEL}"
        sheet(panels, 2, title).save(out / f"stills_{tag}.jpg", quality=90)
        if tag == "median":
            to_pil(reference, 360).save(out / "thumb_unpruned.jpg", quality=90)
            to_pil(image, 360).save(out / "thumb_pruned.jpg", quality=90)
    meta = dict(
        seed=sc.run["seed"],
        kept=sc.run["kept"],
        median_view=sc.views["median"],
        worst_view=sc.views["worst"],
    )
    (out / "meta.json").write_text(json.dumps(meta))


def jpeg_base64(image, width):
    buffer = io.BytesIO()
    to_pil(image, width).save(buffer, "JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode()


WIPE_PAGE = """<!doctype html><meta charset=utf-8><title>{title}</title>
<style>body{{font:16px sans-serif;margin:1em;background:#fcfcfb;color:#0b0b0b}}
#box{{position:relative;max-width:1100px}}#box img{{width:100%;display:block}}
#top{{position:absolute;left:0;top:0}}label{{display:block;margin:.5em 0}}
.tag{{position:absolute;top:8px;padding:2px 8px;background:#000a;color:#fff}}</style>
<h3>{title}</h3><p>{label}. Left of the line: unpruned. Right: pruned.</p>
<div id=box><img id=base src="data:image/jpeg;base64,{base}"><img id=top>
<span class=tag style="left:8px">unpruned</span><span class=tag id=cap style="right:8px"></span></div>
<label>wipe <input id=wipe type=range min=0 max=100 value=50></label>
<label>kept <input id=step type=range min=0 max={last} value={last}> <b id=pct></b></label>
<script>const S={steps};const top=document.getElementById('top');
function draw(){{const s=S[+step.value];top.src=s.src;
cap.textContent=s.kept+'% kept, '+s.psnr+' dB';pct.textContent=s.kept+'% kept';
top.style.clipPath='inset(0 0 0 '+wipe.value+'%)'}}
wipe.oninput=step.oninput=draw;draw()</script>"""


def steps(sc, width=640):
    # the same genome at 100 -> 40% kept: a strip and a wipe slider
    out = OUT / sc.name
    out.mkdir(parents=True, exist_ok=True)
    i = sc.views["median"]
    reference = render_one(sc.scene, sc.cams, i)
    own = sc.mask.float().mean().item()
    targets = [1.0, 0.8, 0.6, 0.5, 0.4]
    if abs(own - 0.4) > 0.02:
        targets.append(own)
    panels, entries = [], []
    for target in targets:
        mask = sc.run_mask(sc.run, cutoff=1 - target)
        image = render_one(prune(sc.scene, mask), sc.cams, i)
        kept = 100 * mask.float().mean().item()
        psnr = psnr_fast(image[None], reference[None], max_db=60).item()
        text = "unpruned" if target == 1.0 else f"{psnr:.1f} dB vs unpruned"
        panels.append(to_panel(image, width, [f"{kept:.0f}% kept", text]))
        src = "data:image/jpeg;base64," + jpeg_base64(image, 1100)
        entries.append(dict(src=src, kept=f"{kept:.0f}", psnr=f"{psnr:.1f}"))
    title = f"{sc.caption(i)}: one genome's weights, cutoff moved; {LABEL}"
    sheet(panels, 3, title).save(out / "steps.jpg", quality=90)
    page = WIPE_PAGE.format(
        title=f"{sc.name}: pruning steps",
        label=LABEL,
        base=jpeg_base64(reference, 1100),
        last=len(entries) - 1,
        steps=json.dumps(entries),
    )
    (out / "wipe.html").write_text(page)


def evolution(sc, width=420):
    # the best mask after each generation of the median GA run, on one view
    out = OUT / sc.name
    out.mkdir(parents=True, exist_ok=True)
    rows = [
        json.loads(line)
        for line in Path(f"results/weighted/{sc.name}{MAIN}/log.jsonl").open()
    ]
    rows = [r for r in rows if r["method"] == "ga" and r["seed"] == sc.run["seed"]]
    rows.sort(key=lambda r: r["eval"])
    parents, children = 32, 64
    generations = (len(rows) - parents) // children
    i = sc.views["median"]
    reference = render_one(sc.scene, sc.cams, i)
    frames, picks = [], list(range(generations + 1))
    for g in picks:
        seen = rows[: parents + children * g]
        best = max(seen, key=lambda r: r["fitness"])
        mask = run_mask(sc.ranks, "ga", best["genome"], sc.summary["features"]).to(
            sc.scene["means"].device
        )
        image = render_one(prune(sc.scene, mask), sc.cams, i)
        gone = render_one(prune(sc.scene, ~mask), sc.cams, i)
        psnr = psnr_fast(image[None], reference[None], max_db=60).item()
        kept = 100 * mask.float().mean().item()
        state = "feasible" if best["fitness"] >= 0 else "not yet feasible"
        lines = [
            f"generation {g}",
            f"{len(seen)} evaluations",
            f"best: {kept:.1f}% kept ({state})",
        ]
        left = to_panel(image, width, lines + [f"{psnr:.1f} dB on this view"])
        right = to_panel(gone, width, ["removed only"])
        frame = Image.new("RGB", (2 * width, left.height))
        frame.paste(left, (0, 0))
        frame.paste(right, (width, 0))
        frames.append(frame)
    hold = frames + [frames[-1]] * 8
    hold[0].save(
        out / "evolution.gif",
        save_all=True,
        append_images=hold[1:],
        duration=350,
        loop=0,
    )
    chosen = sorted({0, 1, 3, generations // 2, generations})
    sheet(
        [frames[g] for g in chosen],
        1,
        f"{sc.caption(i)}: EA seed {sc.run['seed']}; {LABEL}",
    ).save(out / "evolution.jpg", quality=90)


def race(sc, width=520):
    # the methods at equal budget: median-kept feasible run of each, render and error
    out = OUT / sc.name
    out.mkdir(parents=True, exist_ok=True)
    names = dict(sweep="1-D sweep", random="random", cmaes="CMA-ES", ga="EA")
    for tag in ("median", "worst"):
        i = sc.views[tag]
        reference = render_one(sc.scene, sc.cams, i)
        top, bottom = [to_panel(reference, width, ["unpruned"])], [
            to_panel(torch.zeros_like(reference), width, ["error x5 vs unpruned"])
        ]
        for method, label in names.items():
            run = median_run(sc.summary, method)
            if run is None:
                continue
            mask = sc.run_mask(run)
            image = render_one(prune(sc.scene, mask), sc.cams, i)
            psnr = psnr_fast(image[None], reference[None], max_db=60).item()
            kept = 100 * mask.float().mean().item()
            top.append(
                to_panel(image, width, [label, f"{kept:.1f}% kept", f"{psnr:.1f} dB"])
            )
            bottom.append(to_panel(error_map(image, reference), width, [label]))
        title = f"{sc.caption(i)} ({tag}): median-kept seed of each method, equal evaluations; {LABEL}"
        sheet(top + bottom, 5, title).save(out / f"race_{tag}.jpg", quality=90)


def transfer(sc, width=520):
    # leave-one-scene-out genomes on the unseen scene, next to its own sweep and ga
    out = OUT / sc.name
    out.mkdir(parents=True, exist_ok=True)
    path = Path(f"results/loso/{sc.name}{MAIN}_7s/summary.json")
    if not path.exists():
        return
    borrowed = json.loads(path.read_text())
    picks = [("own 1-D sweep", median_run(sc.summary, "sweep"))]
    for method, label in (("ga", "borrowed EA"), ("mean", "averaged EA genomes")):
        run = median_run(
            dict(
                runs=[
                    dict(r["calibrated"], method=r["method"], feasible=r["feasible"])
                    for r in borrowed["runs"]
                ]
            ),
            method,
        )
        picks.append((label, run and dict(run, method=method)))
    picks.append(("own EA", sc.run))
    for tag in ("median", "worst"):
        i = sc.views[tag]
        reference = render_one(sc.scene, sc.cams, i)
        top = [to_panel(reference, width, ["unpruned"])]
        bottom = [to_panel(torch.zeros_like(reference), width, ["error x5"])]
        for label, run in picks:
            if run is None:
                continue
            mask = sc.run_mask(run)
            image = render_one(prune(sc.scene, mask), sc.cams, i)
            psnr = psnr_fast(image[None], reference[None], max_db=60).item()
            kept = 100 * mask.float().mean().item()
            lines = [label, f"{kept:.1f}% kept", f"{psnr:.1f} dB"]
            top.append(to_panel(image, width, lines))
            bottom.append(to_panel(error_map(image, reference), width, [label]))
        title = f"{sc.caption(i)} ({tag} view of own EA): leave one scene out; {LABEL}"
        sheet(top + bottom, len(top), title).save(
            out / f"transfer_{tag}.jpg", quality=90
        )


def halfres(width=640):
    # the half-res protocol's genome on full-res views, next to the full-res protocol's
    out = OUT / "bicycle"
    out.mkdir(parents=True, exist_ok=True)
    names = dict(
        half="bicycle_4g_v32_w35_imax", full="bicycle_4g_v32_w35_imax_res1_sres1"
    )
    masks, runs = {}, {}
    for key, name in names.items():
        summary = json.loads(Path(f"results/{name}/summary.json").read_text())
        run = median_run(summary, "ga")
        ctx, mask = load_genome_mask(summary, run)
        masks[key], runs[key] = mask.cpu(), run
        if key == "half":
            scene, cams, train_idx = ctx["scene"], ctx["cams"], ctx["train_idx"]
        del ctx
        torch.cuda.empty_cache()
    from easplatting.scene.render import select_indices

    fit = select_indices(len(cams), "train", k=32)
    views = cams.subset(fit)
    pruned = {k: prune(scene, m.to(scene["means"].device)) for k, m in masks.items()}
    values = []
    for j in range(len(fit)):
        reference = render_one(scene, views, j)
        values.append(view_psnr(pruned["half"], reference, views, j))
    j = int(np.argmin(values))
    reference = render_one(scene, views, j)
    image = {k: render_one(p, views, j) for k, p in pruned.items()}
    psnr = {
        k: psnr_fast(v[None], reference[None], max_db=60).item()
        for k, v in image.items()
    }
    kept = {k: 100 * m.float().mean().item() for k, m in masks.items()}
    panels = [
        to_panel(reference, width, ["unpruned"]),
        to_panel(
            image["half"],
            width,
            [
                "half-res scores and views",
                f"{kept['half']:.1f}% kept",
                f"{psnr['half']:.1f} dB here",
            ],
        ),
        to_panel(
            image["full"],
            width,
            [
                "full-res scores and views",
                f"{kept['full']:.1f}% kept",
                f"{psnr['full']:.1f} dB here",
            ],
        ),
        to_panel(
            error_map(image["half"], reference), width, ["error x5, half-res genome"]
        ),
    ]
    name = Path(str(views.names[j])).stem
    title = (
        f"bicycle train view {name}, full res render: the half-res search's worst view"
        f" (4-gene, EA seeds {runs['half']['seed']} / {runs['full']['seed']}, floors 40 / 35)"
    )
    sheet(panels, 2, title).save(out / "halfres_failure.jpg", quality=90)


def export(name):
    # the median GA genome as a standard 3DGS .ply, to open in a viewer
    summary = load_summary(name)
    run = median_run(summary, "ga")
    ctx = setup_scene(name, 4, "max", 1.0)
    ranks = feature_ranks(name, ctx)
    mask = run_mask(ranks, "ga", run["genome"], summary["features"]).cpu()
    raw = load_scene(scene_paths(name)[0])
    path = Path("results/showcase") / f"{name}_ga_pruned.ply"
    path.parent.mkdir(parents=True, exist_ok=True)
    save_ply(prune(raw, mask), path)
    print(f"{path}: {mask.sum().item():,} of {len(mask):,} gaussians")


def table(font_size=22):
    # cross-scene table: thumbnails, size, quality against the photo, FPS
    heads = ["scene", "unpruned", "pruned (EA)", "kept", "PSNR vs photo", "FPS"]
    cell_w, cell_h = 360, 240
    widths = [170, cell_w, cell_w, 130, 260, 260]
    font = ImageFont.load_default(size=font_size)
    rows = []
    for name in ALL:
        folder = OUT / name
        if not (folder / "meta.json").exists():
            continue
        meta = json.loads((folder / "meta.json").read_text())
        data = json.loads(Path(f"figures/photo_eval/{name}.json").read_text())["rows"]
        base = next(r for r in data if r["method"] == "unpruned")
        ga = next(r for r in data if r["method"] == "ga" and r["seed"] == meta["seed"])
        rows.append((name, folder, base, ga))
    out = Image.new("RGB", (sum(widths), 60 + len(rows) * cell_h + 50), (252, 252, 251))
    draw = ImageDraw.Draw(out)
    x = 0
    for head, w in zip(heads, widths):
        draw.text((x + 10, 15), head, font=font, fill=(11, 11, 11))
        x += w
    for k, (name, folder, base, ga) in enumerate(rows):
        y = 60 + k * cell_h
        texts = [
            name,
            None,
            None,
            f"{100 * ga['kept']:.0f}%",
            f"{base['psnr']:.2f} -> {ga['psnr']:.2f}",
            f"{base['fps']:.0f} -> {ga['fps']:.0f} ({ga['fps'] / base['fps']:.2f}x)",
        ]
        x = 0
        for text, w, thumb in zip(
            texts,
            widths,
            [None, "thumb_unpruned.jpg", "thumb_pruned.jpg", None, None, None],
        ):
            if thumb:
                out.paste(Image.open(folder / thumb), (x, y))
            else:
                draw.text(
                    (x + 10, y + cell_h // 2 - 20), text, font=font, fill=(11, 11, 11)
                )
            x += w
    note = "median-kept EA seed per scene; test views, full res, floors 41 / 36 (pass 40 / 35); FPS on an RTX 5070 Ti"
    draw.text(
        (10, out.height - 40),
        note,
        font=ImageFont.load_default(size=18),
        fill=(82, 81, 78),
    )
    out.save(OUT / "cross_scene.jpg", quality=90)


def bars():
    # per-view PSNR of the median GA genome on every camera view, one panel per scene
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [n for n in ALL if Path(f"figures/unseen_views/{n}{MAIN}.json").exists()]
    fig, axes = plt.subplots(
        len(names), 1, figsize=(14, 2.3 * len(names)), squeeze=False
    )
    for ax, name in zip(axes[:, 0], names):
        data = json.loads(Path(f"figures/unseen_views/{name}{MAIN}.json").read_text())
        meta = OUT / name / "meta.json"
        seed = json.loads(meta.read_text())["seed"] if meta.exists() else None
        ga = [r for r in data["runs"] if r["method"] == "ga"]
        ga.sort(key=lambda r: r["kept"])
        run = next((r for r in ga if r["seed"] == seed), ga[(len(ga) - 1) // 2])
        sweep = next(r for r in data["runs"] if r["method"] == "sweep")
        fit, test = set(data["fit"]), set(data["test"])
        colors = [
            "#1f77b4" if i in fit else "#d95f02" if i in test else "#9a9a9a"
            for i in range(len(run["psnr"]))
        ]
        ax.bar(range(len(run["psnr"])), run["psnr"], color=colors, width=0.9)
        ax.plot(sweep["psnr"], "k.", ms=2, label="1-D sweep")
        ax.axhline(35, color="#b00020", ls="--", lw=1)
        # fit the axis to both runs, the floor stays in view
        both = run["psnr"] + sweep["psnr"]
        ax.set_ylim(min(min(both), 35) - 2, max(both) + 2)
        ax.set_xlim(-1, len(run["psnr"]))
        ax.set_title(
            f"{name}: EA seed {run['seed']}, {100 * run['kept']:.1f}% kept;"
            f" 1-D sweep {100 * sweep['kept']:.1f}% kept",
            loc="left",
            fontsize=10,
        )
        ax.set_ylabel("dB vs unpruned")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig.legend(
        handles=[
            Patch(color="#1f77b4", label="fitness view (searched)"),
            Patch(color="#d95f02", label="test view"),
            Patch(color="#9a9a9a", label="other train view"),
            Line2D([], [], color="k", marker=".", ls="", label="1-D max sweep"),
            Line2D([], [], color="#b00020", ls="--", label="35 dB worst-view floor"),
        ],
        ncol=5,
        fontsize=8,
        loc="upper center",
    )
    axes[-1, 0].set_xlabel(f"camera view (name order); {LABEL}")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "per_view_psnr.png", dpi=130)


STEPS = dict(
    stills=stills, steps=steps, evolution=evolution, race=race, transfer=transfer
)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "what",
        nargs="+",
        choices=list(STEPS) + ["halfres", "export", "table", "bars"],
    )
    parser.add_argument("--scene", nargs="+", default=["counter"], choices=ALL)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    gpu = [w for w in args.what if w in STEPS]
    for name in args.scene if gpu else []:
        sc = Scene(name)
        for w in gpu:
            STEPS[w](sc)
        del sc
        torch.cuda.empty_cache()
    if "export" in args.what:
        for name in args.scene:
            export(name)
    if "halfres" in args.what:
        halfres()
    if "table" in args.what:
        table()
    if "bars" in args.what:
        bars()


if __name__ == "__main__":
    main()
