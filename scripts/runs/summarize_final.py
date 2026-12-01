"""Tables from figures/unseen_views and figures/photo_eval (run_final_checks.sh).

    python scripts/runs/summarize_final.py

"Pass" means mean >= 40 dB and worst view >= 35 dB against the unpruned render.
"""

import json
from pathlib import Path

import numpy as np

SCENES = ["bonsai", "counter", "garden", "bicycle", "kitchen", "room", "stump"]
MAIN = "_t41_w36"


def load(scene, tag):
    path = Path(f"figures/unseen_views/{scene}{tag}.json")
    return json.loads(path.read_text()) if path.exists() else None


def score(report, method, views):
    # per-genome mean and worst PSNR over some views
    runs = [r for r in report["runs"] if r["method"] == method]
    mean = np.array([np.mean([r["psnr"][i] for i in views]) for r in runs])
    worst = np.array([min(r["psnr"][i] for i in views) for r in runs])
    kept = np.array([100 * r["kept"] for r in runs])
    return mean, worst, kept


def passing(mean, worst):
    return (mean >= 40) & (worst >= 35)


def view_sets(report, others=()):
    # test views, and every view no compared search used
    fit = set(report["fit"]).union(*(set(o["fit"]) for o in others))
    test = list(report["test"])
    unseen = [i for i in range(len(report["names"])) if i not in fit]
    return test, sorted(set(unseen) | set(test))


def pass_table():
    print("== runs passing on test views / on all unseen views, % kept of the passing")
    for scene in SCENES:
        report = load(scene, MAIN)
        test, unseen = view_sets(report)
        line = f"{scene:8}"
        for method in ("cmaes", "ga", "sweep", "sweep_max"):
            if not any(r["method"] == method for r in report["runs"]):
                continue
            ok = []
            for views in (test, unseen):
                mean, worst, kept = score(report, method, views)
                ok.append((passing(mean, worst), kept))
            both = ok[1][1][ok[1][0]]
            line += (
                f" | {method} {ok[0][0].sum()}/{len(ok[0][0])} ->"
                f" {ok[1][0].sum()}/{len(ok[1][0])}"
                f" kept {both.mean() if len(both) else float('nan'):.1f}"
            )
        print(line)


def variant_table(scene, tags):
    # the same seeds across tags, on views none of the compared searches used
    reports = {tag: load(scene, tag) for tag in tags}
    reports = {tag: r for tag, r in reports.items() if r}
    main = reports[MAIN]
    for tag, report in reports.items():
        others = [r for t, r in reports.items() if t != tag]
        test, unseen = view_sets(report, others)
        for method in ("cmaes", "ga"):
            if not any(r["method"] == method for r in report["runs"]):
                continue
            seeds = [r["seed"] for r in report["runs"] if r["method"] == method]
            if tag != MAIN:  # compare with the same seeds of the main run
                keep = [i for i, r in enumerate(main["runs"]) if r["seed"] in seeds]
                keep = [i for i in keep if main["runs"][i]["method"] == method]
                sub = dict(runs=[main["runs"][i] for i in keep])
                sub["runs"] = [dict(r, method=method) for r in sub["runs"]]
            for name, rep in [(tag, report)] + (
                [(MAIN + " same seeds", sub)] if tag != MAIN else []
            ):
                if tag == MAIN and len(reports) > 1:
                    continue
                for label, views in (("test", test), ("unseen by all", unseen)):
                    mean, worst, kept = score(rep, method, views)
                    held = passing(mean, worst)
                    print(
                        f"{scene} {name:24}{method:6}{label:14} kept {kept.mean():.1f}"
                        f"  mean {mean.mean():.2f} worst {worst.mean():.2f}"
                        f" (min {worst.min():.2f})  pass {held.sum()}/{len(held)}"
                    )


def photo_table():
    print("== test views against the photos: mean over seeds (std of kept)")
    for scene in SCENES:
        path = Path(f"figures/photo_eval/{scene}.json")
        if not path.exists():
            continue
        report = json.loads(path.read_text())
        rows = {}
        for row in report["rows"]:
            rows.setdefault(row["method"], []).append(row)
        base = rows["unpruned"][0]
        print(f"{scene} ({report['test_views']} views {report['size']})")
        for method, group in rows.items():
            mean = lambda key: np.mean([r[key] for r in group])
            print(
                f"  {method:14} n={len(group):2} kept {100 * mean('kept'):5.1f}"
                f"  {mean('megabytes'):6.0f} MB"
                f"  psnr {mean('psnr'):.2f} ({mean('psnr') - base['psnr']:+.2f})"
                f"  ssim {mean('ssim'):.4f} ({mean('ssim') - base['ssim']:+.4f})"
                f"  lpips {mean('lpips'):.4f} ({mean('lpips') - base['lpips']:+.4f})"
                f"  fps {mean('fps'):6.1f} (x{mean('fps') / base['fps']:.2f})"
            )


def main():
    pass_table()
    print("\n== bonsai without sum / bicycle with other fitness views")
    variant_table("bonsai", [MAIN, MAIN + "_nosum"])
    variant_table("bicycle", [MAIN, MAIN + "_cov", MAIN + "_v64"])
    print("\n== new scenes: coverage views")
    for scene in ("kitchen", "room", "stump"):
        variant_table(scene, [MAIN, MAIN + "_cov"])
    print()
    photo_table()


if __name__ == "__main__":
    main()
