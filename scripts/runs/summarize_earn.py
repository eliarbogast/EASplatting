"""summarize_earn.py — the two "does the GA earn its place?" studies and their two
follow-ups (docs/archive/analysis_plans.md).

    python scripts/runs/summarize_earn.py

Reads results/loso/<scene>_t41_w36_7s/, results/weighted/<scene>_t41_w36/,
figures/unseen_views/ and figures/finetune/; prints what exists so far and applies the written criteria once
every scene has 10 seeds.
"""

import json
from pathlib import Path

import numpy as np

SCENES = ["bonsai", "counter", "garden", "bicycle", "kitchen", "room", "stump"]
TAG = "_t41_w36"


def load(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def passes(row):
    # strictly 40 / 35 on test views
    return row["test_psnr"] >= 40 and row["test_worst"] >= 35


def holm(p_values):
    order = np.argsort(p_values)
    adjusted, largest = np.empty(len(p_values)), 0.0
    for rank, i in enumerate(order):
        largest = max(largest, (len(p_values) - rank) * p_values[i])
        adjusted[i] = min(largest, 1.0)
    return adjusted


def transfer_study():
    table = {}
    for scene in SCENES:
        borrowed = load(f"results/loso/{scene}{TAG}_7s/summary.json")
        own = load(f"results/weighted/{scene}{TAG}/summary.json")
        if not borrowed or not own:
            continue
        sweep = next(r for r in own["runs"] if r["method"] == "sweep")
        ga = [r for r in own["runs"] if r["method"] == "ga" and r["feasible"]]
        row = dict(
            sweep=100 * sweep["kept"],
            sweep_pass=float(passes(sweep)),
            own_ga=100 * np.mean([r["kept"] for r in ga]),
        )
        print(
            f"\n{scene}: own sweep {row['sweep']:.1f}% (test pass"
            f" {int(row['sweep_pass'])}), own GA {row['own_ga']:.1f}%"
        )
        for method, view in (
            ("ga", "calibrated"),
            ("cmaes", "calibrated"),
            ("mean", "calibrated"),
            ("sweep", "zero_shot"),
        ):
            runs = [r for r in borrowed["runs"] if r["method"] == method]
            rows = [r[view] for r in runs if r["feasible"]]
            if not rows:
                continue
            kept = 100 * np.array([r["kept"] for r in rows])
            passed = sum(r["test_pass"] for r in rows)
            fitted = sum(r["fit_ok"] for r in rows)
            # "sweep" is already the scene's own sweep
            name = "joint_sweep" if method == "sweep" else method
            row[name] = dict(kept=kept, share=passed / len(rows))
            print(
                f"  {method:>6} {view:>10}: {kept.mean():5.1f} ± "
                f"{kept.std(ddof=1) if len(kept) > 1 else 0:3.1f}% kept,"
                f" test pass {passed}/{len(rows)}, floors on fitness views"
                f" {fitted}/{len(rows)}, infeasible in training {len(runs) - len(rows)}"
            )
        table[scene] = row

    done = [s for s in table if "ga" in table[s] and len(table[s]["ga"]["kept"]) >= 10]
    if len(done) < len(SCENES):
        print(f"\nstudy 1: preliminary, {len(done)} of 7 scenes at 10 GA seeds")
        return
    from scipy.stats import wilcoxon

    smaller = sum(table[s]["sweep"] - table[s]["ga"]["kept"].mean() >= 2 for s in done)
    near = sum(table[s]["ga"]["kept"].mean() - table[s]["own_ga"] <= 2 for s in done)
    ga_pass = sum(table[s]["ga"]["share"] for s in done)
    sweep_pass = sum(table[s]["sweep_pass"] for s in done)
    p = holm(
        [wilcoxon(table[s]["ga"]["kept"] - table[s]["sweep"]).pvalue for s in done]
    )
    print("\nstudy 1, written criteria")
    for scene, value in zip(done, p):
        gap = table[scene]["ga"]["kept"].mean() - table[scene]["sweep"]
        print(f"  {scene:>8}: GA minus own sweep {gap:+.1f} points, Holm p {value:.4f}")
    wins = smaller >= 5 and ga_pass >= sweep_pass
    print(
        f"  2+ points under the sweep: {smaller}/7; test pass fraction summed:"
        f" GA {ga_pass:.1f}, sweep {sweep_pass:.1f} -> transfer wins: {wins}"
    )
    print(f"  within 2 points of own GA: {near}/7 -> cost argument: {near >= 5}")
    if all("mean" in table[s] for s in done):
        gap = np.mean(
            [table[s]["mean"]["kept"][0] - table[s]["ga"]["kept"].mean() for s in done]
        )
        print(f"  mean genome minus joint GA: {gap:+.1f} points on average")


def unseen_pass(psnr, fit):
    # strictly 40 / 35 on every view the search did not see
    values = np.delete(np.array(psnr), fit)
    return values.mean() >= 40 and values.min() >= 35


def unseen_study():
    # the secondary measure: share of runs passing on all unseen views, per arm
    totals = {}
    for scene in SCENES:
        own = load(f"figures/unseen_views/{scene}{TAG}.json")
        borrowed = load(f"figures/unseen_views/{scene}{TAG}_loso.json")
        if not own or not borrowed:
            continue
        arms = [(f"own {m}", own, m) for m in ("sweep", "ga", "cmaes")]
        arms += [(f"borrowed {m}", borrowed, m) for m in ("ga", "cmaes", "mean")]
        print(f"\n{scene}: all unseen views")
        for name, report, method in arms:
            runs = [r for r in report["runs"] if r["method"] == method]
            passed = sum(unseen_pass(r["psnr"], report["fit"]) for r in runs)
            totals[name] = totals.get(name, 0) + passed / len(runs)
            print(f"  {name:>14}: pass {passed}/{len(runs)}")
    for name, value in totals.items():
        print(f"summed pass fractions, all unseen, {name}: {value:.1f}")


def view_pass(run, views):
    # strictly 40 / 35 on the listed views
    values = np.array(run["psnr"])[views]
    return values.mean() >= 40 and values.min() >= 35


def equal_size_study():
    # follow-up A: borrowed, own and sweep genomes at the same size, seed by seed
    totals = {}
    for scene in SCENES:
        borrowed = load(f"figures/unseen_views/{scene}{TAG}_loso.json")
        equal = load(f"figures/unseen_views/{scene}{TAG}_equal.json")
        if not borrowed or not equal:
            continue
        unseen = np.delete(np.arange(len(equal["names"])), equal["fit"])
        print(f"\n{scene}: equal size")
        for method in ("cmaes", "ga"):
            arms = {}
            for arm, report, name in (
                ("borrowed", borrowed, method),
                ("own", equal, f"{method}_own"),
                ("sweep", equal, f"sweep_max_{method}"),
            ):
                runs = [r for r in report["runs"] if r["method"] == name]
                arms[arm] = {r["seed"]: r for r in runs}
            seeds = sorted(arms["own"])
            worst = {}
            for arm, runs in arms.items():
                rows = [runs[s] for s in seeds]
                gap = max(
                    abs(r["kept"] - arms["borrowed"][r["seed"]]["kept"]) for r in rows
                )
                assert gap < 1e-3, f"{scene} {method} {arm}: sizes differ by {gap}"
                worst[arm] = np.array([np.array(r["psnr"])[unseen].min() for r in rows])
                counts = [
                    sum(view_pass(r, views) for r in rows)
                    for views in (unseen, equal["test"])
                ]
                total = totals.setdefault((method, arm), np.zeros(3))
                total += [counts[0] / len(rows), counts[1] / len(rows), 1]
                kept = 100 * np.mean([r["kept"] for r in rows])
                print(
                    f"  {method:>5} {arm:>8}: {kept:5.1f}% kept, pass unseen"
                    f" {counts[0]}/{len(rows)}, test {counts[1]}/{len(rows)},"
                    f" mean worst unseen view {worst[arm].mean():.2f} dB"
                )
            for other in ("own", "sweep"):
                difference = worst["borrowed"] - worst[other]
                print(
                    f"  {method:>5} borrowed minus {other}: worst unseen view"
                    f" {difference.mean():+.2f} dB, higher in"
                    f" {(difference > 0).sum()}/{len(difference)} seeds"
                )
    print("\nfollow-up A, summed pass fractions (all unseen / test)")
    for (method, arm), (unseen, test, scenes) in totals.items():
        print(f"  {method:>5} {arm:>8}: {unseen:.1f} / {test:.1f} of {int(scenes)}")
    if totals and all(t[2] == len(SCENES) for t in totals.values()):
        for method in ("cmaes", "ga"):
            for other in ("own", "sweep"):
                gap = totals[method, "borrowed"][0] - totals[method, other][0]
                print(
                    f"  {method}: borrowed minus {other} {gap:+.1f} (needs +1.0)"
                    f" -> generalizes better: {gap >= 1.0 - 1e-9}"
                )


def averages_study():
    # follow-up B: ten averages per scene under study 1's criteria
    from scipy.stats import wilcoxon

    rows = {}
    print("\nfollow-up B, per-seed averaged genomes")
    for scene in SCENES:
        borrowed = load(f"results/loso/{scene}{TAG}_7s/summary.json")
        own = load(f"results/weighted/{scene}{TAG}/summary.json")
        views = load(f"figures/unseen_views/{scene}{TAG}_averages.json")
        if not borrowed or not own or not views:
            continue
        sweep = next(r for r in own["runs"] if r["method"] == "sweep")
        runs = [r["calibrated"] for r in borrowed["runs"] if r["method"] == "mean_seed"]
        kept = 100 * np.array([r["kept"] for r in runs])
        test = sum(r["test_pass"] for r in runs)
        scored = [r for r in views["runs"] if r["method"] == "mean_seed"]
        unseen = sum(unseen_pass(r["psnr"], views["fit"]) for r in scored)
        gap = kept - 100 * sweep["kept"]
        rows[scene] = dict(
            gap=gap.mean(),
            test=test / len(runs),
            unseen=unseen / len(scored),
            sweep=float(passes(sweep)),
            p=wilcoxon(gap).pvalue,
        )
        print(
            f"  {scene:>8}: {kept.mean():5.1f} ± {kept.std(ddof=1):3.1f}% kept,"
            f" {gap.mean():+.1f} against own sweep, pass test {test}/{len(runs)},"
            f" all unseen {unseen}/{len(scored)}"
        )
    if len(rows) < len(SCENES):
        return
    for scene, value in zip(rows, holm([r["p"] for r in rows.values()])):
        print(f"  {scene:>8}: Holm p {value:.4f}")
    smaller = sum(r["gap"] <= -2 for r in rows.values())
    test, unseen, sweep = (
        sum(r[name] for r in rows.values()) for name in ("test", "unseen", "sweep")
    )
    print(
        f"  2+ points under the sweep: {smaller}/7; summed test pass {test:.1f}"
        f" (sweep {sweep:.1f}), all unseen {unseen:.1f}"
        f" -> averaging transfers: {smaller >= 5 and test >= sweep}"
    )


KEEPS = (50, 40, 30, 20)
HINT = ("counter", "garden")  # gave the hint, so they do not count as a check


def finetune_readings(report):
    # the two written readings of one scene, on psnr after fine-tuning
    runs = report["runs"]
    after = {name: run["after"] for name, run in runs.items()}
    unpruned = after["unpruned"]
    lead = {k: after[f"ga_{k}"]["psnr"] - after[f"sweep_{k}"]["psnr"] for k in KEEPS}
    gaps = {
        k: {
            name: after[f"ga_{k}"][name] - unpruned[name]
            for name in ("psnr", "ssim", "lpips")
        }
        for k in (30, 20)
    }
    return dict(
        gaps=gaps,
        lead=lead,
        near=gaps[30]["psnr"] >= -0.2 - 1e-9,
        ahead=sum(value >= 0.1 - 1e-9 for value in lead.values()) >= 3,
        lpips_rise=100 * gaps[30]["lpips"] / unpruned["lpips"],
    )


def finetune_study():
    checked = {}
    for path in sorted(Path("figures/finetune").glob("*.json")):
        report = load(path)
        print(
            f"\n{report['scene']}: fine-tuned {report['steps']} steps, test vs photos"
        )
        for name, run in report["runs"].items():
            before, after = run["before"], run["after"]
            print(
                f"  {name:>10} {100 * run['kept']:5.1f}%"
                f"  psnr {before['psnr']:.2f} -> {after['psnr']:.2f}"
                f"  ssim {before['ssim']:.4f} -> {after['ssim']:.4f}"
                f"  lpips {before['lpips']:.4f} -> {after['lpips']:.4f}"
            )
        if len(report["runs"]) < 1 + 2 * len(KEEPS):
            continue
        row = finetune_readings(report)
        for keep, gap in row["gaps"].items():
            print(
                f"  GA {keep} % minus unpruned, after: psnr {gap['psnr']:+.2f}"
                f"  ssim {gap['ssim']:+.4f}  lpips {gap['lpips']:+.4f}"
            )
        lead = "  ".join(f"{k} %: {v:+.2f}" for k, v in row["lead"].items())
        print(f"  GA minus sweep psnr, after: {lead}")
        print(
            f"  near unpruned at 30 %: {row['near']} (lpips {row['lpips_rise']:+.1f} %);"
            f" GA over sweep at 3+ sizes: {row['ahead']}"
        )
        if report["scene"] not in HINT:
            checked[report["scene"]] = row
    if len(checked) < len(SCENES) - len(HINT):
        return
    near = sum(row["near"] for row in checked.values())
    ahead = sum(row["ahead"] for row in checked.values())
    print("\nfine-tuning on the five new scenes (needs 4 of 5)")
    print(f"  reading 1, near unpruned: {near}/5 -> supported: {near >= 4}")
    print(f"  reading 2, GA over sweep: {ahead}/5 -> supported: {ahead >= 4}")


if __name__ == "__main__":
    transfer_study()
    unseen_study()
    equal_size_study()
    averages_study()
    finetune_study()
