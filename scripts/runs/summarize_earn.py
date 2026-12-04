"""summarize_earn.py — the two "does the GA earn its place?" studies (docs/EA_PLAN.md).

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


def finetune_study():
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


if __name__ == "__main__":
    transfer_study()
    unseen_study()
    finetune_study()
