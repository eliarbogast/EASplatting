"""The GA vs CMA-ES analysis plan of docs/archive/analysis_plans.md, applied to the overnight runs.

    python scripts/runs/analyze_overnight.py

All at the 41 / 36 floors; "pass" means 40 / 35 dB held on the test views.
"""

import json
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon

SCENES = ["bonsai", "counter", "garden", "bicycle"]
MARGIN = "_t41_w36"
BUDGET = MARGIN + "_e5216"


def load_runs(folder):
    return json.loads((Path(folder) / "summary.json").read_text())["runs"]


def load_log(folder):
    # (method, seed) -> rows in evaluation order
    runs = {}
    for line in (Path(folder) / "log.jsonl").read_text().splitlines():
        row = json.loads(line)
        runs.setdefault((row["method"], row["seed"]), []).append(row)
    return runs


def picked(runs, method, seeds=None):
    found = [r for r in runs if r["method"] == method and r["feasible"]]
    found = sorted(found, key=lambda r: r["seed"])
    return found if seeds is None else [r for r in found if r["seed"] < seeds]


def kept(runs):
    return np.array([100 * r["kept"] for r in runs])


def passes(run):
    return run["test_psnr"] >= 40 and run["test_worst"] >= 35


def best_curve(rows):
    # best feasible % kept after each evaluation
    values = [100 * r["kept"] if r["fitness"] >= 0 else 100.0 for r in rows]
    return np.minimum.accumulate(values)


def holm(p_values):
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[i])
        adjusted[i] = min(running, 1.0)
    return adjusted


def best_sweep(scene, tag):
    runs = load_runs(f"results/single_sweeps/{scene}{tag}")
    return min((r for r in runs if r["feasible"]), key=lambda r: r["kept"])


def primary():
    print("== primary: 10 seeds, 1312 evaluations, 41 / 36")
    comparisons = {"ga - sweep": [], "cmaes - sweep": [], "ga - cmaes": []}
    for scene in SCENES:
        runs = load_runs(f"results/weighted/{scene}{MARGIN}")
        sweep = best_sweep(scene, MARGIN)
        value = 100 * sweep["kept"]
        ga, cma = picked(runs, "ga"), picked(runs, "cmaes")
        print(
            f"{scene:8} best sweep {sweep['method'][6:]} {value:.1f}"
            f" (test {sweep['test_psnr']:.1f}/{sweep['test_worst']:.1f}"
            f" {'pass' if passes(sweep) else 'FAIL'})"
        )
        for method in ("ga", "cmaes", "random"):
            found = picked(runs, method)
            held = [r for r in found if passes(r)]
            print(
                f"    {method:6} n={len(found):2} kept {kept(found).mean():5.1f}"
                f" +- {kept(found).std(ddof=1):.1f}  pass {len(held)}/{len(found)}"
                f"  kept of passing {kept(held).mean() if held else float('nan'):5.1f}"
                f"  test {np.mean([r['test_psnr'] for r in found]):.2f}"
                f" / {np.mean([r['test_worst'] for r in found]):.2f}"
            )
        for name, difference, p in (
            ("ga - sweep", kept(ga).mean() - value, wilcoxon(kept(ga) - value).pvalue),
            (
                "cmaes - sweep",
                kept(cma).mean() - value,
                wilcoxon(kept(cma) - value).pvalue,
            ),
            (
                "ga - cmaes",
                kept(ga).mean() - kept(cma).mean(),
                mannwhitneyu(kept(ga), kept(cma)).pvalue,
            ),
        ):
            comparisons[name].append((difference, p))
    for name, rows in comparisons.items():
        adjusted = holm(np.array([p for _, p in rows]))
        print(
            f"{name:14}"
            + "  ".join(
                f"{scene} {difference:+.1f} (p={p:.4f})"
                for scene, (difference, _), p in zip(SCENES, rows, adjusted)
            )
        )


def max_sweep():
    # not in the plan: the earlier baseline, for comparison with older tables
    print("== extra: against the max sweep")
    for scene in SCENES:
        runs = load_runs(f"results/weighted/{scene}{MARGIN}")
        sweep = picked(runs, "sweep")[0]
        value = 100 * sweep["kept"]
        print(
            f"{scene:8} max sweep {value:.1f} {'pass' if passes(sweep) else 'FAIL'}"
            f"  ga {kept(picked(runs, 'ga')).mean() - value:+.1f}"
            f"  cmaes {kept(picked(runs, 'cmaes')).mean() - value:+.1f}"
        )


def reproducibility():
    print("== do the long runs repeat the short ones up to evaluation 1312?")
    for scene in SCENES:
        short = load_log(f"results/weighted/{scene}{MARGIN}")
        long = load_log(f"results/weighted/{scene}{BUDGET}")
        same, gaps = 0, []
        for key, rows in long.items():
            first = rows[:1312]
            same += all(a["genome"] == b["genome"] for a, b in zip(first, short[key]))
            gaps.append(abs(best_curve(first)[-1] - best_curve(short[key])[-1]))
        print(
            f"{scene:8} identical genomes {same}/{len(long)}"
            f"  largest difference in kept {max(gaps):.2f}"
        )


def budget():
    print("== budget: 5216 evaluations (median [min, max] at 1312 2624 3936 5216)")
    for scene in SCENES:
        folder = f"results/weighted/{scene}{BUDGET}"
        log, runs = load_log(folder), load_runs(folder)
        short = load_runs(f"results/weighted/{scene}{MARGIN}")
        value = 100 * best_sweep(scene, MARGIN)["kept"]
        seeds = len(picked(runs, "ga"))
        print(f"{scene} ({seeds} seeds)")
        final = {}
        for method in ("ga", "cmaes"):
            curves = np.array([best_curve(log[(method, s)]) for s in range(seeds)])
            points = "  ".join(
                f"{np.median(curves[:, n - 1]):.1f}"
                f" [{curves[:, n - 1].min():.1f}, {curves[:, n - 1].max():.1f}]"
                for n in (1312, 2624, 3936, 5216)
            )
            final[method] = curves[:, [1311, -1]].mean(axis=0)
            long = picked(runs, method)
            before = picked(short, method, seeds)
            print(
                f"    {method:6} {points}\n"
                f"           mean {final[method][0]:.1f} -> {final[method][1]:.1f}"
                f"  worst test view {np.mean([r['test_worst'] for r in before]):.2f}"
                f" -> {np.mean([r['test_worst'] for r in long]):.2f}"
                f"  pass {sum(map(passes, before))} -> {sum(map(passes, long))}"
                f" of {seeds}"
            )
            pairs = [
                f"{b['test_worst']:.1f}>{c['test_worst']:.1f}"
                for b, c in zip(before, long)
            ]
            print(f"           worst test view per seed: {' '.join(pairs)}")
            # evaluations until the best single sweep is beaten
            first = [
                np.argmax(c < value) if (c < value).any() else None for c in curves
            ]
            print(f"           evaluations to beat the sweep: {first}")
        gap = final["ga"] - final["cmaes"]
        print(
            f"    ga - cmaes {gap[0]:+.1f} -> {gap[1]:+.1f}"
            f"  ({'closed' if abs(gap[1]) < 1 else 'not closed'})"
        )


def best_single_at_40():
    # not in the plan: the main 40 / 35 study against the best single score
    print("== extra: 40 / 35 study against the best single score there")
    for scene in SCENES:
        runs = load_runs(f"results/weighted/{scene}")
        sweep = best_sweep(scene, "")
        value = 100 * sweep["kept"]
        print(
            f"{scene:8} {sweep['method'][6:]} {value:.1f} (test worst"
            f" {sweep['test_worst']:.1f})  ga {kept(picked(runs, 'ga')).mean() - value:+.1f}"
            f"  cmaes {kept(picked(runs, 'cmaes')).mean() - value:+.1f}"
        )


def early():
    print("== best % kept after 96 evaluations, seeds 0-2")
    for scene in SCENES:
        log = load_log(f"results/weighted/{scene}{MARGIN}")
        line = f"{scene:8}"
        for method in ("ga", "cmaes", "cmaes_rs"):
            values = [best_curve(log[(method, seed)])[95] for seed in range(3)]
            line += f"  {method} {np.mean(values):.1f}"
        print(line)


def to_beat_sweep():
    print("== evaluations to beat the best sweep, 10 seeds at 1312 (median, reached)")
    for scene in SCENES:
        log = load_log(f"results/weighted/{scene}{MARGIN}")
        value = 100 * best_sweep(scene, MARGIN)["kept"]
        line = f"{scene:8}"
        for method in ("ga", "cmaes"):
            first = []
            for seed in range(10):
                curve = best_curve(log[(method, seed)])
                if (curve < value).any():
                    first.append(np.argmax(curve < value))
            median = np.median(first) if first else float("nan")
            line += f"  {method} {median:.0f} ({len(first)}/10)"
        print(line)


def controls():
    print("== controls: 3 seeds, 1312 evaluations (kept, passes)")
    for scene in SCENES:
        runs = load_runs(f"results/weighted/{scene}{MARGIN}")
        line = f"{scene:8}"
        for method in ("ga", "ga_c32", "cmaes", "cmaes_rs"):
            found = picked(runs, method, 3)
            line += (
                f"  {method} {kept(found).mean():.1f}"
                f" ({sum(map(passes, found))}/{len(found)})"
            )
        print(line)


def main():
    primary()
    max_sweep()
    best_single_at_40()
    to_beat_sweep()
    early()
    reproducibility()
    budget()
    controls()


if __name__ == "__main__":
    main()
