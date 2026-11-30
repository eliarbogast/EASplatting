"""Tables for the weighted-feature and leave-one-scene-out runs.

    python scripts/runs/summarize_weighted.py

p values are one-sided Mann-Whitney (first method keeps fewer Gaussians).
"""

import json
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

SCENES = ["bonsai", "counter", "garden", "bicycle"]


def load_runs(path):
    if not path.exists():
        return []
    return json.loads(path.read_text())["runs"]


def kept_values(runs, method, key=None):
    # % kept of every feasible run of one method (key: zero_shot or calibrated)
    picked = [run for run in runs if run["method"] == method and run["feasible"]]
    return [100 * (run[key] if key else run)["kept"] for run in picked]


def p_less(first, second):
    if len(first) < 3 or len(second) < 3:
        return float("nan")
    return mannwhitneyu(first, second, alternative="less").pvalue


def method_names(runs):
    # in the order worth reading: baselines first, then whatever else was run
    found = dict.fromkeys(run["method"] for run in runs)
    first = [name for name in ("sweep", "cmaes") if name in found]
    return first + [name for name in found if name not in first]


def kept_at(log_path, method, evals):
    # best feasible % kept per seed within the first `evals` evaluations
    best = {}
    for line in log_path.read_text().splitlines():
        row = json.loads(line)
        if row["method"] == method and row["eval"] < evals and row["fitness"] >= 0:
            seed = row["seed"]
            best[seed] = min(best.get(seed, 100.0), 100 * row["kept"])
    return list(best.values())


def weighted_table(scene):
    folder = Path("results/weighted") / scene
    runs = load_runs(folder / "summary.json")
    if not runs:
        return
    baseline = load_runs(
        Path(f"results/{scene}_4g_v32_w35_imax_res1_sres1/summary.json")
    )
    four_genes = kept_values(baseline, "cmaes")

    print(f"\n{scene}: weighted-feature genome (4-gene CMA-ES and 1-D sweep to beat)")
    if four_genes:
        print(f"  4-gene cmaes  {np.mean(four_genes):5.1f}% kept (n={len(four_genes)})")
    for method in method_names(runs):
        kept = kept_values(runs, method)
        if not kept:
            continue
        picked = [r for r in runs if r["method"] == method and r["feasible"]]
        early = kept_at(folder / "log.jsonl", method, 672)
        print(
            f"  {method:<10} n={len(kept):<3} kept {np.mean(kept):5.1f}"
            f" +- {np.std(kept):.1f}%  at 672 evals {np.mean(early):5.1f}%"
            f"  test {np.mean([r['test_psnr'] for r in picked]):5.2f}"
            f"  worst {np.mean([r['test_worst'] for r in picked]):5.2f}"
            f" (min {min(r['test_worst'] for r in picked):.2f})"
        )
    # every evolutionary method against random search and cmaes
    for method in method_names(runs):
        if method in ("sweep", "random"):
            continue
        kept = kept_values(runs, method)
        print(
            f"  p {method:<10} < random {p_less(kept, kept_values(runs, 'random')):.4f}"
            f"  < 4-gene cmaes {p_less(kept, four_genes):.4f}"
            f"  cmaes < it {p_less(kept_values(runs, 'cmaes'), kept):.4f}"
        )


def loso_table(scene):
    runs = load_runs(Path("results/loso") / scene / "summary.json")
    if not runs:
        return
    oracle = load_runs(Path("results/weighted") / scene / "summary.json")

    print(f"\n{scene} held out (oracle = the same method evolved on {scene} itself)")
    for method in method_names(runs):
        picked = [r for r in runs if r["method"] == method and r["feasible"]]
        if not picked:
            continue
        own = kept_values(oracle, method)
        for name in ("zero_shot", "calibrated"):
            rows = [run[name] for run in picked]
            kept = kept_values(runs, method, name)
            gap = np.mean(kept) - np.mean(own) if own else float("nan")
            print(
                f"  {method:<11}{name:<11}n={len(rows):<3} kept {np.mean(kept):5.1f}%"
                f"  oracle gap {gap:+5.1f}"
                f"  floors held fit {sum(r['fit_ok'] for r in rows)}/{len(rows)}"
                f" test {sum(r['test_ok'] for r in rows)}/{len(rows)}"
                f"  test {np.mean([r['test_psnr'] for r in rows]):5.2f}"
                f" / {np.mean([r['test_worst'] for r in rows]):5.2f}"
            )


def main():
    for scene in SCENES:
        weighted_table(scene)
    for scene in SCENES:
        loso_table(scene)


if __name__ == "__main__":
    main()
