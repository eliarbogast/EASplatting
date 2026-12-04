"""the weighted-feature genome and leave-one-scene-out plumbing, on CPU."""

import json
import sys
from argparse import Namespace

import numpy as np
import torch

from easplatting.runs import loso
from easplatting.runs.loso import calibrate_cutoff, make_joint_fitness, mean_genome
from easplatting.runs.unseen_views import resized
from easplatting.runs.weighted import (
    FEATURES,
    make_sweep_mask,
    make_weighted_mask,
    percentile_rank,
    run_list,
    run_mask,
    run_tag,
    search,
    sweep_settings,
)
from easplatting.runs.worst_views import nearest_camera
from easplatting.scene.cameras import Cameras


def random_ranks(count=1000):
    torch.manual_seed(0)
    columns = [percentile_rank(torch.rand(count)) for _ in FEATURES]
    return torch.stack(columns, dim=1)


def test_all_weight_on_max_is_the_1d_sweep():
    ranks = random_ranks()
    genome = np.full(len(FEATURES) + 1, 0.5)  # 0.5 is a weight of zero
    genome[FEATURES.index("max")] = 1.0
    genome[-1] = 0.4
    weighted = make_weighted_mask(ranks)(genome)
    assert torch.equal(weighted, make_sweep_mask(ranks)([0.4]))
    genome[-1] = 0.0  # the off zone keeps everything
    assert make_weighted_mask(ranks)(genome).all()


def test_joint_fitness_needs_every_scene_to_be_feasible():
    good = lambda genome: (0.6, 0.4, 42.0)
    better = lambda genome: (0.8, 0.2, 44.0)
    bad = lambda genome: (-1002.0, 0.1, 38.0)
    fitness, kept, psnr = make_joint_fitness([good, better])(None)
    assert np.isclose(fitness, 0.7) and np.isclose(kept, 0.3) and psnr == 43.0
    assert make_joint_fitness([good, bad, better])(None)[0] == -1002.0


def test_calibration_finds_the_largest_feasible_cutoff():
    fit = lambda genome: (1.0 if genome[-1] <= 0.37 else -1001.0, 0.0, 0.0)
    genome = calibrate_cutoff(fit, [0.2, 0.9, 0.8])
    assert genome[:2].tolist() == [0.2, 0.9]
    assert 0.369 < genome[-1] <= 0.37


def test_run_list_runs_the_sweep_once():
    assert run_list("sweep,ga", 2) == [("sweep", 0), ("ga", 0), ("ga", 1)]


def test_nearest_camera_is_the_closest_fitness_view():
    def cameras(positions):
        viewmats = torch.eye(4).repeat(len(positions), 1, 1)
        viewmats[:, :3, 3] = -torch.tensor(positions)
        count = len(positions)
        return Cameras(["view"] * count, viewmats, None, [4] * count, [4] * count)

    fit = cameras([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    distance, angle = nearest_camera(cameras([[9.0, 0.0, 0.0]]), fit)
    assert distance.item() == 1.0 and angle.item() == 0.0


def count_evaluations(method, evals=1312):
    seen = []

    def fit(genome):
        seen.append(np.array(genome))
        return 1.0 - genome[-1], 1.0 - genome[-1], 40.0

    search(method, fit, len(FEATURES) + 1, evals, seed=0)
    return seen


def test_every_searcher_spends_the_same_budget():
    for method in ("ga", "ga_c32", "cmaes", "cmaes_rs"):
        assert len(count_evaluations(method)) == 1312
    assert len(count_evaluations("ga", 5216)) == len(count_evaluations("cmaes", 5216))


def test_longer_searches_repeat_the_shorter_one():
    for method in ("ga", "cmaes"):
        short, long = count_evaluations(method), count_evaluations(method, 5216)
        assert np.array_equal(short, long[: len(short)])


def test_cmaes_starts_in_the_middle_unless_told():
    middle = np.mean(count_evaluations("cmaes", 32), axis=0)
    random = np.mean(count_evaluations("cmaes_rs", 32), axis=0)
    assert np.abs(middle - 0.5).max() < 0.25 < np.abs(random - 0.5).max()


def test_single_score_sweeps_can_keep_high_or_low():
    assert sweep_settings("sweep") == ("max", False)
    assert sweep_settings("sweep_learned2_low") == ("learned2", True)
    ranks = random_ranks()
    high = make_sweep_mask(ranks, "opacity")([0.5])
    low = make_sweep_mask(ranks, "opacity", keep_low=True)([0.5])
    opacity = ranks[:, FEATURES.index("opacity")]
    assert opacity[high].min() >= 0.5 and opacity[low].max() <= 0.5


def test_a_genome_with_dropped_features_uses_the_remaining_columns():
    ranks = random_ranks()
    features = [name for name in FEATURES if name != "sum"]
    genome = np.full(len(features) + 1, 0.5)
    genome[features.index("density")] = 1.0  # sits one column earlier than in ranks
    genome[-1] = 0.4
    mask = run_mask(ranks, "cmaes", genome, features)
    assert torch.equal(mask, make_sweep_mask(ranks, "density")([0.4]))
    sweep = run_mask(ranks, "sweep_sum", [0.4], features)
    assert torch.equal(sweep, make_sweep_mask(ranks, "sum")([0.4]))


def test_changed_settings_get_their_own_folder():
    args = dict(tau=41.0, worst_tau=36.0, views=32, evals=1312)
    assert run_tag(Namespace(**args)) == "_t41_w36"
    assert run_tag(Namespace(**args, drop=["sum"])) == "_t41_w36_nosum"
    assert run_tag(Namespace(**args, view_select="coverage")) == "_t41_w36_cov"
    assert run_tag(Namespace(**args, drop=[], view_select="spread")) == "_t41_w36"


def test_a_moved_cutoff_keeps_exactly_the_asked_share():
    ranks = random_ranks()
    genome = np.random.default_rng(1).random(len(FEATURES) + 1)
    for kept in (0.3, 0.527):
        mask = run_mask(ranks, "ga", resized(genome, kept))
        assert abs(mask.float().mean().item() - kept) <= 1e-3
        mask = run_mask(ranks, "sweep_max_ga", resized([0.0], kept))
        assert abs(mask.float().mean().item() - kept) <= 1e-3


def test_a_seed_average_takes_one_run_per_scene(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name, offset in (("a", 0.0), ("b", 0.4)):
        folder = tmp_path / "results" / "weighted" / name
        folder.mkdir(parents=True)
        runs = [
            dict(method="ga", seed=seed, feasible=True, genome=[offset + seed / 10])
            for seed in range(3)
        ]
        (folder / "summary.json").write_text(json.dumps(dict(runs=runs)))
    run, _ = mean_genome(["a", "b"], "", "mean_seed", 2)
    assert run["seed"] == 2 and np.isclose(run["genome"][0], 0.4)
    run, _ = mean_genome(["a", "b"], "")
    assert run["method"] == "mean" and np.isclose(run["genome"][0], 0.3)
    assert run_list("mean_seed", 3) == [("mean_seed", s) for s in range(3)]


def test_the_averaged_seeds_all_run_in_one_command(tmp_path, monkeypatch):
    # no gpu: only the command line loop of loso, with the scene work replaced
    row = dict(kept=0.5, test_psnr=41.0, test_worst=36.0, fit_ok=True)

    def transfer(args, ctx, eval_sets, run):
        run.update(zero_shot=row, calibrated=row)  # in place, like the real one
        return run

    monkeypatch.setattr(loso, "prepare_scene", lambda *args: {})
    monkeypatch.setattr(loso, "make_eval_sets", lambda ctx: {})
    monkeypatch.setattr(loso, "transfer", transfer)
    monkeypatch.setattr(
        loso,
        "mean_genome",
        lambda names, tag, method, seed: (dict(method=method, seed=seed), []),
    )
    arguments = (
        f"loso --held-out bonsai --methods mean,mean_seed --seeds 3 --out {tmp_path}"
    )
    monkeypatch.setattr(sys, "argv", arguments.split())
    loso.main()
    runs = json.loads((tmp_path / "summary.json").read_text())["runs"]
    assert [(r["method"], r["seed"]) for r in runs] == [
        ("mean", 0),
        ("mean_seed", 0),
        ("mean_seed", 1),
        ("mean_seed", 2),
    ]
