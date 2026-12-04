"""the fine-tuning pilot: view split, masks and written readings, and one run of the
tool on the fake rasterizer."""

import json
import sys

import numpy as np
import torch

from easplatting.runs import finetune_pilot as pilot
from test_scores import toy_cameras


def summary():
    runs = [
        dict(method="ga", seed=s, feasible=True, kept=0.4 + s / 100, genome=[0.5] * 11)
        for s in range(10)
    ]
    return dict(features=["f"] * 10, runs=runs)


def test_selection_views_are_never_fine_tuned_on():
    tune, select = pilot.split_train(20)
    assert select == [0, 6, 12, 18]
    assert sorted(tune + select) == list(range(20))


def test_twenty_masks_of_one_size():
    genomes = pilot.pilot_genomes(summary(), 0.3)
    methods = [method for _, method, _ in genomes]
    assert len(genomes) == 20 and methods.count("random") == 9
    assert all(genome[-1] == 0.7 for _, _, genome in genomes)
    assert pilot.median_ga(summary()) == "ga_4"
    again = pilot.pilot_genomes(summary(), 0.3)
    assert [g for _, _, g in genomes] == [g for _, _, g in again]


def report(short_order):
    masks = {}
    for i in range(20):
        masks[f"m{i}"] = dict(
            method="random" if i < 9 else "ga",
            none=float(19 - i),
            short=float(short_order[i]),
            long=20 + i / 10,
        )
    return dict(masks=masks, repeated="m10", repeats={"1": 21.0, "2": 21.01})


def test_readings_follow_the_written_criteria():
    good = pilot.readings(report(np.arange(20)))
    assert good["predicts"] and good["adds"] and good["worth_building"]
    assert good["picked"] == dict(none="m0", short="m19")
    bad = pilot.readings(report(np.arange(20)[::-1]))
    assert not bad["predicts"] and not bad["adds"]
    noisy = report(np.arange(20))
    noisy["repeats"]["2"] = 24.0  # seed noise larger than the gain
    assert not pilot.readings(noisy)["adds"]


def test_the_tool_runs_end_to_end(tmp_path, monkeypatch, raw_scene):
    # the real loop, with the dataset and the gpu work replaced
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "results" / "weighted" / "counter_t41_w36"
    folder.mkdir(parents=True)
    (folder / "summary.json").write_text(json.dumps(summary()))
    cams = toy_cameras(8)
    count = len(raw_scene["means"])
    ctx = dict(cams=cams, train_idx=list(range(1, 8)), test_idx=[0])
    monkeypatch.setattr(pilot, "setup_scene", lambda *args: dict(ctx))
    monkeypatch.setattr(pilot, "feature_ranks", lambda *args: None)
    monkeypatch.setattr(pilot, "run_mask", lambda *args: torch.arange(count) % 3 == 0)
    width, height = cams.size
    monkeypatch.setattr(
        pilot,
        "load_photos",
        lambda c: torch.zeros(len(c), height, width, 3, dtype=torch.uint8),
    )
    monkeypatch.setattr(pilot, "scene_paths", lambda name: ("unused",))
    monkeypatch.setattr(pilot, "load_scene", lambda path, device: raw_scene)
    arguments = "pilot --short 1 --long 2 --repeat-seeds 1"
    monkeypatch.setattr(sys, "argv", arguments.split())
    pilot.main()
    result = json.loads((tmp_path / "figures/finetune_pilot/counter.json").read_text())
    assert len(result["masks"]) == 20 and list(result["repeats"]) == ["1"]
    assert "worth_building" in result["readings"]
