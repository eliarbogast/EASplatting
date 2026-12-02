"""the fine-tuning proof of concept and the transfer control, on the fake rasterizer."""

import json

import pytest
import torch

from easplatting.pruning.fitness import make_mask_fitness
from easplatting.runs.finetune import camera_extent, cases, finetune, render_train, ssim
from easplatting.runs.loso import mean_genome
from easplatting.runs.weighted import run_list
from easplatting.scene.gs_loader import activate
from easplatting.scene.render import render_views
from test_scores import toy_cameras


def test_ssim_is_one_only_for_identical_images():
    torch.manual_seed(0)
    image = torch.rand(32, 40, 3)
    assert abs(ssim(image, image).item() - 1) < 1e-5
    assert ssim(image, torch.rand(32, 40, 3)).item() < 0.5


def test_finetune_lowers_the_loss_and_leaves_the_input_alone(raw_scene):
    cams = toy_cameras()
    with torch.no_grad():
        target = torch.stack([render_train(raw_scene, cams, i) for i in range(4)])
    photos = (target.clamp(0, 1) * 255).round().byte()
    dimmed = dict(raw_scene, sh0=raw_scene["sh0"] - 0.5)
    before = dimmed["sh0"].clone()
    tuned, losses = finetune(dimmed, cams, photos, 80, camera_extent(cams))
    assert sum(losses[-8:]) < sum(losses[:8])
    assert torch.equal(dimmed["sh0"], before)
    assert tuned["sh0"].shape == before.shape and not tuned["sh0"].requires_grad


def test_cases_pair_both_masks_at_every_size_with_one_control():
    names = [name for name, _, _ in cases([0.5, 0.2])]
    assert names == ["unpruned", "ga_50", "sweep_50", "ga_20", "sweep_20"]


def test_mean_genome_weighs_every_scene_the_same(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name, genomes in (
        ("a", [[0.0, 0.0], [0.2, 0.2], [0.4, 0.4]]),
        ("b", [[1.0, 1.0]]),
    ):
        folder = tmp_path / f"results/weighted/{name}_t"
        folder.mkdir(parents=True)
        runs = [dict(method="ga", feasible=True, genome=g) for g in genomes]
        (folder / "summary.json").write_text(json.dumps(dict(runs=runs)))
    run, rows = mean_genome(["a", "b"], "_t")
    assert rows == [] and run["method"] == "mean"
    assert all(abs(g - 0.6) < 1e-9 for g in run["genome"])
    assert run_list("mean,ga", 2) == [("mean", 0), ("ga", 0), ("ga", 1)]


def test_scoring_views_in_chunks_changes_nothing(raw_scene):
    cams = toy_cameras(5)
    scene = activate(raw_scene)
    baselines = render_views(scene, cams)

    def mask_function(genome):
        return torch.arange(len(scene["means"])) % 3 != 0

    whole, parts = (
        make_mask_fitness(scene, mask_function, cams, baselines, 40.0, 35.0, size)
        for size in (None, 2)
    )
    assert whole(None) == pytest.approx(parts(None))
