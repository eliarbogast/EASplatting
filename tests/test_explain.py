"""the explainer visuals: roles of the views, and the renders on the fake rasterizer."""

from pathlib import Path

import torch
from PIL import Image

from easplatting.runs.weighted import FEATURES, make_weighted_mask
from easplatting.scene.cameras import load_colmap
from easplatting.scene.gs_loader import activate, prune
from easplatting.viz import explain
from easplatting.viz.showcase import Scene


def test_view_roles_split_every_camera_once():
    roles = explain.view_roles(240)
    everything = roles["fit"] + roles["test"] + roles["other"]
    assert sorted(everything) == list(range(240))
    assert len(roles["fit"]) == 32
    assert len(roles["test"]) == 30


def test_generations_grow_by_the_number_of_children():
    rows = [dict(eval=i) for i in range(32 + 64 * 3)]
    assert [len(seen) for seen in explain.generations(rows)] == [32, 96, 160, 224]


def fake_scene(raw_scene, cams):
    # the parts of showcase.Scene the renderers use
    sc = Scene.__new__(Scene)
    sc.name = "fake"
    sc.scene = activate(raw_scene)
    sc.cams = cams.subset([0, 8])
    sc.ctx = dict(cams=cams, train_idx=[1, 2, 3, 4])
    torch.manual_seed(1)
    sc.ranks = torch.rand(len(sc.scene["means"]), len(FEATURES))
    sc.summary = dict(features=FEATURES)
    sc.run = dict(method="ga", genome=[0.8] * len(FEATURES) + [0.5], seed=0)
    sc.mask = make_weighted_mask(sc.ranks)(sc.run["genome"])
    sc.pruned = prune(sc.scene, sc.mask)
    sc.views = dict(median=0, worst=1)
    return sc


def test_every_render_visual_writes_its_file(
    raw_scene, colmap_scene, tmp_path, monkeypatch
):
    cams = load_colmap(colmap_scene[0], images="images")
    sc = fake_scene(raw_scene, cams)
    monkeypatch.setattr(explain, "OUT", tmp_path)
    explain.score(sc, width=80)
    explain.cutoff(sc, width=80)
    explain.fitness(sc, width=200)
    explain.orbit(sc, width=80, count=4)
    for name in (
        "score_fake.jpg",
        "cutoff_fake.gif",
        "fitness_fake.gif",
        "orbit_fake.gif",
    ):
        assert Image.open(Path(tmp_path) / name).size[0] > 0


def test_shrinking_a_gif_keeps_its_frames_and_timing(tmp_path):
    frames = [Image.new("RGB", (100, 40), (k * 60, 0, 0)) for k in range(4)]
    source, target = tmp_path / "a.gif", tmp_path / "b.gif"
    frames[0].save(source, save_all=True, append_images=frames[1:], duration=250)
    explain.shrink_gif(source, target, scale=0.5)
    out = Image.open(target)
    assert out.size == (50, 20)
    assert out.n_frames == 4
    assert out.info["duration"] == 250
