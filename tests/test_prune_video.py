"""pruning videos: easing, fading masks, and every shot on the fake rasterizer."""

import argparse
import json

import numpy as np
import pytest
import torch

from easplatting.scene.cameras import load_colmap
from easplatting.viz import prune_video
from test_explain import fake_scene


def test_timeline_eases_between_the_segment_ends():
    values = prune_video.timeline([(1, 1.0, 1.0), (2, 1.0, 0.3), (1, 0.3, 0.3)], 10)
    assert len(values) == 41
    assert values[0] == 1.0 and values[-1] == pytest.approx(0.3)
    assert np.all(np.diff(values) <= 1e-12)
    # slow at the ends of the move, fast in the middle
    steps = -np.diff(values[10:30])
    assert steps[0] < steps[10] and steps[-1] < steps[10]


def test_soft_keep_fades_and_settles_on_the_exact_mask():
    score = torch.linspace(0, 1, 101)
    values = np.array([1.0] * 5 + [0.5] * 10)

    def keep(kept):
        return score >= 1 - kept

    weight = prune_video.soft_keep(keep, values, 6, 4)
    fading = (weight > 0) & (weight < 1)
    assert fading.any() and (weight[score >= 0.5] == 1).all()
    settled = prune_video.soft_keep(keep, values, 14, 4)
    assert torch.equal(settled, keep(0.5).float())


def test_faded_scales_opacity_and_drops_the_invisible(raw_scene):
    from easplatting.scene.gs_loader import activate

    scene = activate(raw_scene)
    weight = torch.linspace(0, 1, len(scene["means"]))
    out = prune_video.faded(scene, weight, tint=True)
    assert len(out["means"]) == len(scene["means"]) - 1
    assert torch.allclose(out["opacities"], scene["opacities"][1:] * weight[1:])


@pytest.mark.parametrize("layout", ["single", "split", "removed"])
def test_every_shot_writes_a_video(
    raw_scene, colmap_scene, tmp_path, monkeypatch, layout
):
    pytest.importorskip("imageio_ffmpeg")
    cams = load_colmap(colmap_scene[0], images="images")
    sc = fake_scene(raw_scene, cams)
    sc.run["test_psnr"], sc.run["test_worst"] = 41.0, 36.0
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(prune_video, "OUT", tmp_path / "out")

    # a GA log of two generations for the evolution shot
    log = tmp_path / "results/weighted/fake_t41_w36/log.jsonl"
    log.parent.mkdir(parents=True)
    rows = []
    for i in range(32 + 64 * 2):
        genome = [0.8] * 10 + [0.3 + 0.4 * i / 160]
        rows.append(dict(method="ga", seed=0, eval=i, fitness=i, genome=genome))
    log.write_text("\n".join(json.dumps(r) for r in rows))

    args = argparse.Namespace(
        fps=4,
        floor=10,
        degrees_per_second=12,
        start=0,
        radius_scale=1.0,
        height_scale=1.0,
        width=96,
        supersample=2,
        fade=0.5,
        tint=layout == "single",
        psnr=False,
        layout=layout,
        crf=20,
        frames=layout == "single",
        preview=False,
    )
    for shot in prune_video.SHOTS:
        prune_video.make_video(sc, shot, args)
        video = tmp_path / "out" / f"fake_{shot}_{layout}.mp4"
        assert video.stat().st_size > 0
        assert video.with_suffix(".jpg").exists()
