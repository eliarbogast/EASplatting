"""camera paths and video frames of orbit.py, on CPU with the fake rasterizer."""

import numpy as np
import pytest
import torch

from conftest import H, W
from easplatting.scene.cameras import Cameras
from easplatting.scene.gs_loader import activate
from easplatting.viz.orbit import (
    best_run,
    flythrough_path,
    look_at,
    orbit_path,
    path_cameras,
    render_frames,
    write_video,
)


def ring_cameras(count=12):
    # cameras on a circle of radius 4 at height 1, all looking at the origin
    viewmats = []
    for angle in np.linspace(0, 2 * np.pi, count, endpoint=False):
        position = np.array([4 * np.cos(angle), 4 * np.sin(angle), 1.0])
        viewmats.append(look_at(position, -position, np.array([0.0, 0.0, -1.0])))
    K = torch.tensor([[60.0, 0, W / 2], [0, 60.0, H / 2], [0, 0, 1]])
    return Cameras(
        names=[str(i) for i in range(count)],
        viewmats=torch.tensor(np.stack(viewmats)).float(),
        Ks=K.repeat(count, 1, 1),
        widths=[W] * count,
        heights=[H] * count,
        image_paths=[None] * count,
    )


@pytest.mark.parametrize("path", [orbit_path, flythrough_path])
def test_paths_are_valid_cameras_that_look_at_the_scene(path):
    viewmats = path(ring_cameras(), 20)
    for viewmat in viewmats:
        rotation = viewmat[:3, :3]
        assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-5)
        assert np.isclose(np.linalg.det(rotation), 1)
        # the origin sits straight ahead
        origin = viewmat[:3, 3]
        assert origin[2] > 3 and np.abs(origin[:2]).max() < 0.5


def test_orbit_matches_the_camera_ring():
    cams = ring_cameras()
    centers = path_cameras(orbit_path(cams, 12), cams).centers().numpy()
    assert np.allclose(np.linalg.norm(centers[:, :2], axis=1), 4, atol=1e-3)
    assert np.allclose(centers[:, 2], 1, atol=1e-3)


def test_best_run_is_the_smallest_feasible_one():
    runs = [
        dict(method="ga", feasible=True, kept=0.5),
        dict(method="cmaes", feasible=True, kept=0.4),
        dict(method="random", feasible=False, kept=0.1),
    ]
    assert best_run(dict(runs=runs))["method"] == "cmaes"
    assert best_run(dict(runs=runs), "ga")["kept"] == 0.5


def test_frames_and_video(raw_scene, tmp_path):
    scene = activate(raw_scene)
    mask = scene["opacities"] > 0.5
    cams = ring_cameras()
    cams = path_cameras(orbit_path(cams, 4), cams)
    info = dict(method="ga", total=mask.numel(), count=int(mask.sum()), kept=50.0)
    info["test"] = "test views: 40.0 dB, worst 35.0"
    frames = list(render_frames(scene, mask, cams, info, width=320))
    assert len(frames) == 4 and frames[0].shape == (240, 960, 3)

    pytest.importorskip("imageio_ffmpeg")
    write_video(iter(frames), 4, tmp_path / "orbit.mp4", fps=4)
    assert (tmp_path / "orbit.mp4").stat().st_size > 0
    assert (tmp_path / "orbit.png").exists()
