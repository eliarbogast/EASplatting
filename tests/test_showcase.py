"""the presentation helpers that need no GPU."""

import torch
from PIL import Image

from easplatting.viz.showcase import error_map, median_run, sheet


def test_median_run_takes_the_middle_feasible_run():
    runs = [
        dict(method="ga", feasible=True, kept=k, seed=i)
        for i, k in enumerate([0.5, 0.3, 0.4, 0.9])
    ]
    runs.append(dict(method="ga", feasible=False, kept=0.1, seed=9))
    runs.append(dict(method="cmaes", feasible=True, kept=0.2, seed=0))
    summary = dict(runs=runs)
    # 0.3, 0.4, 0.5, 0.9 -> the second of four
    assert median_run(summary, "ga")["kept"] == 0.4
    assert median_run(summary, "random") is None


def test_error_map_is_five_times_the_difference_and_clamped():
    reference = torch.zeros(2, 2, 3)
    image = reference.clone()
    image[0, 0] = 0.1
    image[1, 1] = 0.5
    error = error_map(image, reference)
    assert torch.allclose(error[0, 0], torch.full((3,), 0.5))
    assert torch.allclose(error[1, 1], torch.ones(3))
    assert error[0, 1].sum() == 0


def test_sheet_lays_panels_out_in_a_grid():
    panels = [Image.new("RGB", (40, 30)) for _ in range(5)]
    out = sheet(panels, 2, "title")
    assert out.size[0] == 80
    assert out.size[1] > 3 * 30
