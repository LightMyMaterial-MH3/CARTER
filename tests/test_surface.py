from pathlib import Path

import numpy as np
import pytest

from tipmonitor.config import DataConfig
from tipmonitor.detectors.surface import _reach, erode_per_line, tip_kernel

ROOT = Path(__file__).resolve().parents[1]


def dilate(surface, kernel):
    """Image of ``surface`` with one tip on every line, as the simulator's dilate_rows makes it."""
    h = kernel.shape[0] // 2
    ny, nx = surface.shape
    pad = np.pad(surface, h, constant_values=-np.inf)
    out = np.full((ny, nx), -np.inf)
    for i in range(kernel.shape[0]):
        for j in range(kernel.shape[1]):
            shifted = pad[2 * h - i : 2 * h - i + ny, 2 * h - j : 2 * h - j + nx]
            np.maximum(out, shifted + kernel[i, j], out=out)
    return out


def test_erosion_lies_between_surface_and_image():
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:64, 0:64]
    surface = 6.0 * np.exp(-((x - 30) ** 2 + (y - 25) ** 2) / 40.0) + 0.1 * rng.random((64, 64))
    radius, pixel = 5.0, 1.0
    half_width = int(np.ceil(_reach(float(np.ptp(surface)) + 1, radius) / pixel))
    image = dilate(surface, tip_kernel(radius, pixel, half_width).astype(np.float64))
    estimate = erode_per_line(image, np.full(64, radius), pixel)
    assert np.all(estimate <= image + 1e-4)
    assert np.all(estimate >= surface - 1e-4)
    assert np.abs(estimate - surface).mean() < 0.5 * np.abs(image - surface).mean()


def test_kernel_matches_the_organizers_simulator():
    data = DataConfig.load(ROOT / "configs" / "data.yaml")
    if not data.path("organizers").exists():
        pytest.skip("needs the organizers' package")
    from tipmonitor.organizers import use_organizer_code

    use_organizer_code(data.path("organizers"))
    from simulator.tips import TipState
    from simulator.tips import tip_kernel as organizers_kernel

    for radius, pixel in ((2.0, 1.0), (13.3, 1.0), (22.7, 5.0)):
        state = TipState(radius_nm=radius, half_angle_deg=15.0)
        np.testing.assert_array_equal(
            tip_kernel(radius, pixel, 12), organizers_kernel(state, pixel, 12)
        )
