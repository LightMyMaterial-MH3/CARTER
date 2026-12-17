from pathlib import Path

import numpy as np
import pytest

from tipmonitor.config import DataConfig
from tipmonitor.detectors.surface import (
    BLIND_DEBRIS_ENV,
    _reach,
    blind_tip,
    erode_per_line,
    noise_level,
    onset_from_p,
    reconstruct_surface,
    tip_kernel,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def blind_step_only(monkeypatch):
    """Test the blind-tip debris step on its own; the tip-shape step has its own tests."""
    monkeypatch.setenv("TIPMONITOR_TIP_SHAPE", "0")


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


DEBRIS = np.array([0.1, 0.0, 0.0, 0.0, 0.9])
BLUNTING = np.array([0.1, 0.9, 0.0, 0.0, 0.0])


@pytest.fixture(scope="module")
def debris_scan():
    """Sharp spikes 42 px apart, imaged at 1 nm/px with a 2 nm tip, then a 10 nm tip from line 130.

    The detector's radius stays at 2 nm (as it often does on debris), so only the blind tip can
    follow the blunter tip after the onset.
    """
    rng = np.random.default_rng(0)
    ny, nx, onset = 448, 352, 130
    y, x = np.mgrid[0:ny, 0:nx]
    surface = np.zeros((ny, nx))
    for cy in range(20, ny, 42):
        for cx in range(20, nx, 42):
            py, px = cy + rng.integers(-4, 5), cx + rng.integers(-4, 5)
            surface = np.maximum(surface, rng.uniform(6, 12) - 2.0 * np.hypot(y - py, x - px))
    surface = np.maximum(surface, 0.0)
    half_width = int(np.ceil(_reach(float(np.ptp(surface)) + 1, 10.0)))
    image = np.empty_like(surface)
    image[:onset] = dilate(surface, tip_kernel(2.0, 1.0, half_width).astype(float))[:onset]
    image[onset:] = dilate(surface, tip_kernel(10.0, 1.0, half_width).astype(float))[onset:]
    image += rng.normal(0.0, 0.03, image.shape)
    p = np.r_[np.zeros(onset), np.full(ny - onset, 0.9)]
    return {"surface": surface, "image": image, "radius": np.full(ny, 2.0), "p": p, "onset": onset}


def test_onset_from_p_finds_the_rise():
    p = np.r_[np.zeros(300), np.full(300, 0.8)] + np.random.default_rng(1).normal(0, 0.05, 600)
    assert abs(onset_from_p(p) - 300) <= 3
    assert onset_from_p(np.zeros(110)) == 103  # too few lines: the first possible onset


def test_blind_tip_is_an_outer_bound(debris_scan):
    window = debris_scan["image"][debris_scan["onset"] + 32 :]
    tip, info = blind_tip(window, 2 * noise_level(window))
    true_tip = tip_kernel(10.0, 1.0, tip.shape[0] // 2).astype(float)
    reachable = true_tip >= -float(np.ptp(window))
    assert info["active_peaks"] >= 10
    assert np.all(tip <= 0) and tip[tip.shape[0] // 2, tip.shape[1] // 2] == 0
    assert np.all(tip[reachable] >= true_tip[reachable] - 1e-9)  # never sharper than the real tip


def test_blind_debris_step_improves_a_debris_scan(debris_scan):
    s = debris_scan
    plain = erode_per_line(s["image"], s["radius"], 1.0)
    surface, info = reconstruct_surface(s["image"], s["radius"], 1.0, s["p"], DEBRIS)
    assert info["blind_debris"], info
    assert abs(info["onset"] - s["onset"]) <= 3
    assert surface.dtype == np.float32 and surface.shape == s["image"].shape
    # lines far enough before the onset never see the blind tip
    np.testing.assert_array_equal(surface[: info["onset"] - 50], plain[: info["onset"] - 50])
    after = slice(s["onset"], None)

    def rmse(a):
        return float(np.sqrt(np.mean((a[after] - s["surface"][after]) ** 2)))

    assert rmse(surface) < 0.5 * rmse(plain)


@pytest.mark.parametrize(
    "case, pixel, probs, switch",
    [
        ("switched off", 1.0, DEBRIS, False),
        ("not predicted debris", 1.0, BLUNTING, None),
        ("pixel size not 1 nm/px", 5.0, DEBRIS, None),
    ],
)
def test_plain_erosion_when_the_step_does_not_apply(debris_scan, case, pixel, probs, switch):
    s = debris_scan
    image = s["image"][:, :160]
    surface, info = reconstruct_surface(
        image, s["radius"], pixel, s["p"], probs, blind_debris=switch
    )
    assert not info["blind_debris"] and info["reason"].startswith(case)
    np.testing.assert_array_equal(surface, erode_per_line(image, s["radius"], pixel))


def test_environment_variable_switches_the_step_off(debris_scan, monkeypatch):
    s = debris_scan
    image = s["image"][:, :160]
    monkeypatch.setenv(BLIND_DEBRIS_ENV, "0")
    surface, info = reconstruct_surface(image, s["radius"], 1.0, s["p"], DEBRIS)
    assert info == {"blind_debris": False, "reason": "switched off"}
    np.testing.assert_array_equal(surface, erode_per_line(image, s["radius"], 1.0))


def test_too_few_peaks_keeps_plain_erosion():
    rng = np.random.default_rng(2)
    image = rng.normal(0.0, 0.05, (300, 200))
    p = np.r_[np.zeros(150), np.full(150, 0.9)]
    surface, info = reconstruct_surface(image, np.full(300, 2.0), 1.0, p, DEBRIS)
    assert not info["blind_debris"] and info["reason"].startswith("too few sharp features")
    np.testing.assert_array_equal(surface, erode_per_line(image, np.full(300, 2.0), 1.0))
