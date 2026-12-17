from pathlib import Path

import numpy as np
import pytest

from tipmonitor.config import DataConfig

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tips():
    from tipmonitor.organizers import use_organizer_code

    folder = DataConfig.load(ROOT / "configs" / "data.yaml").path("organizers")
    if not (folder / "simulator").is_dir():
        pytest.skip("the organizers' simulator is not available")
    use_organizer_code(folder)
    from simulator import tips

    return tips


def bumps(shape, pixel_size_nm, seed):
    """Sharp spikes on a flat substrate: their image is the tip itself, copied at each spike."""
    rng = np.random.default_rng(seed)
    surface = np.zeros(shape)
    ys = rng.integers(10, shape[0] - 10, 60)
    xs = rng.integers(10, shape[1] - 10, 60)
    surface[ys, xs] = rng.uniform(15, 30, ys.size)
    return surface


def image_of(surface, kernel):
    from tipmonitor.detectors.tipshape import dilate

    return dilate(surface, kernel)


def dilate_two(surface, tips, px, half, onset, damaged):
    """Image with the intact tip before ``onset`` and ``damaged`` from it on."""
    intact = tips.tip_kernel(tips.TipState(), px, half).astype(np.float64)
    after = tips.tip_kernel(damaged, px, half).astype(np.float64)
    image = image_of(surface, intact)
    image[onset:] = image_of(surface, after)[onset:]
    return image


@pytest.mark.parametrize("shape_id", ["crescent", "tripod", "fork"])
def test_debris_pick_finds_the_catalog_shape(tips, shape_id):
    from tipmonitor.detectors.tipshape import debris_state

    px = 5.0
    state = tips.tip_schedule("debris_pickup", 0, n_lines=2, debris_shape_id=shape_id)[-1]
    half = tips.half_width_px([state], px, 30.0)
    kernel = tips.tip_kernel(state, px, half).astype(np.float64)
    kernel = np.where(kernel >= -30.0, kernel, -np.inf)
    image = image_of(bumps((160, 256), px, 1), kernel)
    image += np.random.default_rng(2).normal(0, 0.05, image.shape)
    _, info = debris_state(image, px)
    assert info["debris_shape"] == shape_id


def test_fracture_plateau_is_recovered(tips):
    from tipmonitor.detectors.tipshape import fracture_state

    px = 1.0
    state = tips.tip_schedule(
        "abrupt_fracture", 0, n_lines=2, radius_nm=2.0, plateau_radius_nm=10.0
    )[-1]
    half = tips.half_width_px([state], px, 30.0)
    kernel = tips.tip_kernel(state, px, half).astype(np.float64)
    kernel = np.where(kernel >= -30.0, kernel, -np.inf)
    image = image_of(bumps((128, 256), px, 3), kernel)
    image += np.random.default_rng(4).normal(0, 0.05, image.shape)
    _, info = fracture_state(image, px, 2.0)
    assert abs(info["plateau_nm"] - 10.0) <= 2.0


def test_other_classes_get_no_fit():
    from tipmonitor.detectors.tipshape import fitted_kernels

    assert fitted_kernels(np.zeros((256, 64)), np.full(256, 2.0), 1.0, 100, 1) is None


def test_opening_of_an_image_by_its_own_tip_gives_it_back(tips):
    from tipmonitor.detectors.tipshape import capped_kernel, dilate, residual_and_gain

    px = 5.0
    state = tips.tip_schedule(
        "double_tip", 0, n_lines=2, offset_nm=(15.0, 10.0, 1.0), radius_nm=4.0
    )[-1]
    kernel = capped_kernel(state, px)
    image = dilate(bumps((96, 128), px, 5), kernel)
    residual, gain = residual_and_gain(image, kernel)
    assert abs(residual) < 1e-9
    assert gain > 0


def test_double_tip_residual_tells_the_offset_from_its_mirror(tips):
    """The second apex at (du, dv) explains the image; the one at (-du, -dv) does not."""
    from tipmonitor.detectors.tipshape import capped_kernel, residual_and_gain

    px = 5.0

    def kernel(offset):
        state = tips.tip_schedule("double_tip", 0, n_lines=2, offset_nm=offset, radius_nm=4.0)
        return capped_kernel(state[-1], px)

    true_kernel = kernel((15.0, 10.0, 1.0))
    image = image_of(bumps((96, 128), px, 6), true_kernel)
    image += np.random.default_rng(7).normal(0, 0.05, image.shape)
    true_residual = residual_and_gain(image, true_kernel)[0]
    mirror_residual = residual_and_gain(image, kernel((-15.0, -10.0, 1.0)))[0]
    assert true_residual < 0.25 * mirror_residual


def test_fitted_kernels_use_the_fitted_tip_from_the_onset_on(tips):
    from tipmonitor.detectors.tipshape import FRACTURE_CLASS, fitted_kernels

    image = np.random.default_rng(8).normal(0, 0.05, (256, 96))
    image[100:110, 40:50] += 20.0
    kernels, rows, info = fitted_kernels(image, np.full(256, 2.0), 1.0, 150, FRACTURE_CLASS)
    assert kernels.shape[0] == 2 and kernels.shape[1] == kernels.shape[2]
    assert np.all(rows[:150] == 0) and np.all(rows[150:] == 1)
    np.testing.assert_array_equal(
        kernels[0], tips.tip_kernel(tips.TipState(), 1.0, kernels.shape[1] // 2)
    )
    assert {"plateau_nm", "radius_nm"} <= set(info)


def test_double_tip_at_1_nm_per_px_and_short_windows_get_no_fit():
    from tipmonitor.detectors.tipshape import (
        DEBRIS_CLASS,
        DOUBLE_TIP_CLASS,
        MIN_WINDOW_LINES,
        fitted_kernels,
    )

    image = np.zeros((256, 64))
    assert fitted_kernels(image, np.full(256, 2.0), 1.0, 100, DOUBLE_TIP_CLASS) is None
    onset = 256 - MIN_WINDOW_LINES
    assert fitted_kernels(image, np.full(256, 2.0), 1.0, onset, DEBRIS_CLASS) is None


def test_reconstruct_surface_erodes_with_the_fitted_tip_after_the_onset(tips, monkeypatch):
    from tipmonitor.detectors.surface import erode_per_line, reconstruct_surface

    monkeypatch.setenv("TIPMONITOR_TIP_SHAPE", "1")
    px, ny, onset = 1.0, 256, 130
    fractured = tips.tip_schedule(
        "abrupt_fracture", 0, n_lines=2, radius_nm=2.0, plateau_radius_nm=10.0
    )[-1]
    half = tips.half_width_px([fractured], px, 30.0)
    surface = bumps((ny, 160), px, 9)
    image = dilate_two(surface, tips, px, half, onset, fractured)
    image += np.random.default_rng(10).normal(0, 0.05, image.shape)
    p = np.r_[np.zeros(onset), np.full(ny - onset, 0.9)]
    fracture = np.array([0.1, 0.0, 0.9, 0.0, 0.0])
    radius = np.full(ny, 2.0)
    estimate, info = reconstruct_surface(image, radius, px, p, fracture)
    plain = erode_per_line(image, radius, px)
    assert info.get("tip_shape") and abs(info["onset"] - onset) <= 3
    assert abs(info["plateau_nm"] - 10.0) <= 2.0
    early = slice(0, info["onset"] - half - 1)
    np.testing.assert_allclose(estimate[early], plain[early], atol=1e-4)
    late = slice(onset + half, None)

    def error(a):
        return float(np.abs(a[late] - surface[late]).mean())

    assert error(estimate) < 0.5 * error(plain)


def test_debris_pick_ignores_shapes_wider_than_a_short_window(tips):
    from tipmonitor.detectors.tipshape import debris_state

    px = 1.0
    state = tips.tip_schedule("debris_pickup", 0, n_lines=2, debris_shape_id="fork")[-1]
    half = tips.half_width_px([state], px, 30.0)
    kernel = tips.tip_kernel(state, px, half).astype(np.float64)
    kernel = np.where(kernel >= -30.0, kernel, -np.inf)
    image = image_of(bumps((92, 512), px, 5), kernel)
    image += np.random.default_rng(6).normal(0, 0.05, image.shape)
    _, info = debris_state(image, px)
    assert info["debris_shape"] == "fork"
