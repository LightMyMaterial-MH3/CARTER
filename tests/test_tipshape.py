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
