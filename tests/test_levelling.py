"""Levelling recovers a known background, also when tall objects cover much of each line."""

import numpy as np
import pytest

from tipmonitor.detectors.levelling import level_scan, line_offsets


def _scene(coverage, rng):
    """Flat substrate with tall domes covering about ``coverage`` of the area."""
    n = 256
    y, x = np.mgrid[0:n, 0:n]
    surface = np.zeros((n, n))
    while (surface > 0.5).mean() < coverage:
        cy, cx, r = rng.integers(0, n), rng.integers(0, n), rng.integers(8, 20)
        dome = 25.0 * np.sqrt(np.clip(1 - ((y - cy) ** 2 + (x - cx) ** 2) / r**2, 0, None))
        surface = np.maximum(surface, dome)
    return surface


def _background(n, rng):
    across = np.linspace(-1, 1, n)
    lines = np.cumsum(rng.normal(0, 0.1, n))  # 1/f-like line offsets
    drift = 0.003 * np.arange(n)
    return 1.5 * across[None, :] + 2.0 * across[None, :] ** 2 + (lines + drift)[:, None]


def _error(estimate, truth):
    difference = estimate - truth
    return float(np.sqrt(np.mean((difference - difference.mean()) ** 2)))


@pytest.mark.parametrize("coverage", [0.1, 0.4])
def test_level_scan_removes_the_background(coverage):
    rng = np.random.default_rng(1)
    surface = _scene(coverage, rng)
    background = _background(surface.shape[0], rng)
    noise = rng.normal(0, 0.03, (2,) + surface.shape)
    trace = surface + background + noise[0]
    retrace = surface + background + 0.4 + noise[1]
    raw = _error(np.minimum(trace, retrace), surface)
    levelled = _error(level_scan(trace, retrace), surface)
    assert raw > 0.5
    assert levelled < 0.1


def test_line_offsets_recover_pure_offsets():
    rng = np.random.default_rng(2)
    image = rng.normal(0, 0.01, (128, 200))
    offsets = np.cumsum(rng.normal(0, 0.2, 128))
    estimate = line_offsets(image + offsets[:, None])
    assert np.allclose(estimate - estimate[0], offsets - offsets[0], atol=0.02)
