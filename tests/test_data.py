import numpy as np
import pytest

from tipmonitor.data import labels
from tipmonitor.data.augment import augment_preprocessed, augment_raw
from tipmonitor.data.preprocess import LinePreprocessor, preprocess_scan, shorth_mode
from tipmonitor.data.sets import in_holdout

ALWAYS = {"p_mirror": 1.0, "p_flip_clean": 1.0, "p_noise": 0.0}


def test_shorth_mode_finds_substrate_under_dense_features():
    row = np.concatenate([np.zeros(30), np.linspace(5, 50, 70)])
    assert np.median(row) > 5
    assert shorth_mode(row[None])[0] == pytest.approx(0.0)


def test_preprocessing_is_causal():
    rng = np.random.default_rng(0)
    trace = rng.normal(0, 0.1, (120, 64)).astype(np.float32)
    retrace = trace + rng.normal(0, 0.05, trace.shape).astype(np.float32)
    first = preprocess_scan(trace, retrace)
    trace[80:] += 7.0
    second = preprocess_scan(trace, retrace)
    assert np.array_equal(first["trace"][:80], second["trace"][:80])
    assert np.array_equal(first["off_trace"][:80], second["off_trace"][:80])


def test_warmup_must_end_before_first_onset():
    with pytest.raises(ValueError):
        LinePreprocessor(warmup=103)


def test_line_targets():
    clean = labels.line_targets(-1, -1, 0.0, n=10)
    assert clean.tolist() == [0] * 10
    damaged = labels.line_targets(3, 6, 2.0, n=10)
    assert damaged.tolist() == [0, 0, 0, -1, -1, -1, 1, 1, 1, 1]
    faint = labels.line_targets(3, -1, 0.2, n=10)
    assert faint.tolist() == [0, 0, 0, -1, -1, -1, -1, -1, -1, -1]
    never_prints = labels.line_targets(3, -1, 0.0, n=10)
    assert never_prints.tolist() == [0] * 10


def test_blunting_radius_ramps_after_onset():
    params = {"rate_nm_per_line": 0.5, "max_radius_nm": 4.0}
    radius = labels.radius_from_tip_params(labels.BLUNTING, 5, params, n=12)
    assert radius[:6].tolist() == [2.0] * 6
    assert radius[6] == 2.5
    assert radius[-1] == 4.0


def test_debris_is_never_mirrored_and_damage_never_flipped():
    trace = np.arange(12, dtype=np.float32).reshape(3, 4)
    retrace = trace + 100
    rng = np.random.default_rng(0)
    out_trace, _ = augment_raw(trace, retrace, 4, 0.05, rng, ALWAYS)
    assert np.array_equal(out_trace, trace)
    out_trace, _ = augment_raw(trace, retrace, 1, 0.05, rng, ALWAYS)
    assert np.array_equal(out_trace, retrace[:, ::-1])


def test_cached_mirror_swaps_offsets():
    scan = {
        "trace": np.zeros((2, 3), np.float32),
        "retrace": np.ones((2, 3), np.float32),
        "offsets": np.array([[1.0, 2.0], [3.0, 4.0]], np.float32),
        "sigma": np.full(2, 0.1, np.float32),
    }
    out = augment_preprocessed(scan, 0, np.random.default_rng(0), p_mirror=1.0, p_noise=0.0)
    assert out["offsets"].tolist() == [[2.0, 1.0], [4.0, 3.0]]
    assert out["trace"].sum() == 6


def test_holdout_is_deterministic_and_near_the_fraction():
    groups = [f"analytic:beads:{i}" for i in range(2000)]
    share = np.mean([in_holdout(g, 0.1) for g in groups])
    assert 0.07 < share < 0.13
    assert in_holdout(groups[0], 0.1) == in_holdout(groups[0], 0.1)
