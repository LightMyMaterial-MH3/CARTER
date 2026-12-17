"""Training augmentations that keep every label exact under the organizers' simulator.

* Mirroring x and swapping trace and retrace is exact for classes 0 to 3: the dilation commutes
  with mirroring surface and tip. The debris shapes are not mirror symmetric, so debris scans are
  never mirrored.
* Flipping y reverses time, which would sharpen a damaged tip, so only clean scans are flipped.
* Extra noise is independent per channel (shared noise would look like a tip change) and stays
  within the simulator's range. Noise can be added, never removed.
"""

from __future__ import annotations

import numpy as np

DEBRIS = 4
MAX_SENSOR_NOISE_NM = 0.15


def _extra_noise(rng: np.random.Generator, sigma_now: float) -> float:
    """Draw a new noise level up to the simulator's maximum; return the noise to add."""
    target = float(rng.uniform(sigma_now, max(sigma_now, MAX_SENSOR_NOISE_NM)))
    return float(np.sqrt(max(target**2 - sigma_now**2, 0.0)))


def augment_raw(trace, retrace, cls: int, sigma_now: float, rng, settings: dict):
    """Augment raw images before preprocessing (stream model training).

    ``settings`` holds the probabilities ``p_mirror``, ``p_flip_clean`` and ``p_noise``.
    """
    if cls != DEBRIS and rng.uniform() < settings["p_mirror"]:
        mirrored_trace = np.ascontiguousarray(retrace[:, ::-1])
        mirrored_retrace = np.ascontiguousarray(trace[:, ::-1])
        trace, retrace = mirrored_trace, mirrored_retrace
    if cls == 0 and rng.uniform() < settings["p_flip_clean"]:
        trace, retrace = np.ascontiguousarray(trace[::-1]), np.ascontiguousarray(retrace[::-1])
    if rng.uniform() < settings["p_noise"]:
        extra = _extra_noise(rng, sigma_now)
        if extra > 0:
            trace = trace + rng.normal(0, extra, trace.shape).astype(np.float32)
            retrace = retrace + rng.normal(0, extra, retrace.shape).astype(np.float32)
    return trace, retrace


def augment_preprocessed(scan: dict, cls: int, rng, p_mirror: float, p_noise: float) -> dict:
    """Augment preprocessed arrays (classifier training from the cache).

    ``scan`` holds ``trace``, ``retrace``, ``offsets`` (lines, 2) and ``sigma`` (lines,).
    """
    trace, retrace = scan["trace"], scan["retrace"]
    offsets, sigma = scan["offsets"], scan["sigma"]
    if cls != DEBRIS and rng.random() < p_mirror:
        trace, retrace = retrace[:, ::-1], trace[:, ::-1]
        offsets = offsets[:, ::-1]
    if rng.random() < p_noise:
        extra = _extra_noise(rng, float(sigma[-1]))
        if extra > 0:
            trace = trace + rng.normal(0, extra, trace.shape).astype(np.float32)
            retrace = retrace + rng.normal(0, extra, retrace.shape).astype(np.float32)
            sigma = np.sqrt(sigma**2 + extra**2).astype(np.float32)
    return {"trace": trace, "retrace": retrace, "offsets": offsets, "sigma": sigma}
