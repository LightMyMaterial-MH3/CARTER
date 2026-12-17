"""Causal line-by-line preprocessing, shared by training and the streaming detector.

Each line is processed using only the lines received before it:

1. The first ``warmup`` lines (always imaged by the intact tip, since damage starts at line 103 or
   later) give a noise estimate and a frozen quadratic x profile for tilt and bow.
2. Each channel is levelled by an offset that follows the line to line change of flat substrate
   pixels. Heights stay in nm.
3. The outputs are the levelled trace and retrace, their pointwise minimum, both offset series and
   the noise estimate.
"""

from __future__ import annotations

import numpy as np

SUBSTRATE_BAND_NM = 1.0
SUBSTRATE_BAND_SIGMAS = 5.0
MODE_FRACTION = 0.25
FIRST_POSSIBLE_ONSET = 103


def shorth_mode(values: np.ndarray, fraction: float = MODE_FRACTION) -> np.ndarray:
    """Return the mode of each row of ``values``.

    The mode is the median of the shortest interval holding ``fraction`` of the values. It stays
    on the substrate level as long as that fraction of pixels is substrate, where a plain median
    needs half of them.
    """
    v = np.sort(np.asarray(values, dtype=np.float64), axis=-1)
    n = v.shape[-1]
    if n == 0:
        return np.zeros(v.shape[:-1])
    m = min(max(2, int(np.ceil(fraction * n))), n)
    widths = v[..., m - 1 :] - v[..., : n - m + 1]
    start = np.argmin(widths, axis=-1)
    window = start[..., None] + np.arange(m)
    return np.median(np.take_along_axis(v, window, axis=-1), axis=-1)


def _mode(values: np.ndarray) -> float:
    return float(shorth_mode(values[None, :])[0])


def _mad_sigma(values: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def fit_x_profile(lines: np.ndarray, iterations: int = 5) -> np.ndarray:
    """Fit a zero-mean quadratic x profile (tilt and bow) to a stack of early lines.

    The column median of the mode-levelled lines is fitted on its substrate pixels, which are found
    by iterative trimming, so persistent features do not bend the profile.
    """
    lines = np.asarray(lines, np.float64)
    width = lines.shape[1]
    levelled = lines - shorth_mode(lines)[:, None]
    profile = np.median(levelled, axis=0)
    x = np.linspace(-1.0, 1.0, width)

    residual = profile - _mode(profile)
    quiet = np.abs(residual) < np.percentile(np.abs(residual), 25)
    substrate = np.abs(residual) <= max(3.0 * _mad_sigma(residual[quiet]), 0.3)
    coefficients = np.zeros(3)
    for _ in range(iterations):
        if substrate.sum() < 16:
            break
        coefficients = np.polyfit(x[substrate], profile[substrate], 2)
        residual = profile - np.polyval(coefficients, x)
        band = max(3.0 * _mad_sigma(residual[substrate]), 0.3)
        updated = np.abs(residual - _mode(residual[substrate])) <= band
        if np.array_equal(updated, substrate):
            break
        substrate = updated
    fitted = np.polyval(coefficients, x)
    return fitted - fitted.mean()


class LinePreprocessor:
    """Streaming preprocessor for one scan.

    Call :meth:`step` with the trace and retrace rows of lines 0, 1, 2, ... in order.

    Parameters
    ----------
    warmup : int
        Number of early lines used for the noise estimate and the x profile.
    """

    def __init__(self, warmup: int = 32):
        if not 2 <= warmup < FIRST_POSSIBLE_ONSET:
            raise ValueError(f"warmup must lie in [2, {FIRST_POSSIBLE_ONSET})")
        self.warmup = warmup
        self.line = 0
        self.sigma = float("nan")
        self._noise_estimates: list[float] = []
        self._early_rows: list[np.ndarray] = []
        self._x_profile: np.ndarray | None = None
        self._previous_rows: list[np.ndarray | None] = [None, None]
        self._offsets = [0.0, 0.0]

    def step(self, trace_row: np.ndarray, retrace_row: np.ndarray) -> dict:
        """Preprocess one line and return its levelled rows, offsets and noise estimate."""
        trace = np.asarray(trace_row, np.float64)
        retrace = np.asarray(retrace_row, np.float64)
        y = self.line

        if y < self.warmup:
            self._update_noise(trace, retrace)
            self._early_rows.extend([trace.copy(), retrace.copy()])
            if y == self.warmup - 1:
                self._freeze_x_profile()
        if self._x_profile is not None and y >= self.warmup:
            if y == self.warmup:
                # Earlier rows were stored before the profile existed; correct them so the first
                # corrected line difference has no profile step.
                self._previous_rows = [row - self._x_profile for row in self._previous_rows]
            trace = trace - self._x_profile
            retrace = retrace - self._x_profile

        offset_trace = self._level(0, trace)
        offset_retrace = self._level(1, retrace)
        levelled_trace = trace - offset_trace
        levelled_retrace = retrace - offset_retrace
        self.line += 1
        return {
            "trace": levelled_trace.astype(np.float32),
            "retrace": levelled_retrace.astype(np.float32),
            "min": np.minimum(levelled_trace, levelled_retrace).astype(np.float32),
            "off_trace": offset_trace,
            "off_retrace": offset_retrace,
            "sigma": self.sigma,
        }

    def _update_noise(self, trace: np.ndarray, retrace: np.ndarray) -> None:
        difference = trace - retrace
        difference = difference - np.median(difference)
        self._noise_estimates.append(_mad_sigma(difference) / np.sqrt(2.0))
        self.sigma = float(np.median(self._noise_estimates))

    def _freeze_x_profile(self) -> None:
        trace_rows = self._early_rows[0::2]
        retrace_rows = self._early_rows[1::2]
        self._x_profile = fit_x_profile(np.vstack(trace_rows + retrace_rows))
        self._early_rows = []

    def _level(self, channel: int, row: np.ndarray) -> float:
        previous = self._previous_rows[channel]
        if previous is None:
            offset = _mode(row)
        else:
            change = row - previous
            previous_levelled = previous - self._offsets[channel]
            sigma = self.sigma if np.isfinite(self.sigma) else 0.1
            band = max(SUBSTRATE_BAND_NM, SUBSTRATE_BAND_SIGMAS * sigma)
            substrate = np.abs(previous_levelled) < band
            if substrate.sum() >= 0.1 * change.size:
                offset = self._offsets[channel] + float(np.median(change[substrate]))
            else:
                offset = self._offsets[channel] + float(np.median(change))
        self._previous_rows[channel] = row
        self._offsets[channel] = offset
        return offset


def preprocess_scan(trace: np.ndarray, retrace: np.ndarray, warmup: int = 32) -> dict:
    """Run a whole scan through :class:`LinePreprocessor`, line by line.

    Returns
    -------
    dict
        ``trace``, ``retrace`` and ``min`` as (lines, width) float32 arrays, and ``off_trace``,
        ``off_retrace`` and ``sigma`` as float64 series with one value per line.
    """
    preprocessor = LinePreprocessor(warmup)
    rows = [preprocessor.step(trace[y], retrace[y]) for y in range(trace.shape[0])]
    out = {key: np.stack([row[key] for row in rows]) for key in ("trace", "retrace", "min")}
    for key in ("off_trace", "off_retrace", "sigma"):
        out[key] = np.array([row[key] for row in rows], np.float64)
    return out
