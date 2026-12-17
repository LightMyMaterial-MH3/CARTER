"""Levelling of a finished scan before surface reconstruction.

The image of a scan carries a background that the true surface does not have: a fast-axis tilt and
bow common to every line, and one offset per line (slow-axis tilt and bow, drift, 1/f line noise).
The scorer removes only one constant, so this background stays in the surface error unless it is
removed first. The steps are:

1. Align the retrace to the trace by the median of their difference on each line, then take the
   pointwise minimum of the two.
2. Remove a quadratic fast-axis profile, fitted to the column median of line-centred data.
3. Find the line offsets by least squares on median line differences at several lags (1 to 16
   lines), using only pixels away from feature edges. Several lags keep the error from adding up
   like a random walk, as chaining neighbouring lines alone does.
4. Refine on the substrate: pixels within a few noise levels of the image's height mode set each
   line's offset and the fast-axis profile again. Lines with too few such pixels keep step 3.

Tall objects that cover much of a line (bacteria) bias the plain line medians that the organizers'
baseline uses; step 4 is what makes those scenes work.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr

LAGS = (1, 2, 4, 8, 16)
EDGE_GRADIENT_FACTOR = 3.0  # feature edge: gradient above this multiple of the median
MIN_MASKED_PIXELS = 20
SUBSTRATE_NOISE_FACTOR = 3.0
SUBSTRATE_BAND_FLOOR_NM = 0.05
SUBSTRATE_MIN_PIXELS = 64
SUBSTRATE_ROUNDS = 2
MODE_FRACTION = 0.2


def aligned_minimum(trace, retrace) -> np.ndarray:
    """Pointwise minimum of the trace and the retrace shifted onto it line by line."""
    t = np.asarray(trace, np.float64)
    r = np.asarray(retrace, np.float64)
    offset = np.median(t - r, axis=1, keepdims=True)
    return np.minimum(t, r + offset)


def _quadratic(x, values, rounds=3):
    """Robust quadratic fit of ``values`` over ``x``; returns the fitted curve."""
    keep = np.isfinite(values)
    for _ in range(rounds):
        fit = np.polyfit(x[keep], values[keep], 2)
        error = values - np.polyval(fit, x)
        spread = 1.4826 * np.median(np.abs(error[keep] - np.median(error[keep]))) + 1e-9
        new_keep = np.isfinite(values) & (np.abs(error - np.median(error[keep])) < 3 * spread)
        if new_keep.sum() < x.size // 4:
            break
        keep = new_keep
    return np.polyval(np.polyfit(x[keep], values[keep], 2), x)


def fast_axis_profile(image) -> np.ndarray:
    """Quadratic fast-axis background from the column median of line-centred data."""
    x = np.linspace(-1.0, 1.0, image.shape[1])
    column = np.median(image - np.median(image, axis=1, keepdims=True), axis=0)
    return _quadratic(x, column)


def edge_free_mask(image, factor=EDGE_GRADIENT_FACTOR) -> np.ndarray:
    """Mark the pixels away from feature edges, where both image gradients are small."""
    gy = np.abs(np.diff(image, axis=0, append=image[-1:]))
    gx = np.abs(np.diff(image, axis=1, append=image[:, -1:]))
    gradient = np.maximum(gx, gy)
    return gradient < factor * np.median(gradient)


def _masked_line_medians(difference, mask):
    """Median of each line of ``difference`` over ``mask``, or over the whole line if too few."""
    masked = np.where(mask, difference, np.nan)
    counts = mask.sum(axis=1)
    medians = np.nanmedian(
        np.where(counts[:, None] >= MIN_MASKED_PIXELS, masked, difference), axis=1
    )
    return medians


def line_offsets(image, mask=None, lags=LAGS) -> np.ndarray:
    """Offset of every line, by weighted least squares on median differences at several lags."""
    n = image.shape[0]
    rows, cols, values, rhs, weights = [], [], [], [], []
    equation = 0
    for lag in lags:
        if lag >= n:
            continue
        difference = image[lag:] - image[:-lag]
        if mask is None:
            medians = np.median(difference, axis=1)
        else:
            medians = _masked_line_medians(difference, mask[lag:] & mask[:-lag])
        count = n - lag
        index = equation + np.arange(count)
        rows += [index, index]
        cols += [np.arange(lag, n), np.arange(count)]
        values += [np.ones(count), -np.ones(count)]
        rhs.append(medians)
        weights.append(np.full(count, 1.0 / np.sqrt(lag)))
        equation += count
    rows.append(np.array([equation]))
    cols.append(np.array([0]))
    values.append(np.array([1.0]))
    rhs.append(np.array([0.0]))
    weights.append(np.array([1.0]))
    row = np.concatenate(rows)
    w = np.concatenate(weights)
    matrix = coo_matrix(
        (np.concatenate(values) * w[row], (row, np.concatenate(cols))), shape=(equation + 1, n)
    )
    return lsqr(matrix.tocsr(), np.concatenate(rhs) * w, atol=1e-10, btol=1e-10)[0]


def height_mode(values, fraction=MODE_FRACTION) -> float:
    """Centre of the shortest interval that holds ``fraction`` of the values."""
    v = np.sort(np.asarray(values, np.float64).ravel())
    k = max(int(fraction * v.size), 2)
    start = int(np.argmin(v[k:] - v[:-k]))
    return float(np.median(v[start : start + k]))


def _nanmedian(values, axis):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # lines or columns without substrate
        return np.nanmedian(values, axis=axis)


def refine_on_substrate(image, noise_nm, rounds=SUBSTRATE_ROUNDS) -> np.ndarray:
    """Re-level line offsets and the fast-axis profile on substrate pixels, near the height mode."""
    z = np.array(image, np.float64)
    x = np.linspace(-1.0, 1.0, z.shape[1])
    band = SUBSTRATE_NOISE_FACTOR * noise_nm + SUBSTRATE_BAND_FLOOR_NM
    for _ in range(rounds):
        mode = height_mode(z[::4, ::4])
        substrate = np.abs(z - mode) < band
        enough = substrate.sum(axis=1) >= SUBSTRATE_MIN_PIXELS
        if enough.any():
            line_level = _nanmedian(np.where(substrate, z, np.nan), axis=1)
            z -= np.where(enough, line_level - mode, 0.0)[:, None]
        substrate = np.abs(z - mode) < band
        column_count = substrate.sum(axis=0)
        column = np.where(
            column_count >= SUBSTRATE_MIN_PIXELS,
            _nanmedian(np.where(substrate, z, np.nan), axis=0),
            np.nan,
        )
        if np.isfinite(column).sum() > z.shape[1] // 4:
            ok = np.isfinite(column)
            z -= (np.polyval(np.polyfit(x[ok], column[ok], 2), x) - mode)[None, :]
    return z


def noise_level(image) -> float:
    """sqrt(sigma_px^2 + sigma_line^2) in nm, from robust (MAD) estimates."""
    d2 = image[:, 2:] - 2 * image[:, 1:-1] + image[:, :-2]
    sigma_px = np.median(np.abs(d2 - np.median(d2))) / 0.6745 / np.sqrt(6)
    line_steps = np.diff(np.median(image, axis=1))
    sigma_line = np.median(np.abs(line_steps - np.median(line_steps))) / 0.6745 / np.sqrt(2)
    return float(np.hypot(sigma_px, sigma_line))


def level_scan(trace, retrace) -> np.ndarray:
    """Return the levelled minimum of trace and retrace, in nm (float64)."""
    z = aligned_minimum(trace, retrace)
    z = z - fast_axis_profile(z)[None, :]
    z = z - line_offsets(z, mask=edge_free_mask(z))[:, None]
    return refine_on_substrate(z, noise_level(z))
