"""Surface reconstruction: erode the image line by line with the tip of each line.

The tip of line ``y`` is the organizers' simulator tip, a cone with a spherical cap (half-angle
15 degrees, one apex, no plateau), whose cap radius is the detector's radius for that line.
Erosion is the exact adjoint of the simulator's imaging (``simulator/twin.py``, ``dilate_rows``),
where image line ``y`` is made with the tip of line ``y``::

    S_hat(y, x) = min over (u, v) of  I(y + u, x + v) - K_{y+u}[u + h, v + h]

The kernel and reach formulas copy ``simulator/tips.py`` (``_depth``, ``_reach``, ``tip_kernel``),
so the kernels are identical to ``simulator.tips.tip_kernel``.
Radii are rounded to 0.1 nm, so a scan needs only a few dozen distinct kernels.

Tip-shape step (:func:`reconstruct_surface`, on by default)
------------------------------------------------------------
For a scan predicted fracture, double tip (5 nm/px and above) or debris, the tip from the onset on
is first fitted among the organizers' simulator tips (:mod:`tipmonitor.detectors.tipshape`). It
needs the simulator to be importable and relies on the test tips being simulator tips, so it should
be off on real scans: ``TIPMONITOR_TIP_SHAPE=0``. When it applies, the blind-tip debris step below
is not used.

Blind-tip debris step (:func:`reconstruct_surface`, on by default)
-------------------------------------------------------------------
Debris on the tip is not a blunter sphere, so a radius alone describes it badly. When the detector
calls the scan debris, the tip after the onset is instead estimated from the image itself
(Villarrubia's blind estimation, first order: at an image peak the apex is the contact point, so
``P(u) <= I(x + u) - I(x)``). The step is used only when all of these hold, otherwise the plain
radius erosion is kept:

- the predicted class (argmax of the last-line class probabilities) is 4, debris;
- the pixel size is 1 nm/px;
- the window, from the onset + 32 lines to the last line, has at least 64 lines;
- the estimate is valid: at least 10 distinct sharp peaks constrain it, and it is not sharper than
  the radius tip (half-width through the apex along x and y at depths 1, 2 and 5 nm).

The onset is the change point of the detector's own p per line (never a true onset). Lines before
the onset keep the radius tip. Turn the step off with ``blind_debris=False``, or for a whole run
with the environment variable ``TIPMONITOR_BLIND_DEBRIS=0``.
"""

from __future__ import annotations

import os

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter

HALF_ANGLE_DEG = 15.0
RADIUS_STEP_NM = 0.1
NOMINAL_RADIUS_NM = 2.0

BLIND_DEBRIS_ENV = "TIPMONITOR_BLIND_DEBRIS"  # "0" turns the blind-tip debris step off
DEBRIS_CLASS = 4
TIP_SHAPE_ENV = "TIPMONITOR_TIP_SHAPE"
BLIND_PIXEL_SIZE_NM = 1.0  # the step is used only at this pixel size
BLIND_NOISE_MULTIPLIER = 2.0  # threshold t = 2 * sqrt(sigma_px^2 + sigma_line^2)
BLIND_WINDOW_START = 32  # window = onset + 32 lines .. last line
BLIND_MIN_WINDOW = 64
BLIND_HALF_WIDTH_PX = 48  # the estimated tip covers +-48 px
BLIND_PEAK_HALF_PX = 20  # a peak is the highest point within +-20 px
BLIND_JITTER_PX = 1  # the apex may have touched +-1 px from the observed maximum
BLIND_MIN_ACTIVE_PEAKS = 10
BLIND_CHECK_DEPTHS_NM = (1.0, 2.0, 5.0)
ONSET_FIRST_LINE = 103  # no onset before line 103 (task rule)
ONSET_SMOOTH_LINES = 9


def _depth(r, radius, half_angle_deg=HALF_ANGLE_DEG):
    """Return the height of the tip surface above its apex at lateral distance ``r``."""
    angle = np.radians(half_angle_deg)
    tangent = radius * np.cos(angle)
    cap = radius - np.sqrt(radius**2 - np.minimum(r, tangent) ** 2)
    return cap + np.maximum(r - tangent, 0) / np.tan(angle)


def _reach(depth, radius, half_angle_deg=HALF_ANGLE_DEG):
    """Return the lateral distance at which the tip surface is ``depth`` above its apex."""
    angle = np.radians(half_angle_deg)
    cap = radius * (1 - np.sin(angle))
    if depth <= cap:
        return np.sqrt(depth * (2 * radius - depth))
    return radius * np.cos(angle) + (depth - cap) * np.tan(angle)


def tip_kernel(radius_nm, pixel_size_nm, half_width_px, half_angle_deg=HALF_ANGLE_DEG):
    """Return the tip kernel ``T[K, K] <= 0`` in nm, with ``K = 2 * half_width_px + 1``."""
    u = np.arange(-half_width_px, half_width_px + 1) * float(pixel_size_nm)
    depth = _depth(np.hypot(u, u[:, None]), float(radius_nm), half_angle_deg)
    return (0.0 - depth).astype(np.float32)


def erode_with_kernels(image, kernels, row_kernel):
    """Erode an image whose line ``y`` was made with ``kernels[row_kernel[y]]``.

    Parameters
    ----------
    image : array of shape (n_lines, n_columns)
        Height image in nm.
    kernels : array of shape (k, K, K)
        Tip kernels in nm, ``K`` odd.
    row_kernel : array of shape (n_lines,)
        Index of the kernel of each line.

    Returns
    -------
    numpy.ndarray
        The eroded image, float64. Kernel points below ``-relief`` can never touch the surface and
        are skipped, as in ``twin.dilate_rows``.
    """
    img = np.asarray(image, np.float64)
    ny, nx = img.shape
    stack = np.asarray(kernels, np.float64)
    h = stack.shape[1] // 2
    relief = float(np.ptp(img))
    pad = np.pad(img, h, constant_values=np.inf)
    rows = np.asarray(row_kernel)
    out = np.full((ny, nx), np.inf)
    for i in range(stack.shape[1]):
        for j in range(stack.shape[2]):
            values = stack[:, i, j]
            if np.max(values) < -relief:
                continue
            per_row = np.pad(values[rows], h, constant_values=0.0)
            np.minimum(out, pad[i : i + ny, j : j + nx] - per_row[i : i + ny, None], out=out)
    return out


def erode_per_line(image, radius_per_line, pixel_size_nm, half_angle_deg=HALF_ANGLE_DEG):
    """Estimate the surface from an image and a tip radius per line.

    Parameters
    ----------
    image : array of shape (n_lines, n_columns)
        Height image in nm; pass ``np.minimum(trace, retrace)``.
    radius_per_line : array of shape (n_lines,)
        Tip cap radius of each line in nm. NaN counts as 2 nm; a shorter array is extended with its
        last value.
    pixel_size_nm : float
        Pixel pitch in nm, the same along both axes.
    half_angle_deg : float
        Cone half-angle of the tip.

    Returns
    -------
    numpy.ndarray
        The surface estimate in nm, float32, with the shape of ``image``.
    """
    img = np.asarray(image, np.float64)
    relief = float(np.ptp(img))
    if not np.isfinite(relief) or relief <= 0:
        return img.astype(np.float32)
    radius = _round_radius(_fill_radius(radius_per_line, img.shape[0]))
    kernels, index = _radius_kernels(radius, pixel_size_nm, relief, half_angle_deg)
    return erode_with_kernels(img, kernels, index).astype(np.float32)


def _fill_radius(radius_per_line, n_lines):
    """Return one radius per line: cut or extended with its last value, NaN as nominal."""
    radius = np.asarray(radius_per_line, np.float64).reshape(-1)[:n_lines]
    if radius.size < n_lines:
        fill = radius[-1] if radius.size else NOMINAL_RADIUS_NM
        radius = np.r_[radius, np.full(n_lines - radius.size, fill)]
    return np.nan_to_num(radius, nan=NOMINAL_RADIUS_NM)


def _round_radius(radius):
    return np.maximum(np.round(radius / RADIUS_STEP_NM) * RADIUS_STEP_NM, RADIUS_STEP_NM)


def _radius_kernels(rounded_radius, pixel_size_nm, relief, half_angle_deg=HALF_ANGLE_DEG):
    """Kernels for the distinct radii and the kernel index of each line."""
    unique, index = np.unique(rounded_radius, return_inverse=True)
    reach = max(_reach(relief, r, half_angle_deg) for r in unique)
    half_width = int(np.ceil(reach / float(pixel_size_nm)))
    kernels = np.stack([tip_kernel(r, pixel_size_nm, half_width, half_angle_deg) for r in unique])
    return kernels, index


def tip_shape_enabled() -> bool:
    """Return the default of the tip-shape step: on, unless ``TIPMONITOR_TIP_SHAPE=0``."""
    return os.environ.get(TIP_SHAPE_ENV, "1").strip() not in ("0", "false", "False", "off")


def blind_debris_enabled() -> bool:
    """Return the default of the blind-tip debris step: on, unless ``TIPMONITOR_BLIND_DEBRIS=0``."""
    return os.environ.get(BLIND_DEBRIS_ENV, "1").strip() not in ("0", "false", "False", "off")


def onset_from_p(p_per_line, first_line=ONSET_FIRST_LINE, smooth=ONSET_SMOOTH_LINES) -> int:
    """Return the onset: best rise of a two-mean fit to the smoothed p, over lines >= first_line."""
    p = np.nan_to_num(np.asarray(p_per_line, float).reshape(-1), nan=0.0)
    c = np.r_[0.0, np.cumsum(p)]
    i = np.arange(p.size)
    lo, hi = np.clip(i - smooth // 2, 0, None), np.clip(i + smooth // 2 + 1, None, p.size)
    x = ((c[hi] - c[lo]) / (hi - lo))[first_line:]
    n = x.size
    if n < 24:
        return first_line
    c1, c2 = np.cumsum(x), np.cumsum(x * x)
    k = np.arange(8, n - 8)
    sse = (c2[k - 1] - c1[k - 1] ** 2 / k) + (
        (c2[-1] - c2[k - 1]) - (c1[-1] - c1[k - 1]) ** 2 / (n - k)
    )
    sse = np.where((c1[-1] - c1[k - 1]) / (n - k) > c1[k - 1] / k, sse, np.inf)
    return first_line + (int(k[np.argmin(sse)]) if np.isfinite(sse).any() else n // 2)


def noise_level(image) -> float:
    """sqrt(sigma_px^2 + sigma_line^2) in nm, from robust (MAD) estimates.

    sigma_px from the second difference along x, sigma_line from the change of line medians.
    """
    d2 = image[:, 2:] - 2 * image[:, 1:-1] + image[:, :-2]
    s_px = np.median(np.abs(d2 - np.median(d2))) / 0.6745 / np.sqrt(6)
    lm = np.diff(np.median(image, axis=1))
    s_line = np.median(np.abs(lm - np.median(lm))) / 0.6745 / np.sqrt(2)
    return float(np.hypot(s_px, s_line))


def blind_tip(
    image,
    threshold_nm,
    half_width_px=BLIND_HALF_WIDTH_PX,
    jitter_px=BLIND_JITTER_PX,
    peak_half_px=BLIND_PEAK_HALF_PX,
):
    """Blind tip estimate (outer bound) from the image peaks, with the apex as contact point.

    A peak is the highest point of its ``(2 * peak_half_px + 1)`` square window and stands at least
    ``2 * threshold_nm`` above that window's lowest point. At a peak ``x``,
    ``P(u) <= I(x + d + u) - I(x + d)``, with ``d`` the most generous apex shift within
    ``+-jitter_px``. The estimate is the minimum over peaks, plus ``threshold_nm``, capped at 0.

    Returns
    -------
    tuple
        The tip ``P`` of shape ``(2 * half_width_px + 1,) * 2`` in nm (``P <= 0``, apex 0 at the
        centre), and a dict with ``n_peaks`` and ``active_peaks`` (distinct peaks that set a
        point of ``P`` below ``-threshold_nm``).
    """
    img = np.asarray(image, np.float64)
    half = int(half_width_px)
    window = 2 * peak_half_px + 1
    peaks = (img == maximum_filter(img, size=window)) & (
        (img - minimum_filter(img, size=window)) >= 2 * threshold_nm
    )
    edge = half + jitter_px
    peaks[:edge] = peaks[-edge:] = False
    peaks[:, :edge] = peaks[:, -edge:] = False
    ys, xs = np.nonzero(peaks)
    tip = np.zeros((2 * half + 1, 2 * half + 1))
    who = np.full(tip.shape, -1)
    shifts = [
        (a, c) for a in range(-jitter_px, jitter_px + 1) for c in range(-jitter_px, jitter_px + 1)
    ]
    if ys.size:
        for du in range(-half, half + 1):
            for dv in range(-half, half + 1):
                bound = np.max(
                    [img[ys + a + du, xs + c + dv] - img[ys + a, xs + c] for a, c in shifts], axis=0
                )
                k = int(np.argmin(bound))
                tip[du + half, dv + half] = min(0.0, bound[k] + threshold_nm)
                who[du + half, dv + half] = k
    tip[half, half] = 0.0
    refined = tip < -threshold_nm
    active = int(np.unique(who[refined]).size) if refined.any() else 0
    return tip, {"n_peaks": int(ys.size), "active_peaks": active}


def apex_half_widths(kernel, pixel_size_nm, depths=BLIND_CHECK_DEPTHS_NM) -> dict:
    """Half-width in nm of ``{kernel >= -depth}`` through the apex, along x and along y."""
    k = np.asarray(kernel, float)
    h = k.shape[0] // 2
    out = {}
    for depth in depths:
        for name, line in (("x", k[h, :]), ("y", k[:, h])):
            inside = np.nan_to_num(line, nan=-np.inf) >= -depth
            r = 0
            while r + 1 <= h and inside[h + r + 1] and inside[h - r - 1]:
                r += 1
            out[f"{name}{depth:g}"] = r * float(pixel_size_nm)
    return out


def reconstruct_surface(
    image,
    radius_per_line,
    pixel_size_nm,
    p_per_line=None,
    class_probs=None,
    blind_debris: bool | None = None,
    half_angle_deg=HALF_ANGLE_DEG,
):
    """Return the surface estimate: the tip-shape step, else the blind-tip debris step, else plain.

    The tip-shape step is tried first when ``p_per_line`` and ``class_probs`` are given and
    ``TIPMONITOR_TIP_SHAPE`` is not ``0``; it applies to predicted fracture, double tip (5 nm/px and
    above) and debris when the organizers' simulator is importable. Otherwise the blind-tip debris
    step is tried, and plain radius erosion is the fallback.

    Parameters
    ----------
    image, radius_per_line, pixel_size_nm, half_angle_deg
        As in :func:`erode_per_line`.
    p_per_line : array of shape (n_lines,), optional
        The detector's damage probability of each line; gives the onset.
    class_probs : array of shape (5,), optional
        The detector's class probabilities at the last line; gives the predicted class.
    blind_debris : bool, optional
        Use the blind-tip debris step when its conditions hold. ``None`` (default) means on,
        unless the environment variable ``TIPMONITOR_BLIND_DEBRIS`` is ``0``.

    Returns
    -------
    tuple
        The surface estimate (shape of ``image``; float32, or float64 from the tip-shape step) and a
        dict that says which step was applied: ``tip_shape`` with the onset and the fitted tip, or
        ``blind_debris`` and, if it was not applied, why.
    """
    if blind_debris is None:
        blind_debris = blind_debris_enabled()
    img = np.asarray(image, np.float64)
    info = {"blind_debris": False, "reason": ""}

    def plain(reason):
        info["reason"] = reason
        return erode_per_line(img, radius_per_line, pixel_size_nm, half_angle_deg), info

    if class_probs is not None and p_per_line is not None and tip_shape_enabled():
        from tipmonitor.detectors.tipshape import fitted_kernels

        onset = onset_from_p(p_per_line)
        predicted = int(np.argmax(np.asarray(class_probs, float)))
        fitted = fitted_kernels(img, radius_per_line, pixel_size_nm, onset, predicted)
        if fitted is not None:
            kernels, rows, fit_info = fitted
            info.update(tip_shape=True, onset=onset, **fit_info)
            return erode_with_kernels(img, kernels, rows), info
    if not blind_debris:
        return plain("switched off")
    if class_probs is None or p_per_line is None:
        return plain("no class probabilities or p")
    if int(np.argmax(np.asarray(class_probs, float))) != DEBRIS_CLASS:
        return plain("not predicted debris")
    if abs(float(pixel_size_nm) - BLIND_PIXEL_SIZE_NM) > 1e-9:
        return plain(f"pixel size not {BLIND_PIXEL_SIZE_NM:g} nm/px")
    relief = float(np.ptp(img))
    if not np.isfinite(relief) or relief <= 0:
        return plain("flat image")
    ny = img.shape[0]
    onset = onset_from_p(p_per_line)
    start = onset + BLIND_WINDOW_START
    info["onset"] = onset
    if ny - start < BLIND_MIN_WINDOW:
        return plain(f"window < {BLIND_MIN_WINDOW} lines")

    window = img[start:]
    threshold = BLIND_NOISE_MULTIPLIER * noise_level(window)
    tip, peaks = blind_tip(window, threshold)
    info.update(threshold_nm=threshold, **peaks)
    if peaks["active_peaks"] < BLIND_MIN_ACTIVE_PEAKS:
        return plain(f"too few sharp features ({peaks['active_peaks']})")

    radius = _fill_radius(radius_per_line, ny)
    window_radius = _round_radius(np.median(radius[start:]))
    reach_px = int(np.ceil(_reach(relief, window_radius, half_angle_deg) / float(pixel_size_nm)))
    radius_tip = tip_kernel(window_radius, pixel_size_nm, reach_px, half_angle_deg)
    widths_blind = apex_half_widths(tip, pixel_size_nm)
    widths_radius = apex_half_widths(radius_tip, pixel_size_nm)
    sharper = [k for k in widths_blind if widths_blind[k] < widths_radius[k]]
    if sharper:
        return plain("sharper than the radius tip: " + ",".join(sharper))

    kernels, index = _radius_kernels(_round_radius(radius), pixel_size_nm, relief, half_angle_deg)
    tip = np.where(tip >= -relief, tip, -np.inf)  # deeper points can never touch the surface
    hb = tip.shape[0] // 2
    kept = np.argwhere(np.isfinite(tip))
    r = int(np.abs(kept - hb).max()) if kept.size else 0
    tip = tip[hb - r : hb + r + 1, hb - r : hb + r + 1]
    h = max(r, kernels.shape[1] // 2)

    def pad(k):
        p = h - k.shape[0] // 2
        return np.pad(np.asarray(k, np.float64), p, constant_values=-np.inf)

    stack = np.stack([pad(k) for k in kernels] + [pad(tip)])
    rows = np.asarray(index).copy()
    rows[onset:] = len(kernels)  # the blind tip from the onset on
    info["blind_debris"] = True
    return erode_with_kernels(img, stack, rows).astype(np.float32), info
