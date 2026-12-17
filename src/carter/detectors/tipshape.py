"""Fit the damaged tip's shape for the predicted class, by opening consistency.

An image made by a tip T is open with respect to T: dilating its erosion by T gives it back.
A candidate tip that is too large, or of the wrong shape, leaves a residual
``I - (I erode T) dilate T``. Following Villarrubia, the step keeps the largest tip the image
allows: among the candidates whose mean residual is small, the one whose erosion lowers the image
most.

The candidates come from the organizers' simulator (``simulator.tips``):

- debris: the ten fixed shapes of ``DEBRIS_CATALOG``, ranked by the residual of the raw window and
  of a smoothed window (smoothing lowers the noise bias of the test); the best summed rank wins.
- double tip (5 nm/px only): a second apex at every whole-pixel offset 5 to 40 nm from the apex,
  with its height dz in 0 to 3 nm.
- fracture: the detector's radius with a flat plateau of 0 to 32 nm.

The catalog and the parameter ranges are the simulator's own, so the step relies on the test tips
being simulator tips. Real debris is irregular; on real scans this step should be switched off.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

DOUBLE_TIP_CLASS = 3
FRACTURE_CLASS = 2
DEBRIS_CLASS = 4
TEST_DEPTH_NM = 8.0  # only the top of each tip is used in the consistency test
WINDOW_START = 32  # lines after the onset estimate
DEBRIS_WINDOW_LINES = 384
DOUBLE_WINDOW_LINES = {1.0: 256, 5.0: 384}
MIN_WINDOW_LINES = 64
SECOND_APEX_NM = (5.0, 40.0)
DOUBLE_TIP_MULTIPLIER = 40.0  # residual allowed, in units of the smallest residual of the grid
DOUBLE_TIP_MIN_PIXEL_NM = 5.0  # at 1 nm/px the fit gained little and took minutes; not used
FRACTURE_MULTIPLIER = 10.0
PLATEAUS_NM = tuple(float(p) for p in range(0, 33))


def erode(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Grey erosion of ``image`` by a non-flat kernel (``-inf`` outside the tip)."""
    h = kernel.shape[0] // 2
    ny, nx = image.shape
    padded = np.pad(image, h, constant_values=np.inf)
    out = np.full(image.shape, np.inf)
    for i, j in np.argwhere(np.isfinite(kernel)):
        np.minimum(out, padded[i : i + ny, j : j + nx] - kernel[i, j], out=out)
    return out


def dilate(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Grey dilation of ``image`` by the same kernel, the adjoint of :func:`erode`."""
    h = kernel.shape[0] // 2
    ny, nx = image.shape
    padded = np.pad(image, h, constant_values=-np.inf)
    out = np.full(image.shape, -np.inf)
    for i, j in np.argwhere(np.isfinite(kernel)):
        np.maximum(
            out,
            padded[2 * h - i : 2 * h - i + ny, 2 * h - j : 2 * h - j + nx] + kernel[i, j],
            out=out,
        )
    return out


def residual_and_gain(window: np.ndarray, kernel: np.ndarray) -> tuple[float, float]:
    """Mean opening residual and mean erosion depth over the window interior, in nm."""
    h = kernel.shape[0] // 2
    eroded = erode(window, kernel)
    inner = (slice(h, -h or None), slice(h, -h or None))
    res = (window - dilate(eroded, kernel))[inner]
    gain = (window - eroded)[inner]
    if res.size == 0:  # kernel wider than the window: no interior to judge it on
        return float("nan"), float("nan")
    return float(res.mean()), float(gain.mean())


def capped_kernel(state, pixel_size_nm: float, depth_nm: float = TEST_DEPTH_NM) -> np.ndarray:
    """Return the simulator's kernel of ``state``, cut to its top ``depth_nm`` and cropped."""
    from simulator import tips

    half = tips.half_width_px([state], pixel_size_nm, depth_nm)
    k = tips.tip_kernel(state, pixel_size_nm, half).astype(np.float64)
    k = np.where(k >= -depth_nm, k, -np.inf)
    keep = np.argwhere(np.isfinite(k))
    r = int(np.abs(keep - half).max())
    return k[half - r : half + r + 1, half - r : half + r + 1]


def largest_consistent(table: dict, multiplier: float):
    """Return the largest-gain candidate with residual at most ``multiplier`` times the smallest."""
    table = {c: v for c, v in table.items() if np.isfinite(v[0]) and np.isfinite(v[1])}
    floor = min(v[0] for v in table.values())
    allowed = {c: v for c, v in table.items() if v[0] <= multiplier * floor + 1e-5}
    return max(allowed, key=lambda c: allowed[c][1])


def _finite_or_inf(value: float) -> float:
    return value if np.isfinite(value) else np.inf


def debris_state(window: np.ndarray, pixel_size_nm: float):
    """Return the catalog debris tip that best explains the window, and its name."""
    from simulator import tips

    states = {
        name: tips.tip_schedule("debris_pickup", 0, n_lines=2, debris_shape_id=name)[-1]
        for name in tips.DEBRIS_CATALOG
    }
    kernels = {name: capped_kernel(st, pixel_size_nm) for name, st in states.items()}
    smooth = gaussian_filter(window, 1.0)
    # a kernel wider than the window leaves no interior to test: rank it last
    raw = {name: _finite_or_inf(residual_and_gain(window, k)[0]) for name, k in kernels.items()}
    smoothed = {
        name: _finite_or_inf(residual_and_gain(smooth, k)[0]) for name, k in kernels.items()
    }
    by_raw = sorted(states, key=raw.get)
    by_smooth = sorted(states, key=smoothed.get)
    best = min(states, key=lambda n: (by_raw.index(n) + by_smooth.index(n), raw[n]))
    return states[best], {"debris_shape": best}


def _double_state(pixel_size_nm: float, du: int, dv: int, dz: float, radius: float):
    from simulator import tips

    offset = (du * pixel_size_nm, dv * pixel_size_nm, dz)
    return tips.tip_schedule("double_tip", 0, n_lines=2, offset_nm=offset, radius_nm=radius)[-1]


def _offsets(pixel_size_nm: float):
    low, high = SECOND_APEX_NM
    reach = int(high // pixel_size_nm) + 1
    for du in range(-reach, reach + 1):
        for dv in range(-reach, reach + 1):
            if (
                low - pixel_size_nm / 2
                <= np.hypot(du, dv) * pixel_size_nm
                <= high + pixel_size_nm / 2
            ):
                yield du, dv


def _double_table(window, pixel_size_nm, offsets, dz_step, radii):
    table = {}
    for du, dv in offsets:
        for dz in np.arange(0.0, 3.0 + 1e-9, dz_step):
            for radius in radii:
                cand = (du, dv, round(float(dz), 2), radius)
                kernel = capped_kernel(_double_state(pixel_size_nm, *cand), pixel_size_nm)
                table[cand] = residual_and_gain(window, kernel)
    return table


def double_tip_state(window: np.ndarray, pixel_size_nm: float):
    """Return the double tip whose second apex best explains the window.

    At 5 nm/px and above: every offset, dz in steps of 0.1 nm, second apex radius 4 nm. Below
    5 nm/px a coarse search on a 5x subsampled window is refined at full resolution;
    :func:`fitted_kernels` does not use that branch.
    """
    if pixel_size_nm >= 5.0:
        table = _double_table(window, pixel_size_nm, _offsets(pixel_size_nm), 0.1, (4.0,))
    else:
        coarse = _double_table(window[::5, ::5], 5.0, _offsets(5.0), 0.25, (4.0,))
        du5, dv5, _, _ = largest_consistent(coarse, DOUBLE_TIP_MULTIPLIER)
        low, high = SECOND_APEX_NM
        near = [
            (5 * du5 + a, 5 * dv5 + b)
            for a in range(-3, 4)
            for b in range(-3, 4)
            if low <= np.hypot(5 * du5 + a, 5 * dv5 + b) * pixel_size_nm <= high
        ]
        table = _double_table(window, pixel_size_nm, near, 0.25, (2.0, 4.0, 6.0))
    cand = largest_consistent(table, DOUBLE_TIP_MULTIPLIER)
    return _double_state(pixel_size_nm, *cand), {"second_apex": list(cand)}


def fracture_state(window: np.ndarray, pixel_size_nm: float, radius_nm: float):
    """Return a fracture tip with the given cap radius and the best-explaining plateau."""
    from simulator import tips

    def state(plateau):
        if radius_nm <= 2.0 and plateau <= 0.0:
            return tips.TipState()
        return tips.tip_schedule(
            "abrupt_fracture", 0, n_lines=2, radius_nm=radius_nm, plateau_radius_nm=plateau
        )[-1]

    table = {
        p: residual_and_gain(window, capped_kernel(state(p), pixel_size_nm))
        for p in PLATEAUS_NM
        if p <= max(radius_nm, 20.0)
    }
    plateau = largest_consistent(table, FRACTURE_MULTIPLIER)
    return state(plateau), {"plateau_nm": plateau, "radius_nm": radius_nm}


def fitted_kernels(image, radius_per_line, pixel_size_nm, onset, predicted_class):
    """Return the kernels, the kernel index of each line and the fit info, or None.

    Kernel 0 is the simulator's intact tip, kernel 1 the fitted tip; lines from ``onset`` on use
    kernel 1. The fit window starts 32 lines after the onset (earlier if fewer than 64 lines would
    remain). None means no fit applies: another class, a double tip below 5 nm/px, too few lines
    after the onset, or the organizers' simulator is not importable.
    """
    if predicted_class not in (FRACTURE_CLASS, DOUBLE_TIP_CLASS, DEBRIS_CLASS):
        return None
    if predicted_class == DOUBLE_TIP_CLASS and float(pixel_size_nm) < DOUBLE_TIP_MIN_PIXEL_NM:
        return None
    try:
        from simulator import tips
    except ImportError:
        return None
    img = np.asarray(image, np.float64)
    ny = img.shape[0]
    start = min(onset + WINDOW_START, ny - MIN_WINDOW_LINES)
    if start <= onset:
        return None
    px = float(pixel_size_nm)
    if predicted_class == DEBRIS_CLASS:
        state, info = debris_state(img[start : start + DEBRIS_WINDOW_LINES], px)
    elif predicted_class == DOUBLE_TIP_CLASS:
        lines = DOUBLE_WINDOW_LINES[1.0 if px < 5.0 else 5.0]
        state, info = double_tip_state(img[start : start + lines], px)
    else:
        radius = float(np.clip(np.round(np.median(np.asarray(radius_per_line)[onset:])), 2.0, 44.0))
        lines = DOUBLE_WINDOW_LINES[1.0 if px < 5.0 else 5.0]
        state, info = fracture_state(img[start : start + lines], px, radius)
    relief = float(np.ptp(img))
    intact = tips.TipState()
    half = tips.half_width_px([intact, state], px, relief)
    kernels = np.stack(
        [tips.tip_kernel(intact, px, half), tips.tip_kernel(state, px, half)]
    ).astype(np.float64)
    rows = np.zeros(ny, int)
    rows[onset:] = 1
    return kernels, rows, info
