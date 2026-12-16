"""Surface reconstruction: erode the image line by line with the tip of each line.

The tip of line ``y`` is the organizers' simulator tip, a cone with a spherical cap (half-angle
15 degrees, one apex, no plateau), whose cap radius is the detector's radius for that line.
Erosion is the exact adjoint of the simulator's imaging (``simulator/twin.py``, ``dilate_rows``),
where image line ``y`` is made with the tip of line ``y``::

    S_hat(y, x) = min over (u, v) of  I(y + u, x + v) - K_{y+u}[u + h, v + h]

The kernel and reach formulas copy ``simulator/tips.py`` (``_depth``, ``_reach``, ``tip_kernel``),
so the kernels are identical to ``simulator.tips.tip_kernel`` and this module needs only numpy.
Radii are rounded to 0.1 nm, so a scan needs only a few dozen distinct kernels.
"""

from __future__ import annotations

import numpy as np

HALF_ANGLE_DEG = 15.0
RADIUS_STEP_NM = 0.1
NOMINAL_RADIUS_NM = 2.0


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
    ny = img.shape[0]
    radius = np.asarray(radius_per_line, np.float64).reshape(-1)[:ny]
    if radius.size < ny:
        fill = radius[-1] if radius.size else NOMINAL_RADIUS_NM
        radius = np.r_[radius, np.full(ny - radius.size, fill)]
    radius = np.nan_to_num(radius, nan=NOMINAL_RADIUS_NM)
    radius = np.maximum(np.round(radius / RADIUS_STEP_NM) * RADIUS_STEP_NM, RADIUS_STEP_NM)
    relief = float(np.ptp(img))
    if not np.isfinite(relief) or relief <= 0:
        return img.astype(np.float32)
    unique, index = np.unique(radius, return_inverse=True)
    reach = max(_reach(relief, r, half_angle_deg) for r in unique)
    half_width = int(np.ceil(reach / float(pixel_size_nm)))
    kernels = np.stack([tip_kernel(r, pixel_size_nm, half_width, half_angle_deg) for r in unique])
    return erode_with_kernels(img, kernels, index).astype(np.float32)
