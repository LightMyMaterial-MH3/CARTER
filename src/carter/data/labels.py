"""Training targets derived from a scan's labels.

A line gets target 0 while the tip is intact, 1 once the tip change is visible in the image, and
IGNORE in between (the tip has changed but nothing shows yet), so no gradient pushes the model to
guess. A change counts as visible when it alters some pixel of the ideal image by more than 0.3 nm.
"""

from __future__ import annotations

import numpy as np

N_LINES = 1024
NOMINAL_RADIUS_NM = 2.0
IGNORE = -1
BLUNTING, FRACTURE = 1, 2


def line_targets(onset: int, first_visible: int, max_change_nm: float, n: int = N_LINES):
    """Return int8 targets per line.

    Parameters
    ----------
    onset : int
        First line imaged by the changed tip, or -1 for a clean scan.
    first_visible : int
        First line where the change is visible, or -1 if it never is.
    max_change_nm : float
        Largest change of the ideal image. A change that never prints at all makes the scan
        effectively clean; a faint one is ignored after the onset.
    """
    targets = np.zeros(n, np.int8)
    if onset < 0:
        return targets
    if first_visible < 0:
        if max_change_nm > 0:
            targets[onset:] = IGNORE
        return targets
    if first_visible < onset:
        raise ValueError(f"first visible line {first_visible} precedes onset {onset}")
    targets[onset:first_visible] = IGNORE
    targets[first_visible:] = 1
    return targets


def line_weights(targets, change_l2, sigma: float, snr_clip: float = 10.0, floor: float = 0.1):
    """Return float32 loss weights per line.

    Negative lines weigh 1 and ignored lines 0. A positive line weighs its signal to noise ratio
    divided by ``snr_clip``, clipped to [floor, 1], so faint changes count less. Without the
    change norm ``change_l2`` (public scans) positives weigh 1.
    """
    weights = np.ones(targets.shape, np.float32)
    weights[targets == IGNORE] = 0.0
    positive = targets == 1
    if change_l2 is not None and positive.any():
        snr = np.asarray(change_l2, np.float64) / (np.sqrt(2.0) * max(float(sigma), 1e-6))
        weights[positive] = np.clip(snr[positive] / snr_clip, floor, 1.0)
    return weights


def radius_from_tip_params(cls: int, onset: int, tip_params: dict, n: int = N_LINES):
    """Return the effective tip radius per line (nm) from the simulator's tip parameters.

    Blunting ramps the radius up from the line after the onset; a fracture jumps to the larger of
    the new radius and the plateau radius. Other classes keep the nominal radius.
    """
    radius = np.full(n, NOMINAL_RADIUS_NM, np.float64)
    if cls == BLUNTING:
        y = np.arange(n)
        after = y > onset
        ramp = NOMINAL_RADIUS_NM + tip_params["rate_nm_per_line"] * (y[after] - onset)
        radius[after] = np.minimum(ramp, tip_params["max_radius_nm"])
    elif cls == FRACTURE:
        new_radius = tip_params.get("radius_nm") or NOMINAL_RADIUS_NM
        radius[onset:] = max(new_radius, tip_params.get("plateau_radius_nm", 0.0))
    return radius


def radius_from_schedule(schedule) -> np.ndarray:
    """Return the effective tip radius per line from the simulator's tip states."""
    return np.array([max(s.radius_nm, s.plateau_radius_nm) for s in schedule], np.float64)


def token_targets(cls: int, onset: int, first_visible: int, radius, lines_per_token: int = 4):
    """Targets for the classifier's tokens of ``lines_per_token`` lines.

    Returns
    -------
    damage : ndarray
        Fraction of visibly damaged lines in each token.
    mask : ndarray
        1 where every line of the token has a defined damage target.
    log_radius : ndarray
        Mean log of radius / 2 nm in each token.
    """
    n = len(radius)
    y = np.arange(n)
    damage = np.zeros(n, np.float32)
    mask = np.ones(n, np.float32)
    if cls > 0:
        mask[y >= onset] = 0.0
        if first_visible >= 0:
            damage[y >= first_visible] = 1.0
            mask[y >= first_visible] = 1.0
    tokens = n // lines_per_token
    damage = damage.reshape(tokens, lines_per_token).mean(1)
    mask = (mask.reshape(tokens, lines_per_token).min(1) > 0).astype(np.float32)
    log_radius = np.log(np.asarray(radius, np.float64) / NOMINAL_RADIUS_NM).astype(np.float32)
    return damage, mask, log_radius.reshape(tokens, lines_per_token).mean(1)
