"""Training loss of the stream model."""

from __future__ import annotations

import torch
import torch.nn.functional as F

EARLY_BOOST = 2.0
EARLY_LINES = 32.0


def stream_loss(outputs, batch, silent_max=0.5, radius=0.2, damage_class=0.2):
    """Per-line training loss of the stream model.

    The loss has four terms:

    * Balanced binary cross-entropy on lines with a known target. Positive lines weigh more just
      after the change becomes visible, since an early alarm is what the task rewards.
    * The softplus of the highest logit among lines that must stay silent, per scan. The official
      threshold is set from exactly this peak on clean scans.
    * Squared error of the log tip radius where the radius is known.
    * Cross-entropy of the damage class on visibly damaged lines.

    Returns the total and a dict of the terms.
    """
    logit = outputs["logit"]
    damaged, known = batch["damaged"], batch["known"]
    early = 1 + EARLY_BOOST * torch.exp(-batch["since_visible"] / EARLY_LINES)
    w_positive = early * damaged * known * batch["weight"]
    w_negative = (1 - damaged) * known
    bce = F.binary_cross_entropy_with_logits(logit, damaged, reduction="none")
    positive = (bce * w_positive).sum() / w_positive.sum().clamp(min=1)
    negative = (bce * w_negative).sum() / w_negative.sum().clamp(min=1)

    silent = batch["silent"] > 0
    has_silent = silent.any(1)
    if has_silent.any():
        peaks = logit.masked_fill(~silent, float("-inf")).amax(1)[has_silent]
        peak_term = F.softplus(peaks).mean()
    else:
        peak_term = logit.sum() * 0

    radius_known = batch["radius_known"]
    squared = (outputs["rlog"] - batch["log_radius"]) ** 2
    radius_term = (squared * radius_known).sum() / radius_known.sum().clamp(min=1)

    line_cls = batch["line_cls"]
    if (line_cls >= 0).any():
        class_logits = outputs["cls"].reshape(-1, 4)
        class_term = F.cross_entropy(class_logits, line_cls.reshape(-1), ignore_index=-1)
    else:
        class_term = logit.sum() * 0

    total = (
        positive
        + negative
        + silent_max * peak_term
        + radius * radius_term
        + damage_class * class_term
    )
    terms = {
        "positive": positive.item(),
        "negative": negative.item(),
        "peak": peak_term.item(),
        "radius": radius_term.item(),
        "class": class_term.item(),
    }
    return total, terms
