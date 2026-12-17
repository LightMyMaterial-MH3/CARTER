"""Pieces shared by both training loops."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from carter.config import DataConfig
from carter.data.sets import training_records


def warmup_cosine(optimizer, warmup_steps: int, total_steps: int):
    """Linear warmup, then cosine decay to zero at ``total_steps``."""

    def factor(step: int) -> float:
        warm = min(1.0, (step + 1) / max(1, warmup_steps))
        progress = min(step, total_steps) / max(1, total_steps)
        return warm * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def mix_weights(group_sizes: list[int], shares: list[float]) -> list[float]:
    """Return the sampling weight of every record when each group gets a fixed share of the draws.

    The records of a group split its share evenly, so a group's size does not change how often
    it is drawn.
    """
    weights = []
    for size, share in zip(group_sizes, shares, strict=True):
        if size == 0:
            raise ValueError("a mix group has no fit records")
        weights += [share / size] * size
    return weights


def training_data(data_config: DataConfig, settings: dict):
    """Fit and hold-out records, and per-record sampling weights when the draws are weighted.

    Two ways to weight the draws:

    * ``mix`` maps a group name to ``{"sets": [...], "share": s}``: a group's scans together get
      share ``s`` of the draws, split evenly between them.
    * ``weights`` maps a set name to the sampling weight of each of its scans, so a set's share is
      its weight times its number of fit scans.

    With neither, the weights are None and the records of ``sets`` are drawn uniformly. ``limit``
    keeps the first records of each group or set, for a quick check of the training code.
    """
    fraction = settings["holdout_fraction"]
    limit = settings.get("limit")
    if settings.get("weights"):
        fit, holdout, weights = [], [], []
        for name, weight in settings["weights"].items():
            set_fit, set_holdout = training_records(data_config, [name], fraction)
            if limit:
                set_fit, set_holdout = set_fit[:limit], set_holdout[:limit]
            fit += set_fit
            holdout += set_holdout
            weights += [float(weight)] * len(set_fit)
        return fit, holdout, weights
    if not settings.get("mix"):
        fit, holdout = training_records(data_config, settings["sets"], fraction)
        if limit:
            fit, holdout = fit[:limit], holdout[:limit]
        return fit, holdout, None
    fit, holdout, sizes, shares = [], [], [], []
    for group in settings["mix"].values():
        group_fit, group_holdout = training_records(data_config, group["sets"], fraction)
        if limit:
            group_fit, group_holdout = group_fit[:limit], group_holdout[:limit]
        fit += group_fit
        holdout += group_holdout
        sizes.append(len(group_fit))
        shares.append(group["share"])
    return fit, holdout, mix_weights(sizes, shares)


def seed_everything(seed: int) -> None:
    """Seed torch and numpy."""
    torch.manual_seed(seed)
    np.random.seed(seed)


def to_device(batch: dict, device) -> dict:
    """Move the tensors of a batch to ``device``."""
    return {
        k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()
    }


class JsonLog:
    """Append one JSON object per line to a log file and echo it."""

    def __init__(self, path: Path):
        self.file = open(path, "a")  # noqa: SIM115 (kept open for the whole run)

    def write(self, record: dict) -> None:
        """Log one record."""
        line = json.dumps(record)
        self.file.write(line + "\n")
        self.file.flush()
        print(line, flush=True)
