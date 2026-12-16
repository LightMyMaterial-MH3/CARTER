"""Pieces shared by both training loops."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch


def warmup_cosine(optimizer, warmup_steps: int, total_steps: int):
    """Linear warmup, then cosine decay to zero at ``total_steps``."""

    def factor(step: int) -> float:
        warm = min(1.0, (step + 1) / max(1, warmup_steps))
        progress = min(step, total_steps) / max(1, total_steps)
        return warm * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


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
