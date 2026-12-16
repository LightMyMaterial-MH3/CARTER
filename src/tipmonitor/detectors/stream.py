"""Streaming detector in the organizers' harness interface.

The harness creates one detector per scan with ``StreamDetector(scan_info)``, calls
``step(y, trace_row, retrace_row)`` for every line in order, and ``finalize()`` at the end.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from tipmonitor.config import SubmissionConfig
from tipmonitor.data.preprocess import LinePreprocessor
from tipmonitor.models.stream import FIRST_POSSIBLE_ONSET, StreamModel, StreamRunner

PREPROCESS_WARMUP = 32


@lru_cache(maxsize=4)
def load_stream_models(paths: tuple[Path, ...]) -> tuple[StreamModel, ...]:
    """Load the checkpoints once per process."""
    return tuple(StreamModel.from_checkpoint(path) for path in paths)


class StreamDetector:
    """Line by line damage probability from one stream model or the mean logit of several.

    Before line 103 the probability is 0, since the task guarantees no earlier onset. The class
    probabilities give 1 - p to clean and share p among the damage classes by the class head.
    """

    def __init__(self, scan_info: dict, config: SubmissionConfig | None = None):
        torch.set_num_threads(1)
        config = config or SubmissionConfig.load()
        pixel_size = float(scan_info.get("pixel_size_nm", 1.0) or 1.0)
        models = load_stream_models(config.stream_checkpoints)
        self.runners = [StreamRunner(model, pixel_size) for model in models]
        self.preprocessor = LinePreprocessor(PREPROCESS_WARMUP)
        self.log_radius: list[float] = []

    def step(self, y: int, trace_row, retrace_row):
        """Process line ``y`` and return the damage probability and five class probabilities."""
        if retrace_row is None:
            retrace_row = trace_row
        line = self.preprocessor.step(trace_row, retrace_row)
        offsets = (line["off_trace"], line["off_retrace"])
        outputs = [
            runner.step(line["trace"], line["retrace"], offsets, line["sigma"])
            for runner in self.runners
        ]
        logit = float(np.mean([out["logit"] for out in outputs]))
        class_logits = np.mean([out["cls"] for out in outputs], axis=0)
        self.log_radius.append(float(np.mean([out["rlog"] for out in outputs])))

        p_damage = 0.0 if y < FIRST_POSSIBLE_ONSET else float(1.0 / (1.0 + np.exp(-logit)))
        weights = np.exp(class_logits - class_logits.max())
        class_probs = np.concatenate([[1.0 - p_damage], p_damage * weights / weights.sum()])
        return p_damage, class_probs

    def finalize(self) -> dict:
        """Return the tip radius per line from the radius head."""
        radius = 2.0 * np.exp(np.asarray(self.log_radius))
        return {"tip_radius_per_line": radius.astype(np.float32)}
