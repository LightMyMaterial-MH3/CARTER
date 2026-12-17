"""The submitted detector: a streaming alarm plus a whole-scan diagnosis at the last line.

Harness entry point: ``carter.detectors.monitor:CarterDetector``.

Until the last line, the damage probability and class probabilities are those of
:class:`~carter.detectors.stream.StreamDetector`. When the last line arrives every line has been
received, so the classifier reads the whole scan and replaces the class probabilities. The damage
probability is never changed, so the alarm time is the stream's.
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from carter.config import SubmissionConfig
from carter.data.preprocess import preprocess_scan
from carter.detectors.levelling import level_scan
from carter.detectors.stream import PREPROCESS_WARMUP, StreamDetector
from carter.detectors.surface import reconstruct_surface
from carter.models.classifier import LINES_PER_TOKEN, ScanClassifier

DEFAULT_LINES = 1024


@lru_cache(maxsize=4)
def load_classifiers(paths: tuple[Path, ...]) -> tuple[ScanClassifier, ...]:
    """Load the checkpoints once per process."""
    return tuple(ScanClassifier.from_checkpoint(path) for path in paths)


def classify_scan(classifiers, trace, retrace, pixel_size: float) -> dict:
    """Preprocess a whole scan and return the mean outputs of the classifiers as numpy arrays."""
    scan = preprocess_scan(
        np.asarray(trace, np.float32), np.asarray(retrace, np.float32), PREPROCESS_WARMUP
    )

    def batch_of_one(value):
        return torch.as_tensor(np.asarray(value, np.float32))[None]

    offsets = np.stack([scan["off_trace"], scan["off_retrace"]], 1)
    inputs = (
        batch_of_one(scan["trace"]),
        batch_of_one(scan["retrace"]),
        torch.tensor([float(pixel_size)]),
        batch_of_one(offsets),
        batch_of_one(scan["sigma"]),
    )
    with torch.no_grad():
        outputs = [model(*inputs) for model in classifiers]
    return {
        key: torch.stack([out[key][0] for out in outputs]).mean(0).numpy() for key in outputs[0]
    }


def softmax(logits) -> np.ndarray:
    """Softmax in float64."""
    z = np.asarray(logits, float)
    e = np.exp(z - z.max())
    return e / e.sum()


class CarterDetector:
    """Streaming alarm with an end-of-frame diagnosis of the damage class and tip radius."""

    def __init__(self, scan_info: dict, config: SubmissionConfig | None = None):
        config = config or SubmissionConfig.load()
        self.stream = StreamDetector(scan_info, config)
        self.classifiers = load_classifiers(config.classifier_checkpoints)
        self.pixel_size = float(scan_info.get("pixel_size_nm", 1.0) or 1.0)
        n_lines = scan_info.get("n_lines")
        valid = isinstance(n_lines, int | float | np.integer) and np.isfinite(n_lines)
        self.n_lines = int(n_lines) if valid else DEFAULT_LINES
        self.trace_rows: list[np.ndarray] = []
        self.retrace_rows: list[np.ndarray] = []
        self.diagnosis: dict | None = None
        # Kept for the surface in finalize() only; step() returns them unchanged.
        self.p_rows: list[float] = []
        self.last_class_probs: np.ndarray | None = None
        self.surface_info: dict | None = None

    def step(self, y: int, trace_row, retrace_row):
        """Process line ``y`` and return the damage probability and five class probabilities."""
        if retrace_row is None:
            retrace_row = trace_row
        p_damage, class_probs = self.stream.step(y, trace_row, retrace_row)
        p_damage = float(p_damage)
        self.trace_rows.append(np.asarray(trace_row, np.float32))
        self.retrace_rows.append(np.asarray(retrace_row, np.float32))
        if y >= self.n_lines - 1:
            class_probs = self._diagnose(p_damage, class_probs)
        self.p_rows.append(p_damage)
        self.last_class_probs = np.array(class_probs, dtype=float, copy=True)
        return p_damage, class_probs

    def _diagnose(self, p_damage: float, stream_probs: np.ndarray) -> np.ndarray:
        try:
            self.diagnosis = classify_scan(
                self.classifiers,
                np.stack(self.trace_rows),
                np.stack(self.retrace_rows),
                self.pixel_size,
            )
        except Exception as error:  # A failed diagnosis must not lose the stream's answer.
            print(
                f"CarterDetector: classifier failed, stream classes kept: {error!r}",
                file=sys.stderr,
            )
            return stream_probs
        probs = softmax(self.diagnosis["cls"])
        damage_share = probs[1:] / probs[1:].sum()
        class_probs = np.concatenate([[1.0 - p_damage], p_damage * damage_share])
        return class_probs / class_probs.sum()

    def finalize(self) -> dict:
        """Return the tip radius per line and the surface, once the whole scan was seen.

        The radius comes from the classifier. The surface is the levelled min(trace, retrace)
        (:func:`carter.detectors.levelling.level_scan`) eroded line by line with the tip of that
        radius. From the onset found in p, a scan predicted fracture, double tip (5 nm/px) or debris
        uses instead the simulator tip that fits the image (off with ``CARTER_TIP_SHAPE=0``);
        failing that, a scan predicted debris at 1 nm/px uses a blind tip estimated from the image
        when that estimate is valid (off with ``CARTER_BLIND_DEBRIS=0``). See
        :func:`carter.detectors.surface.reconstruct_surface`.
        """
        outputs = self.stream.finalize()
        if self.diagnosis is not None:
            log_radius = np.repeat(np.asarray(self.diagnosis["tok_rlog"], float), LINES_PER_TOKEN)
            radius = 2.0 * np.exp(log_radius)[: self.n_lines]
            outputs["tip_radius_per_line"] = radius.astype(np.float32)
        radius = outputs.get("tip_radius_per_line")
        if radius is not None and self.trace_rows:
            try:
                image = level_scan(np.stack(self.trace_rows), np.stack(self.retrace_rows))
                outputs["surface"], self.surface_info = reconstruct_surface(
                    image, radius, self.pixel_size, self.p_rows, self.last_class_probs
                )
            except Exception as error:  # A failed surface must not lose the radius.
                print(
                    f"CarterDetector: surface failed, default surface: {error!r}", file=sys.stderr
                )
        return outputs
