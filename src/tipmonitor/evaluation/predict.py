"""Batch predictions of the submitted system, one npz per scan.

Whole scans go through the models at once, which is much faster than streaming them through the
detector. The stream model's whole-scan path equals its line by line path up to float rounding
(about 1e-5), so the official threshold must still come from the detector itself when it matters
to the last digit.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from tipmonitor.data.datasets import FIRST_POSSIBLE_ONSET, ClassifierScans
from tipmonitor.data.records import ScanRecord
from tipmonitor.models.classifier import ScanClassifier
from tipmonitor.models.stream import StreamModel


@torch.no_grad()
def predict_scans(
    records: list[ScanRecord],
    stream_models: list[StreamModel],
    classifiers: list[ScanClassifier],
    out: Path,
    workers: int = 4,
) -> None:
    """Write ``p_deg``, ``cls_logits`` and ``tok_rlog`` for every scan not yet predicted.

    ``p_deg`` is the damage probability per line from the mean stream logit, ``cls_logits`` the
    mean classifier logits and ``tok_rlog`` the mean log of radius / 2 nm per four-line token.
    """
    out.mkdir(parents=True, exist_ok=True)
    todo = [r for r in records if not (out / f"{r.scan_id}.npz").exists()]
    loader = DataLoader(ClassifierScans(todo), batch_size=4, num_workers=workers)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stream_models = [m.to(device) for m in stream_models]
    classifiers = [m.to(device) for m in classifiers]

    for batch in loader:
        inputs = [
            batch[key].to(device) for key in ("trace", "retrace", "pixel_size", "offsets", "sigma")
        ]
        logits = torch.stack([m(*inputs)["logit"] for m in stream_models]).mean(0)
        p_damage = torch.sigmoid(logits)
        p_damage[:, :FIRST_POSSIBLE_ONSET] = 0
        outputs = [m(*inputs) for m in classifiers]
        class_logits = torch.stack([o["cls"] for o in outputs]).mean(0)
        log_radius = torch.stack([o["tok_rlog"] for o in outputs]).mean(0)
        for j, index in enumerate(batch["index"].tolist()):
            np.savez(
                out / f"{todo[index].scan_id}.npz",
                p_deg=p_damage[j].cpu().numpy(),
                cls_logits=class_logits[j].cpu().numpy(),
                tok_rlog=log_radius[j].cpu().numpy(),
            )
