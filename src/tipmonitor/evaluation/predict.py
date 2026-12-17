"""Batch predictions of the submitted system, one npz per scan.

Whole scans go through the models at once, which is much faster than streaming them through the
detector. The stream model's whole-scan path equals its line by line path up to float rounding
(about 1e-5), so the official threshold must still come from the detector itself when it matters
to the last digit.
"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader

from tipmonitor.data.datasets import FIRST_POSSIBLE_ONSET, ClassifierScans
from tipmonitor.data.records import ScanRecord
from tipmonitor.evaluation.storage import prediction_path, prepare_output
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
    prepare_output(out)
    paths = [prediction_path(out, r) for r in records]
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate scan ID within the same origin")
    todo = [r for r, path in zip(records, paths, strict=True) if not path.exists()]
    if not todo:
        return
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
            target = prediction_path(out, todo[index])
            target.parent.mkdir(parents=True, exist_ok=True)
            # A stopped worker must never leave a partial file that resume treats as complete.
            with TemporaryDirectory(dir=target.parent) as tmp:
                partial = Path(tmp) / target.name
                np.savez(
                    partial,
                    p_deg=p_damage[j].cpu().numpy(),
                    cls_logits=class_logits[j].cpu().numpy(),
                    tok_rlog=log_radius[j].cpu().numpy(),
                )
                partial.replace(target)
