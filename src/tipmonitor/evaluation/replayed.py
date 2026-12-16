"""Evaluate on scans described by an organizer-format manifest, without storing their images.

Scans are rebuilt from their manifest entries in small batches, predicted, and deleted, so a large
external set can be evaluated with little disk space. The labels of the evaluated subset are kept
as an ordinary set folder (``manifest.json``) for scoring.
"""

from __future__ import annotations

import json
import multiprocessing
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from tipmonitor.data.records import read_simulated
from tipmonitor.data.simulation import replay_release_entry
from tipmonitor.evaluation.predict import predict_scans


def balanced_subset(entries: list[dict], per_cell: int) -> list[dict]:
    """Keep the first ``per_cell`` scans of every class x pixel size x scene cell."""
    cells = defaultdict(list)
    for entry in sorted(entries, key=lambda e: e["scan_id"]):
        key = (entry["degradation_class"], entry["pixel_size_nm"], entry["sample_category"])
        if len(cells[key]) < per_cell:
            cells[key].append(entry)
    return [entry for key in sorted(cells) for entry in cells[key]]


def _replay(job) -> dict:
    entry, folder = job
    arrays, label = replay_release_entry(entry)
    np.savez(Path(folder) / f"{entry['scan_id']}.npz", **arrays)
    return label


def replay_and_predict(
    entries: list[dict],
    name: str,
    out: Path,
    predictions: Path,
    stream_models,
    classifiers,
    batch: int = 48,
    workers: int = 8,
) -> int:
    """Rebuild, predict and delete ``entries`` batch by batch; return the number of scans.

    ``out`` receives the labels of every scan as ``manifest.json``; ``predictions`` receives one
    prediction file per scan, as written by :func:`predict_scans`.
    """
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    context = multiprocessing.get_context("fork")
    labels = []
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        for start in range(0, len(entries), batch):
            chunk = entries[start : start + batch]
            todo = [e for e in chunk if not (predictions / f"{e['scan_id']}.npz").exists()]
            chunk_labels = list(pool.map(_replay, [(e, str(images)) for e in todo]))
            if chunk_labels:
                (images / "manifest.json").write_text(json.dumps(chunk_labels))
                records = read_simulated(images, name)
                predict_scans(records, stream_models, classifiers, predictions, workers=0)
            for file in images.glob("*.npz"):
                file.unlink()
            labels += [dict(e, surface_kind=e["sample_category"]) for e in chunk]
            print(f"{name}: {min(start + batch, len(entries))} / {len(entries)} scans", flush=True)
    shutil.rmtree(images)
    (out / "manifest.json").write_text(json.dumps(labels))
    return len(labels)
