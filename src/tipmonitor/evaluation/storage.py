"""Batch prediction storage. Scan IDs are local to the originating manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import quote

from tipmonitor.config import SubmissionConfig
from tipmonitor.data.records import ScanRecord


def prediction_path(folder: Path, record: ScanRecord) -> Path:
    """Resolve a prediction, including older flat archives and harness outputs."""
    root = folder / "by_origin"
    if root.is_dir():
        # Public calibration and reporting subsets share the same underlying split.
        folder = root / quote(record.origin, safe="")
    return folder / f"{record.scan_id}.npz"


def prepare_output(folder: Path) -> None:
    """Keep legacy archives readable without mixing them with new predictions."""
    if any(folder.glob("*.npz")):
        raise ValueError(f"{folder} has legacy flat predictions. Use a fresh --out directory.")
    (folder / "by_origin").mkdir(parents=True, exist_ok=True)


def _digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def bind_checkpoints(folder: Path, config: SubmissionConfig) -> None:
    """Allow a CLI run to resume only with the same weights in the same order."""
    hashes = {
        "stream": [_digest(p) for p in config.stream_checkpoints],
        "classifier": [_digest(p) for p in config.classifier_checkpoints],
    }
    prepare_output(folder)
    marker = folder / "checkpoints.json"
    if marker.exists():
        if json.loads(marker.read_text()) != hashes:
            raise ValueError(f"{folder} uses different checkpoints. Use a fresh --out directory.")
    elif any((folder / "by_origin").glob("*/*.npz")):
        raise ValueError(f"{folder} contains unverified predictions. Use a fresh --out directory.")
    else:
        with marker.open("x") as f:
            json.dump(hashes, f, indent=2)
