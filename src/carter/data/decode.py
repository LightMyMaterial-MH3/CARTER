"""Decode the public train and val containers into plain npz images.

The public containers are opened with the organizers' practice key, so they decode offline. The
blind test is never decoded here: it only goes through the organizers' blind_submit.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PLACEHOLDER_ANSWER = (0.0, np.array([1.0, 0, 0, 0, 0]))


def decode_split(gated_folder: Path, out: Path) -> int:
    """Decode every container of one public split; return the number of scans."""
    from evaluation.row_container import open_rows

    entries = json.loads((gated_folder / "manifest.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        with open_rows(gated_folder / entry["file"], entry, None) as rows:
            lines, width = rows.shape
            trace = np.empty((lines, width), np.float32)
            retrace = np.empty((lines, width), np.float32)
            for _ in range(lines):
                y, trace_row, retrace_row = rows.next_line()
                trace[y], retrace[y] = trace_row, retrace_row
                rows.submit(y, PLACEHOLDER_ANSWER)
        np.savez(out / f"{entry['scan_id']}.npz", height_trace=trace, height_retrace=retrace)
    return len(entries)
