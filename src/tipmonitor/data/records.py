"""One record type for public and simulated scans, with lazy loading of the images.

A simulated set is a folder with ``manifest.json`` (one label per scan) and ``<scan_id>.npz``
(``height_trace`` and ``height_retrace`` in nm). Public scans come from the organizers' manifest
and the decoded npz files.

``source`` and ``scene`` serve splits and reports only. The hidden test does not reveal them, so
no model may use them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from tipmonitor.data import labels


@dataclass
class ScanRecord:
    """Labels and file location of one scan."""

    scan_id: str
    path: Path
    pixel_nm: float
    cls: int
    onset: int
    first_visible: int
    max_change_nm: float
    source: str
    scene: str
    group_id: str
    origin: str
    tip_params: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def images(self) -> tuple[np.ndarray, np.ndarray]:
        """Load the trace and retrace images as float32."""
        with np.load(self.path) as z:
            return z["height_trace"].astype(np.float32), z["height_retrace"].astype(np.float32)

    def change_l2(self) -> np.ndarray | None:
        """Per-line norm of the image change, stored for simulated scans only."""
        with np.load(self.path) as z:
            return z.get("d_l2")

    def line_targets(self) -> np.ndarray:
        """Per-line targets, see :func:`tipmonitor.data.labels.line_targets`."""
        max_change = self.max_change_nm
        if not np.isfinite(max_change):
            max_change = 1.0 if self.onset >= 0 else 0.0
        return labels.line_targets(self.onset, self.first_visible, max_change)

    def radius(self) -> np.ndarray:
        """Effective tip radius per line in nm."""
        if self.onset < 0:
            return np.full(labels.N_LINES, labels.NOMINAL_RADIUS_NM)
        return labels.radius_from_tip_params(self.cls, self.onset, self.tip_params)

    def stored_radius(self) -> np.ndarray:
        """Radius stored with the images when the generator saved it, else :meth:`radius`."""
        with np.load(self.path) as z:
            if "reff" in z:
                return z["reff"].astype(np.float64)
        return self.radius()


def _public_group(entry: dict) -> str:
    source = entry["sample_source"]
    details = entry.get("source_details") or {}
    if source == "analytic":
        return f"analytic:{entry['sample_category']}:{entry['surface_seed']}"
    if source == "SimuScan":
        return f"SimuScan:{details.get('image_sha256', entry['surface_sha256'])}"
    if source == "afMLevel":
        upstream = details.get("upstream_id", entry["surface_sha256"])
        return f"afMLevel:{details.get('upstream_split', '?')}:{upstream}"
    return f"{source}:{entry['surface_sha256']}"


def read_public(split: str, manifests: Path, scans: Path) -> list[ScanRecord]:
    """Read the public ``train`` or ``val`` split."""
    entries = json.loads((manifests / split / f"manifest_{split}.json").read_text())
    kept = ("seed", "surface_seed", "tip_seed", "confounders", "line_rate_hz", "surface_sha256")
    return [
        ScanRecord(
            scan_id=e["scan_id"],
            path=scans / split / f"{e['scan_id']}.npz",
            pixel_nm=float(e["pixel_size_nm"]),
            cls=int(e["degradation_class"]),
            onset=int(e["onset_line"]),
            first_visible=int(e["first_observable_line"]),
            max_change_nm=float(e.get("max_abs_D_nm", float("nan"))),
            source=e["sample_source"],
            scene=e["sample_category"],
            group_id=_public_group(e),
            origin=f"public:{split}",
            tip_params=e.get("tip_params") or {},
            meta={key: e[key] for key in kept if key in e},
        )
        for e in entries
    ]


def _simulated_group(entry: dict) -> str:
    scene = entry.get("scene")
    if scene and scene.get("type") == "composite":
        return f"composite:{scene['surface_seed']}"
    if scene and scene.get("type") == "external":
        return f"{scene['source']}:{scene['image_id']}"
    return f"analytic:{entry['surface_kind']}:{entry['surface_seed']}"


def _simulated_source(entry: dict) -> str:
    scene = entry.get("scene") or {"type": "analytic"}
    if scene["type"] in ("analytic", "composite"):
        return scene["type"]
    return scene.get("source", "?")


def read_simulated(folder: Path, name: str) -> list[ScanRecord]:
    """Read a simulated set written by :mod:`tipmonitor.data.simulation`."""
    entries = json.loads((folder / "manifest.json").read_text())
    kept = (
        "seed",
        "surface_seed",
        "tip_seed",
        "confounders",
        "line_rate_hz",
        "scene",
        "transforms",
    )
    return [
        ScanRecord(
            scan_id=e["scan_id"],
            path=folder / f"{e['scan_id']}.npz",
            pixel_nm=float(e["pixel_size_nm"]),
            cls=int(e["degradation_class"]),
            onset=int(e["onset_line"]),
            first_visible=int(e["first_observable_line"]),
            max_change_nm=float(e.get("max_abs_D_nm", float("nan"))),
            source=_simulated_source(e),
            scene=e["surface_kind"],
            group_id=_simulated_group(e),
            origin=f"sim:{name}",
            tip_params=e.get("tip_params") or {},
            meta={key: e[key] for key in kept if key in e},
        )
        for e in entries
    ]
