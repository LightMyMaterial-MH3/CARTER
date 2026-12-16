"""One record type for every scan, whichever format its manifest uses.

Two manifest formats are read natively:

* the organizers' release format, used by the public scans and by Volodymyr's generator: the scene
  is ``sample_category``, the source is ``sample_source`` and the image file is ``file``;
* this package's simulation format (:mod:`tipmonitor.data.simulation`): the scene is
  ``surface_kind`` and composite scenes and surface transforms are described by ``scene`` and
  ``transforms``.

Both give the same :class:`ScanRecord`. Base surfaces get the same group id in both formats, so
leakage checks work across sources. A release-format analytic scan whose image file is missing is
rebuilt from its manifest entry when its images are requested, which needs the organizers' code.

``source`` and ``scene`` serve splits and reports only. The hidden test does not reveal them, so
no model may use them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from tipmonitor.data import labels

KEPT_FIELDS = (
    "seed",
    "surface_seed",
    "tip_seed",
    "confounders",
    "line_rate_hz",
    "surface_sha256",
    "scene",
    "transforms",
)


@dataclass
class ScanRecord:
    """Labels and image location of one scan."""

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
    replay_entry: dict | None = None

    def _arrays(self) -> dict:
        if self.path.exists():
            with np.load(self.path) as z:
                return {key: z[key] for key in z.files}
        if self.replay_entry is not None:
            from tipmonitor.data.simulation import replay_release_entry

            return replay_release_entry(self.replay_entry)[0]
        raise FileNotFoundError(f"{self.path} is missing and {self.scan_id} cannot be rebuilt")

    def images(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the trace and retrace images as float32, rebuilding them if needed."""
        arrays = self._arrays()
        trace, retrace = arrays["height_trace"], arrays["height_retrace"]
        return trace.astype(np.float32), retrace.astype(np.float32)

    def true_surface(self) -> np.ndarray | None:
        """Return the true surface in nm, for scoring a reconstruction.

        Read from the image file when the generator stored it (Volodymyr's files do), otherwise
        regenerated from the surface seed for release-format analytic scans, else None.
        """
        if self.path.exists():
            with np.load(self.path) as z:
                if "true_surface" in z:
                    return z["true_surface"]
        if self.replay_entry is None:
            return None
        from simulator.surfaces import generate_surface

        entry = self.replay_entry
        surface = generate_surface(
            entry["sample_category"], seed=entry["surface_seed"], pixel_size_nm=self.pixel_nm
        )
        return np.asarray(surface)

    def change_l2(self) -> np.ndarray | None:
        """Per-line norm of the image change, stored by this package's simulations only."""
        if not self.path.exists():
            return None
        with np.load(self.path) as z:
            return z.get("d_l2")

    def line_targets(self) -> np.ndarray:
        """Per-line targets, see :func:`tipmonitor.data.labels.line_targets`."""
        max_change = self.max_change_nm
        if not np.isfinite(max_change):
            max_change = 1.0 if self.onset >= 0 else 0.0
        return labels.line_targets(self.onset, self.first_visible, max_change)

    def radius(self) -> np.ndarray:
        """Effective tip radius per line in nm, from the tip parameters."""
        if self.onset < 0:
            return np.full(labels.N_LINES, labels.NOMINAL_RADIUS_NM)
        return labels.radius_from_tip_params(self.cls, self.onset, self.tip_params)

    def stored_radius(self) -> np.ndarray:
        """Radius stored with the images when the generator saved it, else :meth:`radius`."""
        if self.path.exists():
            with np.load(self.path) as z:
                if "reff" in z:
                    return z["reff"].astype(np.float64)
        return self.radius()


def is_release_format(entry: dict) -> bool:
    """Tell the organizers' release format from this package's simulation format."""
    return "sample_category" in entry


def group_id(entry: dict) -> str:
    """Identify the base surface of a scan; transformed copies share their surface's id."""
    if is_release_format(entry):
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
    scene = entry.get("scene")
    if scene and scene.get("type") == "composite":
        return f"composite:{scene['surface_seed']}"
    if scene and scene.get("type") == "external":
        return f"{scene['source']}:{scene['image_id']}"
    return f"analytic:{entry['surface_kind']}:{entry['surface_seed']}"


def _source(entry: dict) -> str:
    if is_release_format(entry):
        return entry["sample_source"]
    scene = entry.get("scene") or {"type": "analytic"}
    if scene["type"] in ("analytic", "composite"):
        return scene["type"]
    return scene.get("source", "?")


def record_from_entry(entry: dict, images: Path, origin: str) -> ScanRecord:
    """Build a record from one manifest entry in either format."""
    release = is_release_format(entry)
    file_name = Path(entry.get("file", f"{entry['scan_id']}.npz")).with_suffix(".npz").name
    replayable = release and entry["sample_source"] == "analytic" and "confounders" in entry
    return ScanRecord(
        scan_id=entry["scan_id"],
        path=images / file_name,
        pixel_nm=float(entry["pixel_size_nm"]),
        cls=int(entry["degradation_class"]),
        onset=int(entry["onset_line"]),
        first_visible=int(entry["first_observable_line"]),
        max_change_nm=float(entry.get("max_abs_D_nm", float("nan"))),
        source=_source(entry),
        scene=entry["sample_category"] if release else entry["surface_kind"],
        group_id=group_id(entry),
        origin=origin,
        tip_params=entry.get("tip_params") or {},
        meta={key: entry[key] for key in KEPT_FIELDS if key in entry},
        replay_entry=entry if replayable else None,
    )


def read_manifest(manifest: Path, images: Path, origin: str) -> list[ScanRecord]:
    """Read every entry of a manifest file in either format."""
    entries = json.loads(manifest.read_text())
    if isinstance(entries, dict):
        entries = entries["scans"]
    return [record_from_entry(entry, images, origin) for entry in entries]


def read_public(split: str, manifests: Path, scans: Path) -> list[ScanRecord]:
    """Read the public ``train`` or ``val`` split."""
    manifest = manifests / split / f"manifest_{split}.json"
    return read_manifest(manifest, scans / split, f"public:{split}")


def read_simulated(folder: Path, name: str) -> list[ScanRecord]:
    """Read a set folder holding ``manifest.json`` and one npz per scan."""
    return read_manifest(folder / "manifest.json", folder, f"sim:{name}")
