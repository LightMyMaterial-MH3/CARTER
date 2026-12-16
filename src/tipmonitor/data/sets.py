"""Named scan sets, their roles, the hold-out split and the leakage audit.

Every set in configs/data.yaml has a role. Only sets with role ``train`` may be fitted, and the
40 public clean scans never are: they set the official threshold.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass

from tipmonitor.config import DataConfig
from tipmonitor.data.records import ScanRecord, read_public, read_simulated

TRAIN = "train"
EXTERNAL_SOURCES = ("afMLevel", "SimuScan", "AFMDB")


@dataclass
class ScanSet:
    """A named list of scans with its role."""

    name: str
    role: str
    records: list[ScanRecord]


def read_set(config: DataConfig, name: str) -> ScanSet:
    """Read one set from the data configuration, applying its class filter."""
    entry = config.raw["sets"][name]
    path = str(entry["path"])
    if path.startswith("public:"):
        split = path.split(":", 1)[1]
        records = read_public(split, config.path("public_manifests"), config.path("public_scans"))
    else:
        records = read_simulated(config.root / path, name)
    selection = entry.get("filter", {})
    if "cls" in selection:
        records = [r for r in records if r.cls in selection["cls"]]
    if "not_cls" in selection:
        records = [r for r in records if r.cls not in selection["not_cls"]]
    return ScanSet(name, entry["role"], records)


def is_available(config: DataConfig, name: str) -> bool:
    """Tell whether a set's files exist on this machine."""
    path = str(config.raw["sets"][name]["path"])
    if path.startswith("public:"):
        return config.path("public_scans").exists()
    return (config.root / path / "manifest.json").exists()


def in_holdout(group_id: str, fraction: float) -> bool:
    """Assign a base surface to the hold-out by hashing its group id."""
    return int(hashlib.sha256(group_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < fraction


def training_records(
    config: DataConfig, names: list[str], holdout_fraction: float
) -> tuple[list[ScanRecord], list[ScanRecord]]:
    """Return the fit and hold-out records of the named training sets, checking their roles."""
    fit, holdout = [], []
    for name in names:
        scan_set = read_set(config, name)
        if scan_set.role != TRAIN:
            message = f"set {name} has role {scan_set.role!r}; only {TRAIN!r} sets are fitted"
            raise ValueError(message)
        for record in scan_set.records:
            if record.origin.startswith("public") and record.cls == 0:
                raise ValueError("public clean scans set the threshold and are never fitted")
            (holdout if in_holdout(record.group_id, holdout_fraction) else fit).append(record)
    return fit, holdout


def audit(sets: list[ScanSet]) -> list[str]:
    """Return leakage problems; an empty list means the sets are clean.

    The checks: no base surface appears both in a training set and in another set, no public
    clean scan is fitted, and no scan built from an external image is fitted.
    """
    owners = defaultdict(set)
    for scan_set in sets:
        for record in scan_set.records:
            owners[record.group_id].add(scan_set.name)
            surface_hash = record.meta.get("surface_sha256")
            if surface_hash:
                owners[f"sha:{surface_hash}"].add(scan_set.name)

    roles = {scan_set.name: scan_set.role for scan_set in sets}
    problems = [
        f"group {group} shared between {sorted(names)}"
        for group, names in owners.items()
        if len(names) > 1 and TRAIN in {roles[name] for name in names}
    ]
    for scan_set in sets:
        if scan_set.role != TRAIN:
            continue
        public_clean = [r for r in scan_set.records if r.origin.startswith("public") and r.cls == 0]
        if public_clean:
            problems.append(f"{scan_set.name}: {len(public_clean)} public clean scans fitted")
        external = [
            r
            for r in scan_set.records
            if r.source in EXTERNAL_SOURCES and not r.origin.startswith("public")
        ]
        if external:
            problems.append(f"{scan_set.name}: {len(external)} external-image scans fitted")
    return problems
