"""Real AFM height maps for the real-data experiment: inventory, groups and panels.

A map is one height image (an afMLevel levelled TIFF, an AFMDB ``.spm`` file or a SimuScan PNG).
Every split works on groups of maps, never on single maps, so that near copies stay together:

* maps whose 64-pixel thumbnails correlate above 0.85, mirrors included, are joined;
* consecutive frames of one movie (same folder and family, frame numbers one apart) are joined
  above 0.65;
* the AFMDB files of one record are joined.

A group that holds a protected map (one behind a public, ext_final or locked scan) is dropped as
a whole. The remaining groups of each panel source are put in a fixed hash order and fill the
locked, select and dev_cal panels in that order; the rest is training data. The training subsets
of the learning curve are nested prefixes of the same order.

Map lists are text files with one ``source<TAB>path<TAB>group`` line per map, read by the
``external`` plan of :mod:`carter.data.simulation`.
"""

from __future__ import annotations

import csv
import glob
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

THUMBNAIL = 64
NEAR_DUPLICATE_NCC = 0.85
NEIGHBOUR_FRAME_NCC = 0.65
PANELS = ("locked", "select", "dev_cal")
_UPSTREAM = re.compile(r"(train|test)\D*?(\d+)$")
_FRAME = re.compile(r"(\d+)$")


@dataclass(frozen=True)
class RealMap:
    """One map file and what is known about where it comes from."""

    source: str
    path: str
    family: str
    image_id: str


def file_id(path: str | Path) -> str:
    """Identify a map by the hash of its file, as :func:`carter.data.external.image_id`."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def afmlevel_families(tables: list[Path]) -> dict[str, str]:
    """Map afMLevel file names to their contributor, from the dataset's source tables.

    The tables name each file in a ``new_name`` column and its contributor in ``source``.
    """
    families = {}
    for table in tables:
        with open(table, newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                name, source = row.get("new_name"), row.get("source")
                if name and source:
                    families[Path(name).stem] = source.strip()
    return families


def _family(source: str, path: Path, afmlevel: dict[str, str]) -> str:
    if source == "afMLevel":
        stem = path.stem
        for candidate in (stem, stem.replace("levelled", "image")):
            if candidate in afmlevel:
                return afmlevel[candidate]
        return "unknown"
    if source == "AFMDB":
        return path.parent.name
    return path.parent.name


def inventory(root: Path, settings: dict) -> list[RealMap]:
    """List the map files named by the ``real_maps.sources`` settings, in a stable order."""
    sources = settings["sources"]
    tables = [root / t for t in sources.get("afMLevel", {}).get("families", [])]
    afmlevel = afmlevel_families([t for t in tables if t.exists()])
    maps = []
    for source, entry in sources.items():
        for pattern in entry["files"]:
            for file in sorted(glob.glob(str(root / pattern))):
                path = Path(file)
                relative = str(path.relative_to(root))
                family = _family(source, path, afmlevel)
                maps.append(RealMap(source, relative, family, file_id(path)))
    seen, unique = set(), []
    for item in maps:
        if item.image_id not in seen:
            seen.add(item.image_id)
            unique.append(item)
    return unique


def upstream_key(path: str) -> tuple[str, int] | None:
    """Return the afMLevel upstream split and number in a file name, for example ("train", 276)."""
    match = _UPSTREAM.search(Path(path).stem)
    return (match.group(1), int(match.group(2))) if match else None


def thumbnail(surface: np.ndarray, size: int = THUMBNAIL) -> np.ndarray:
    """Return a zero-mean, unit-norm block average of a square surface."""
    surface = np.asarray(surface, np.float64)
    block = surface.shape[0] // size
    small = surface[: block * size, : block * size].reshape(size, block, size, block).mean((1, 3))
    small -= small.mean()
    return small / (np.linalg.norm(small) + 1e-12)


def similarity(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Best normalised cross-correlation of two thumbnail stacks over the four mirrors."""
    flat = first.reshape(len(first), -1)
    best = np.full((len(first), len(second)), -1.0)
    for flip_y in (False, True):
        for flip_x in (False, True):
            other = second[:, ::-1] if flip_y else second
            other = other[:, :, ::-1] if flip_x else other
            best = np.maximum(best, flat @ other.reshape(len(second), -1).T)
    return best


def frame_number(path: str) -> int | None:
    """Trailing frame number of a file name, or None."""
    match = _FRAME.search(Path(path).stem)
    return int(match.group(1)) if match else None


def group_maps(maps: list[RealMap], thumbs: np.ndarray) -> np.ndarray:
    """Group label of every map; the label is the index of the group's first map."""
    parent = list(range(len(maps)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i: int, j: int) -> None:
        parent[root(i)] = root(j)

    scores = similarity(thumbs, thumbs)
    for i, j in zip(*np.nonzero(np.triu(scores > NEAR_DUPLICATE_NCC, 1)), strict=True):
        join(int(i), int(j))
    by_frame = {}
    for i, item in enumerate(maps):
        number = frame_number(item.path)
        if number is not None:
            by_frame[(item.source, item.family, str(Path(item.path).parent), number)] = i
    for (source, family, folder, number), i in by_frame.items():
        j = by_frame.get((source, family, folder, number + 1))
        if j is not None and scores[i, j] > NEIGHBOUR_FRAME_NCC:
            join(i, j)
    records: dict[tuple[str, str], int] = {}
    for i, item in enumerate(maps):
        if item.source == "AFMDB":
            join(i, records.setdefault((item.source, item.family), i))
    roots = [root(i) for i in range(len(maps))]
    first = {}
    for i, r in enumerate(roots):
        first.setdefault(r, i)
    return np.array([first[r] for r in roots])


def panel_source(item: RealMap, rules: list[dict]) -> str | None:
    """Name of the first panel source whose rule matches the map, or None."""
    for rule in rules:
        if rule["source"] != item.source:
            continue
        needle = rule.get("family_contains")
        if needle is None or needle.lower() in item.family.lower():
            return rule["name"]
    return None


def _order(salt: str, paths: list[str]) -> str:
    return hashlib.sha256(f"{salt}:{min(paths)}".encode()).hexdigest()


def assign_panels(
    maps: list[RealMap], groups: np.ndarray, excluded: np.ndarray, settings: dict
) -> dict[str, list[int]]:
    """Return the indices of the maps of every panel and training subset.

    ``settings`` holds ``salt`` and ``panels``: for every panel source its ``rule`` and the
    number of maps in ``locked``, ``select`` and ``dev_cal``, and the ``train_subsets`` sizes.
    A panel takes whole groups until it holds at least its number of maps. Groups with an
    excluded map are dropped.
    """
    rules = [dict(name=name, **entry["rule"]) for name, entry in settings["panels"].items()]
    dropped = {int(g) for g in groups[excluded]}
    lists: dict[str, list[int]] = {}
    for name, entry in settings["panels"].items():
        members: dict[int, list[int]] = {}
        for i, item in enumerate(maps):
            if int(groups[i]) in dropped or panel_source(item, rules) != name:
                continue
            members.setdefault(int(groups[i]), []).append(i)
        order = sorted(
            members, key=lambda g: _order(settings["salt"], [maps[i].path for i in members[g]])
        )
        remaining = list(order)
        for panel in PANELS:
            wanted, taken = int(entry.get(panel, 0)), []
            while remaining and sum(len(members[g]) for g in taken) < wanted:
                taken.append(remaining.pop(0))
            lists[f"{panel}_{name}"] = sorted(i for g in taken for i in members[g])
        lists[f"train_{name}"] = sorted(i for g in remaining for i in members[g])
        for size in entry.get("train_subsets", []):
            taken, count = [], 0
            for group in remaining:
                if count >= size:
                    break
                taken.append(group)
                count += len(members[group])
            lists[f"train_{name}_{size}"] = sorted(i for g in taken for i in members[g])
    return lists


def write_map_list(path: Path, maps: list[RealMap], indices: list[int], groups: np.ndarray) -> None:
    """Write one ``source<TAB>path<TAB>group`` line per map."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{maps[i].source}\t{maps[i].path}\t{maps[int(groups[i])].image_id}" for i in indices]
    path.write_text("\n".join(lines) + "\n")


def read_map_list(path: Path) -> list[tuple[str, str, str | None]]:
    """Read a map list: tab-separated lines, or the older ``source path`` lines."""
    entries = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        if "\t" in line:
            source, file, *group = line.split("\t")
            entries.append((source, file, group[0] if group else None))
        else:
            source, file = line.split(maxsplit=1)
            entries.append((source, file, None))
    return entries
