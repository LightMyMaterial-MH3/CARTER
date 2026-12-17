"""Late-object scenes, real-map scenes and the audit rule for real-map training sets.

The replay test needs the ext_v1 scans and the organizers' package, and is skipped without them.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from carter.data.records import ScanRecord
from carter.data.sets import ScanSet, audit
from carter.data.simulation import LATE_MARGIN, flat_before, late_start_line

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "sim" / "ext_v1"
ORGANIZERS = ROOT / "data" / "raw" / "c310" / "code"


def test_late_start_keeps_damage_on_objects():
    assert late_start_line({"late_start": 400, "degradation_class": 0}, -1) == 400
    assert late_start_line({"late_start": 400, "degradation_class": 2}, 300) == 300 - LATE_MARGIN
    assert late_start_line({"late_start": 400, "degradation_class": 2}, 120) == 120 - LATE_MARGIN
    assert late_start_line({"late_start": 50, "degradation_class": 0}, -1) == 0
    assert late_start_line({"degradation_class": 0}, -1) == 0


def test_flat_before_only_changes_early_rows():
    surface = np.zeros((64, 64), np.float32)
    surface[5:10, 5:10] = 3.0
    surface[40:45, 5:10] = 3.0
    flat = flat_before(surface, 20)
    assert np.all(flat[:20] == 0.0)
    assert np.array_equal(flat[20:], surface[20:])


def _record(scan_id: str, source: str, group: str) -> ScanRecord:
    return ScanRecord(scan_id, Path("x.npz"), 1.0, 0, -1, -1, 0.0, source, "s", group, "sim:x")


def test_audit_allows_real_maps_only_in_marked_sets():
    train = [_record("a", "afMLevel", "afMLevel:1")]
    assert audit([ScanSet("real_train", "train", train)])
    assert not audit([ScanSet("real_train", "train", train, external_ok=True)])
    held_out = ScanSet("real_test", "final", [_record("b", "afMLevel", "afMLevel:1")])
    assert audit([ScanSet("real_train", "train", train, external_ok=True), held_out])


@pytest.mark.skipif(
    not (EXT / "manifest.json").exists() or not ORGANIZERS.exists(), reason="no data"
)
def test_real_map_scans_replay_bit_for_bit():
    from carter.organizers import use_organizer_code

    use_organizer_code(ORGANIZERS)
    from carter.data.simulation import simulate

    keys = ("scan_id", "surface_kind", "scene", "transforms", "degradation_class")
    keys += ("pixel_size_nm", "surface_seed", "tip_seed", "seed", "widen")
    entries = json.loads((EXT / "manifest.json").read_text())
    for source in ("SimuScan", "afMLevel", "AFMDB"):
        entry = next(e for e in entries if e["scene"]["source"] == source)
        arrays, label = simulate({k: entry[k] for k in keys})
        with np.load(EXT / f"{entry['scan_id']}.npz") as stored:
            assert np.array_equal(arrays["height_trace"], stored["height_trace"])
            assert np.array_equal(arrays["height_retrace"], stored["height_retrace"])
        assert label["surface_sha256"] == entry["surface_sha256"]
