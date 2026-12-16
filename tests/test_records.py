import json
from pathlib import Path

import numpy as np
import pytest

from tipmonitor.config import DataConfig
from tipmonitor.data.records import read_manifest, record_from_entry

ROOT = Path(__file__).resolve().parents[1]

RELEASE_ENTRY = {
    "scan_id": "scan_extra_000123",
    "file": "scan_extra_000123.npz",
    "pixel_size_nm": 5.0,
    "sample_source": "analytic",
    "sample_category": "beads",
    "degradation_class": 2,
    "onset_line": 400,
    "first_observable_line": 401,
    "max_abs_D_nm": 3.5,
    "surface_seed": 42,
    "seed": 7,
    "tip_params": {"radius_nm": 9.0, "plateau_radius_nm": 4.0},
    "confounders": {"sensor_noise_nm": 0.05},
    "line_rate_hz": 1.0,
}
SIMULATION_ENTRY = {
    "scan_id": "sim_1_00000",
    "pixel_size_nm": 5.0,
    "surface_kind": "beads",
    "degradation_class": 2,
    "onset_line": 400,
    "first_observable_line": 401,
    "max_abs_D_nm": 3.5,
    "surface_seed": 42,
    "seed": 7,
    "tip_params": {"radius_nm": 9.0, "plateau_radius_nm": 4.0},
}


def test_both_formats_give_the_same_record(tmp_path):
    release = record_from_entry(RELEASE_ENTRY, tmp_path, "sim:a")
    ours = record_from_entry(SIMULATION_ENTRY, tmp_path, "sim:b")
    for attribute in ("pixel_nm", "cls", "onset", "first_visible", "scene", "source", "group_id"):
        assert getattr(release, attribute) == getattr(ours, attribute), attribute
    assert np.array_equal(release.radius(), ours.radius())
    assert release.path == tmp_path / "scan_extra_000123.npz"
    assert release.replay_entry is not None and ours.replay_entry is None


def test_manifest_may_be_a_list_or_hold_scans(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps([RELEASE_ENTRY]))
    (tmp_path / "b.json").write_text(json.dumps({"scans": [RELEASE_ENTRY]}))
    assert len(read_manifest(tmp_path / "a.json", tmp_path, "x")) == 1
    assert len(read_manifest(tmp_path / "b.json", tmp_path, "x")) == 1


def test_missing_image_without_replay_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        record_from_entry(SIMULATION_ENTRY, tmp_path, "sim:b").images()


def test_missing_release_image_is_rebuilt_from_its_manifest(tmp_path):
    data = DataConfig.load(ROOT / "configs" / "data.yaml")
    manifest = data.path("public_manifests") / "val" / "manifest_val.json"
    decoded = data.path("public_scans") / "val" / "scan_val_042.npz"
    if not (data.path("organizers").exists() and manifest.exists() and decoded.exists()):
        pytest.skip("needs the organizers' package and the decoded public scans")
    from tipmonitor.organizers import use_organizer_code

    use_organizer_code(data.path("organizers"))
    entries = json.loads(manifest.read_text())
    entry = next(e for e in entries if e["scan_id"] == "scan_val_042")
    record = record_from_entry(entry, tmp_path, "public:val")
    trace, retrace = record.images()
    with np.load(decoded) as z:
        assert np.array_equal(trace, z["height_trace"])
        assert np.array_equal(retrace, z["height_retrace"])


def test_true_surface_of_a_release_scan_matches_its_hash(tmp_path):
    import hashlib

    data = DataConfig.load(ROOT / "configs" / "data.yaml")
    manifest = data.path("public_manifests") / "val" / "manifest_val.json"
    if not (data.path("organizers").exists() and manifest.exists()):
        pytest.skip("needs the organizers' package and manifests")
    from tipmonitor.organizers import use_organizer_code

    use_organizer_code(data.path("organizers"))
    entry = next(e for e in json.loads(manifest.read_text()) if e["sample_source"] == "analytic")
    surface = record_from_entry(entry, tmp_path, "public:val").true_surface()
    digest = hashlib.sha256(np.ascontiguousarray(surface).tobytes()).hexdigest()
    assert digest == entry["surface_sha256"]
