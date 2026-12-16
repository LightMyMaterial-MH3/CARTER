"""The rewritten detector must reproduce the submitted system's outputs exactly.

These tests need the decoded public scans, the checkpoints and the organizers' package, and are
skipped when any of them is missing.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from tipmonitor.config import DataConfig, SubmissionConfig

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "golden"
SCAN = "scan_val_042"


def _requirements():
    data = DataConfig.load(ROOT / "configs" / "data.yaml")
    submission = SubmissionConfig.load(ROOT / "configs" / "submission.yaml")
    needed = [
        data.path("organizers"),
        data.path("public_scans") / "val" / f"{SCAN}.npz",
        *submission.stream_checkpoints,
        *submission.classifier_checkpoints,
    ]
    missing = [str(p) for p in needed if not p.exists()]
    return data, submission, missing


@pytest.fixture(scope="module")
def harness_outputs():
    data, submission, missing = _requirements()
    if missing:
        pytest.skip(f"missing: {missing[0]}")
    from tipmonitor.organizers import use_organizer_code

    use_organizer_code(data.path("organizers"))
    from evaluation import harness

    from tipmonitor.detectors.monitor import TipMonitor

    manifest_file = data.path("public_manifests") / "val" / "manifest_val.json"
    entry = next(e for e in json.loads(manifest_file.read_text()) if e["scan_id"] == SCAN)
    with np.load(data.path("public_scans") / "val" / f"{SCAN}.npz") as z:
        trace, retrace = z["height_trace"], z["height_retrace"]

    def factory(scan_info):
        return TipMonitor(scan_info, submission)

    return harness.run_scan(factory, trace, retrace, harness.public_info(entry, trace.shape))


def test_damage_probabilities_match_bit_for_bit(harness_outputs):
    golden = np.load(GOLDEN / f"{SCAN}.npz")
    assert np.array_equal(harness_outputs["p_deg"], golden["p_deg"])


def test_class_probabilities_match_bit_for_bit(harness_outputs):
    golden = np.load(GOLDEN / f"{SCAN}.npz")
    assert np.array_equal(harness_outputs["class_probs"], golden["class_probs"])


def test_tip_radius_matches_bit_for_bit(harness_outputs):
    golden = np.load(GOLDEN / f"{SCAN}.npz")
    radius = harness_outputs["outputs"]["tip_radius_per_line"]
    assert np.array_equal(radius, golden["tip_radius_per_line"])
