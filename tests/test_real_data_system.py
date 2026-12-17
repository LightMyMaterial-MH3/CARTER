"""The real-data experiment systems: checkpoints, configs and one replayed scan.

The replay needs the decoded public scans and the organizers' package, and is skipped when either
is missing.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from carter.config import DataConfig, SubmissionConfig

ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = ROOT / "configs" / "experiments" / "real_data"
RESULTS = ROOT / "results" / "real_data"
SCAN = "scan_val_042"


# SHA-256 of each checkpoint in checkpoints/real_data, as recorded in results/real_data/FREEZE.json.
CHECKPOINT_HASHES = {
    "stream_s1_all_seed0.pt": "4f8178b5fec7f538225125806366843ec202e9052518981848452a8f89b1c375",
    "stream_s1_all_seed1.pt": "217302d4d5cd7316b54b22982174734b46797de9d55505bdf1d0770791fd92a7",
    "stream_s2_all_sources.pt": "d7d597393eb9964c3af7106e05cea89e512d629879f04a639fb4c4cb2f0e2b36",
    "stream_s4_scratch_4000.pt": "529d5bb1b3e769091eb93e13cef2cb042f2607644661c3925700abe7021f21ca",
    "classifier_k3a_seed0.pt": "16cf4f78e93bdf61c9b2f288dcd9929b5a41ba6dc8e4a6462ddf7bc56baa5228",
    "classifier_k3a_seed1.pt": "0aaf38d1480ff0d6cba14844267c7d981fde84f71baa7a5ea99b69e5f9ebc1d2",
    "classifier_k4_e3_seed0.pt": "0ae04dea8eb5002c9f764d43d7c4f4af0f600fd2555a4f4cbf32f10622272854",
    "classifier_k4_e3_seed1.pt": "1d76e663e2e924313d175c199b09ed8b2b6fbca8c67996c11f1d793fdca15888",
}


def test_system_configs_name_the_frozen_checkpoints():
    hashes = CHECKPOINT_HASHES
    frozen = json.loads((RESULTS / "FREEZE.json").read_text())["systems"]["Sbest_Kbest"]
    recorded = {entry["sha256"] for entry in frozen["stream"] + frozen["cls"]}
    assert set(hashes.values()) == recorded
    full = SubmissionConfig.load(SYSTEMS / "system_full.yaml")
    named = [p.name for p in full.stream_checkpoints + full.classifier_checkpoints]
    assert sorted(named) == sorted(hashes)
    classifier_only = SubmissionConfig.load(SYSTEMS / "system_classifier.yaml")
    submitted = SubmissionConfig.load(ROOT / "configs" / "submission.yaml")
    assert classifier_only.stream_checkpoints == submitted.stream_checkpoints
    assert classifier_only.tau == submitted.tau
    assert classifier_only.classifier_checkpoints == full.classifier_checkpoints


def test_full_system_threshold_is_the_official_calibration():
    calibration = json.loads((RESULTS / "official_calibrate.json").read_text())
    full = SubmissionConfig.load(SYSTEMS / "system_full.yaml")
    assert float(full.tau) == calibration["tau"]
    assert calibration["n_clean_scans"] == 40


def test_checkpoints_match_their_hashes():
    folder = ROOT / "checkpoints" / "real_data"
    for name, digest in CHECKPOINT_HASHES.items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest


def test_full_system_replays_the_campaign_scan():
    data = DataConfig.load(ROOT / "configs" / "data.yaml")
    system = SubmissionConfig.load(SYSTEMS / "system_full.yaml")
    needed = [
        data.path("organizers"),
        data.path("public_scans") / "val" / f"{SCAN}.npz",
        *system.stream_checkpoints,
        *system.classifier_checkpoints,
    ]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        pytest.skip(f"missing: {missing[0]}")
    from carter.organizers import use_organizer_code

    use_organizer_code(data.path("organizers"))
    from evaluation import harness

    from carter.detectors.monitor import CarterDetector

    manifest_file = data.path("public_manifests") / "val" / "manifest_val.json"
    entry = next(e for e in json.loads(manifest_file.read_text()) if e["scan_id"] == SCAN)
    with np.load(data.path("public_scans") / "val" / f"{SCAN}.npz") as z:
        trace, retrace = z["height_trace"], z["height_retrace"]

    def factory(scan_info):
        return CarterDetector(scan_info, system)

    outputs = harness.run_scan(factory, trace, retrace, harness.public_info(entry, trace.shape))
    recorded = json.loads((RESULTS / "restore_val042.json").read_text())
    assert outputs["p_deg"].max() == pytest.approx(recorded["peak_p_deg"], abs=1e-5)
    final = np.asarray(outputs["class_probs"])[-1]
    np.testing.assert_allclose(final, recorded["final_class_probs"], atol=1e-5)
