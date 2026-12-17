"""Trace the two official thresholds to their predictions and score every set under both.

Two values of tau appear in the results:

    0.9365905268705114   configs/submission.yaml and the hidden test
    0.9365285634994508   results/scores/*seed0*.json and results/final_look/

Both are the organizers' ``calibrate_threshold`` on the 40 public clean scans. This script
recomputes each from the peaks of one prediction run: the submitted detector run through the
organizers' harness (``score.py run``), and the batch predictions (``tipmonitor predict``, and the
batch predictions of the pipeline used before this package). It then scores each set under both
thresholds and lists the scans whose alarm line changes.

The d3 predictions come from the pipeline used before this package, as in results/final_look/.
Nothing is chosen here: d3 is only re-scored at a second threshold. ext_final is not read.

    python scripts/tau_check.py --old ../project
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tipmonitor.config import DataConfig
from tipmonitor.data.sets import read_set
from tipmonitor.evaluation.storage import prediction_path
from tipmonitor.organizers import use_organizer_code

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "scores" / "tau_check.json"
TAU_SUBMITTED = 0.9365905268705114
TAU_REPORTED = 0.9365285634994508


def peaks(folder: Path, records) -> list[float]:
    """Peak damage probability of each scan."""
    values = []
    for r in records:
        with np.load(prediction_path(folder, r)) as z:
            values.append(float(z["p_deg"].max()))
    return values


def load(stream: Path, classes: Path, record) -> tuple[np.ndarray, np.ndarray]:
    """Damage probability per line and class logits of one scan."""
    with np.load(prediction_path(stream, record)) as z:
        p_deg = z["p_deg"].astype(float)
    with np.load(prediction_path(classes, record)) as z:
        logits = z["cls_logits"].astype(float)
    return p_deg, logits


def score(metrics, records, stream: Path, classes: Path, tau: float) -> tuple[dict, dict]:
    """Macro-F1, latency, clean alarms and the alarm line of every scan."""
    true, predicted, latencies, alarms = [], [], [], {}
    clean_alarms = 0
    for r in records:
        p_deg, logits = load(stream, classes, r)
        alarm = metrics.predicted_onset(p_deg, tau)
        guess = metrics.predicted_class(alarm, logits)
        alarms[r.scan_id] = alarm
        true.append(r.cls)
        predicted.append(guess)
        if r.cls > 0:
            latencies.append(metrics.latency(alarm, r.onset, len(p_deg))[0])
        elif guess > 0:
            clean_alarms += 1
    summary = {
        "macro_f1": float(metrics.macro_f1(true, predicted)),
        "latency_mean": float(np.mean(latencies)),
        "latency_median": float(np.median(latencies)),
        "clean_alarms": clean_alarms,
        "clean_scans": sum(r.cls == 0 for r in records),
    }
    return summary, alarms


def main() -> None:
    """Recompute both thresholds and score every set under each."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--old", type=Path, required=True, help="the pipeline used before")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    config = DataConfig.load(ROOT / "configs" / "data.yaml")
    use_organizer_code(config.path("organizers"))
    from evaluation import metrics

    cleans = [
        r for name in ("public_tau_train", "public_tau_val") for r in read_set(config, name).records
    ]
    harness = args.old / "results" / "official"
    old_stream = args.old / "outputs" / "preds" / "s1_patch2d_lr1e-3_s0"
    old_classes = args.old / "outputs" / "cls_preds" / "v5ens"
    ours = ROOT / "outputs" / "predictions"

    harness_peaks = []
    for r in cleans:
        split = "val" if r.scan_id.startswith("scan_val") else "train_cleans"
        harness_peaks += peaks(harness / f"cls_nn_s1patch2d_v5ens_{split}", [r])
    old_peaks = []
    for r in cleans:
        split = "public_val" if r.scan_id.startswith("scan_val") else "public_train"
        old_peaks += peaks(old_stream / split, [r])
    sources = {
        "harness (score.py run of the submitted detector)": harness_peaks,
        "tipmonitor predict (batch)": peaks(ours, cleans),
        "pipeline used before this package (batch)": old_peaks,
    }
    report: dict = {"clean_scans": len(cleans), "tau_by_source": {}, "max_peak_difference": {}}
    for name, values in sources.items():
        report["tau_by_source"][name] = float(metrics.calibrate_threshold(values))
        report["max_peak_difference"][name] = float(
            np.max(np.abs(np.array(values) - np.array(harness_peaks)))
        )

    sets = {
        "public_val": (ours, ours),
        "d2b": (ours, ours),
        "release_test": (ours, ours),
        "d3": (old_stream / "d3", old_classes / "d3"),
    }
    report["sets"] = {}
    for name, (stream, classes) in sets.items():
        records = read_set(config, name).records
        submitted, alarms_submitted = score(metrics, records, stream, classes, TAU_SUBMITTED)
        reported, alarms_reported = score(metrics, records, stream, classes, TAU_REPORTED)
        changed = [s for s in alarms_submitted if alarms_submitted[s] != alarms_reported[s]]
        report["sets"][name] = {
            "scans": len(records),
            "at_tau_submitted": submitted,
            "at_tau_reported": reported,
            "scans_whose_alarm_line_changes": changed,
        }
    report["tau_submitted"] = TAU_SUBMITTED
    report["tau_reported"] = TAU_REPORTED
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "sets"}, indent=1))
    for name, row in report["sets"].items():
        a, b = row["at_tau_submitted"], row["at_tau_reported"]
        print(
            f"{name:12s} F1 {a['macro_f1']:.4f} / {b['macro_f1']:.4f}  "
            f"latency {a['latency_mean']:.2f}/{a['latency_median']} vs "
            f"{b['latency_mean']:.2f}/{b['latency_median']}  "
            f"clean alarms {a['clean_alarms']} / {b['clean_alarms']}  "
            f"changed {row['scans_whose_alarm_line_changes']}"
        )


if __name__ == "__main__":
    main()
