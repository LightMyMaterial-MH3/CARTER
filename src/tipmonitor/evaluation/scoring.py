"""Official scoring of stored predictions, with the organizers' own metric functions.

Call :func:`tipmonitor.organizers.use_organizer_code` before using this module.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tipmonitor.data.records import ScanRecord
from tipmonitor.evaluation.storage import prediction_path


def _metrics():
    from evaluation import metrics

    return metrics


def load_prediction(folder: Path, record: ScanRecord) -> tuple[np.ndarray, np.ndarray]:
    """Return the damage probabilities and class logits stored for one scan."""
    with np.load(prediction_path(folder, record)) as z:
        return z["p_deg"].astype(float), z["cls_logits"].astype(float)


def official_tau(clean_records: list[ScanRecord], folder: Path) -> float:
    """Threshold from the organizers' calibrate_threshold on the peaks of the clean scans."""
    peaks = [float(load_prediction(folder, r)[0].max()) for r in clean_records]
    return float(_metrics().calibrate_threshold(peaks))


def score_records(records: list[ScanRecord], folder: Path, tau: float) -> list[dict]:
    """Score every scan: predicted class, alarm latency and outcome."""
    metrics = _metrics()
    rows = []
    for record in records:
        p_damage, class_logits = load_prediction(folder, record)
        alarm = metrics.predicted_onset(p_damage, tau)
        row = {
            "scan_id": record.scan_id,
            "group": record.group_id,
            "source": record.source,
            "cls": record.cls,
            "predicted": metrics.predicted_class(alarm, class_logits),
            "latency": None,
            "outcome": None,
        }
        if record.cls > 0:
            row["latency"], row["outcome"] = metrics.latency(alarm, record.onset, len(p_damage))
        rows.append(row)
    return rows


def summarize(rows: list[dict]) -> dict:
    """Macro-F1, F1 per class, latency, outcomes and clean false alarms of scored scans."""
    metrics = _metrics()
    true = [row["cls"] for row in rows]
    predicted = [row["predicted"] for row in rows]
    damaged = [row for row in rows if row["cls"] > 0]
    latencies = [row["latency"] for row in damaged]
    clean = [row for row in rows if row["cls"] == 0]
    f1 = metrics.f1_per_class(metrics.confusion_matrix(true, predicted))
    return {
        "scans": len(rows),
        "macro_f1": float(metrics.macro_f1(true, predicted)),
        "f1_by_class": [round(float(v), 3) for v in f1],
        "latency_mean": float(np.mean(latencies)) if latencies else None,
        "latency_median": float(np.median(latencies)) if latencies else None,
        "outcomes": {
            k: sum(row["outcome"] == k for row in damaged) for k in ("valid", "premature", "missed")
        },
        "clean_alarms": sum(row["predicted"] > 0 for row in clean),
        "clean_scans": len(clean),
    }


def bootstrap_interval(rows: list[dict], draws: int = 3000, seed: int = 0) -> tuple[float, float]:
    """95% interval of the macro-F1, resampling base surfaces rather than scans."""
    metrics = _metrics()
    groups: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        groups.setdefault(row["group"], []).append(i)
    members = list(groups.values())
    true = np.array([row["cls"] for row in rows])
    predicted = np.array([row["predicted"] for row in rows])
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(draws):
        picked = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        values.append(metrics.macro_f1(true[picked], predicted[picked]))
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))
