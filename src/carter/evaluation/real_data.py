"""Scores of the real-data experiment, read from stored predictions.

Every number keeps the official definitions (:mod:`carter.evaluation.scoring`, the organizers'
metric functions) and adds four things the official score does not show:

* a threshold per real-map source, set by the organizers' ``calibrate_threshold`` on that
  source's clean development scans, since one threshold cannot be judged on scans from a source
  it was not set on;
* threshold-free separation: the AUROC of the peak damage probability, clean against damaged,
  and the share of map twins whose damaged scan peaks higher than its clean scan;
* the classifier read with every damaged scan counted (an oracle alarm), so a classifier is
  judged apart from the alarms;
* paired differences between two systems with 95% intervals from resampling maps, the unit of
  independence (a map's twins share its group id).

Call :func:`carter.organizers.use_organizer_code` before using this module.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from carter.data.records import ScanRecord
from carter.evaluation import scoring
from carter.evaluation.storage import prediction_path

LINES_PER_TOKEN = 4


def _metrics():
    from evaluation import metrics

    return metrics


def load_rows(records: list[ScanRecord], folder: Path) -> list[dict]:
    """Load each scan's peak and per-line damage probability, logits and radius."""
    rows = []
    for record in records:
        with np.load(prediction_path(Path(folder), record)) as z:
            p_damage = z["p_deg"].astype(np.float64)
            rows.append(
                {
                    "record": record,
                    "p_deg": p_damage,
                    "peak": float(p_damage.max()),
                    "cls_logits": z["cls_logits"].astype(np.float64),
                    "tok_rlog": z["tok_rlog"].astype(np.float64) if "tok_rlog" in z else None,
                }
            )
    return rows


def source_tau(clean_rows: list[dict]) -> float:
    """Return the organizers' 5% threshold on the peaks of a source's clean development scans."""
    peaks = [row["peak"] for row in clean_rows if row["record"].cls == 0]
    return float(_metrics().calibrate_threshold(peaks))


def peak_auroc(rows: list[dict]) -> float | None:
    """Chance that a damaged scan peaks higher than a clean one; ties count half."""
    clean = np.array([r["peak"] for r in rows if r["record"].cls == 0])
    damaged = np.array([r["peak"] for r in rows if r["record"].cls > 0])
    if not clean.size or not damaged.size:
        return None
    higher = (damaged[:, None] > clean[None, :]).mean()
    return float(higher + 0.5 * (damaged[:, None] == clean[None, :]).mean())


def twin_win_rate(rows: list[dict]) -> float | None:
    """Share of maps whose damaged twin peaks higher than its clean twin; ties count half."""
    pairs: dict[str, dict[bool, float]] = {}
    for row in rows:
        pairs.setdefault(row["record"].group_id, {})[row["record"].cls > 0] = row["peak"]
    wins = [
        1.0 if p[True] > p[False] else 0.5 if p[True] == p[False] else 0.0
        for p in pairs.values()
        if len(p) == 2
    ]
    return float(np.mean(wins)) if wins else None


def oracle_type_accuracy(rows: list[dict]) -> float | None:
    """Damage type accuracy of the classifier on damaged scans, as if every one had an alarm."""
    damaged = [r for r in rows if r["record"].cls > 0]
    if not damaged:
        return None
    hits = [1 + int(np.argmax(r["cls_logits"][1:])) == r["record"].cls for r in damaged]
    return float(np.mean(hits))


def radius_rmse(rows: list[dict]) -> float | None:
    """Mean of the organizers' per-scan radius RMSE over blunting and fracture scans."""
    values = []
    for row in rows:
        record = row["record"]
        if record.cls not in (1, 2) or row["tok_rlog"] is None:
            continue
        truth = record.radius()
        predicted = np.repeat(2.0 * np.exp(row["tok_rlog"]), LINES_PER_TOKEN)[: truth.size]
        values.append(_metrics().radius_rmse(predicted, truth, record.onset))
    return float(np.mean(values)) if values else None


def panel_summary(rows: list[dict], tau: float) -> dict:
    """Official summary at ``tau`` plus separation, oracle classifier accuracy and radius."""
    metrics = _metrics()
    scored = []
    for row in rows:
        record = row["record"]
        alarm = metrics.predicted_onset(row["p_deg"], tau)
        entry = {
            "scan_id": record.scan_id,
            "group": record.group_id,
            "source": record.source,
            "cls": record.cls,
            "predicted": metrics.predicted_class(alarm, row["cls_logits"]),
            "latency": None,
            "outcome": None,
        }
        if record.cls > 0:
            lines = row["p_deg"].size
            entry["latency"], entry["outcome"] = metrics.latency(alarm, record.onset, lines)
        scored.append(entry)
    summary = scoring.summarize(scored)
    summary.update(
        tau=tau,
        peak_auroc=peak_auroc(rows),
        twin_win_rate=twin_win_rate(rows),
        oracle_type_accuracy=oracle_type_accuracy(rows),
        radius_rmse_12=radius_rmse(rows),
    )
    return summary


def paired_difference(
    candidate: list[dict], reference: list[dict], statistic, draws: int = 2000, seed: int = 0
) -> dict:
    """Difference of ``statistic`` between two systems on the same scans, resampling maps.

    ``statistic`` takes a list of rows and returns a number or None.
    """
    order = {row["record"].scan_id: i for i, row in enumerate(reference)}
    candidate = sorted(candidate, key=lambda row: order[row["record"].scan_id])
    groups: dict[str, list[int]] = {}
    for i, row in enumerate(reference):
        groups.setdefault(row["record"].group_id, []).append(i)
    members = list(groups.values())
    point_c, point_r = statistic(candidate), statistic(reference)
    if point_c is None or point_r is None:
        return {"difference": None, "interval": None}
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(draws):
        picked = [i for k in rng.integers(0, len(members), len(members)) for i in members[k]]
        a, b = statistic([candidate[i] for i in picked]), statistic([reference[i] for i in picked])
        if a is not None and b is not None:
            values.append(a - b)
    interval = [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]
    return {"difference": float(point_c - point_r), "interval": interval}


def clean_alarm_bound(alarms: int, scans: int, confidence: float = 0.95) -> float:
    """Exact one-sided upper bound of the clean alarm rate (Clopper-Pearson)."""
    if scans == 0:
        return float("nan")
    if alarms >= scans:
        return 1.0
    low, high = alarms / scans, 1.0
    for _ in range(60):
        middle = (low + high) / 2
        tail = _binomial_cdf(alarms, scans, middle)
        low, high = (middle, high) if tail > 1 - confidence else (low, middle)
    return float(high)


def _binomial_cdf(k: int, n: int, p: float) -> float:
    from math import comb

    return sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))
