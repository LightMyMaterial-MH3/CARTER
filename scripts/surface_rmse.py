r"""Surface RMSE of the reconstruction in CarterDetector.finalize, against the organizers' baseline.

Every scan is scored with the organizers' ``metrics.surface_rmse`` (lines from the true onset, one
constant removed) against its true surface. Four surfaces per scan:

    default      the trace/retrace mean, what score.py stores when a detector returns no surface
    baseline     the organizers' BaselineDetector run through their harness
    unlevelled   the surface step on min(trace, retrace), as first pushed (no levelling)
    levelled     the surface step on the levelled image, as finalize() returns it

CarterDetector's radius, p and class come from stored batch predictions (``p_deg``, ``cls_logits``,
``tok_rlog``), turned into the radius and final class probabilities exactly as CarterDetector does.
Damaged scans with analytic scenes only: image-based scenes have no true surface here. Differences
get a 95% interval from resampling base surfaces.

The organizers' simulator is importable here, so the tip-shape step is on in both surface steps
unless ``CARTER_TIP_SHAPE=0``. results/scores/surface_rmse.json was written before that step
existed; to reproduce it, switch the step off::

    CARTER_TIP_SHAPE=0 python scripts/surface_rmse.py --set surface_confirm --set public_val \
        --predictions outputs/predictions --workers 6
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from carter.config import DataConfig
from carter.data.labels import NOMINAL_RADIUS_NM
from carter.data.sets import read_set
from carter.detectors.levelling import level_scan
from carter.detectors.surface import reconstruct_surface
from carter.evaluation.storage import prediction_path
from carter.models.classifier import LINES_PER_TOKEN
from carter.organizers import use_organizer_code

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "scores" / "surface_rmse.json"
SURFACES = ("default", "baseline", "unlevelled", "levelled")


def detector_outputs(path: Path, n_lines: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Radius per line, p per line and final class probabilities, as CarterDetector returns them."""
    with np.load(path) as z:
        p, logits, tok_rlog = z["p_deg"], z["cls_logits"], z["tok_rlog"]
    radius = NOMINAL_RADIUS_NM * np.exp(np.repeat(np.asarray(tok_rlog, float), LINES_PER_TOKEN))
    share = np.exp(logits - logits.max())[1:]
    class_probs = np.r_[1.0 - p[-1], p[-1] * share / share.sum()]
    return radius[:n_lines], p, class_probs


def score_scan(job) -> dict:
    """All four surfaces of one scan."""
    record, predictions, organizers = job
    use_organizer_code(organizers)
    from evaluation import harness, metrics
    from evaluation.baseline import BaselineDetector

    trace, retrace = record.images()
    truth = record.true_surface()
    radius, p, class_probs = detector_outputs(prediction_path(predictions, record), trace.shape[0])
    info = {"pixel_size_nm": record.pixel_nm, "nominal_R0_nm": 2.0, "nominal_alpha_deg": 15.0}
    baseline = harness.run_scan(BaselineDetector, trace, retrace, info)["outputs"]["surface"]
    steps = (radius, record.pixel_nm, p, class_probs)
    unlevelled, _ = reconstruct_surface(np.minimum(trace, retrace), *steps)
    levelled, step_info = reconstruct_surface(level_scan(trace, retrace), *steps)
    surfaces = {
        "default": 0.5 * (trace.astype(np.float64) + retrace),
        "baseline": baseline,
        "unlevelled": unlevelled,
        "levelled": levelled,
    }
    row = {name: metrics.surface_rmse(s, truth, record.onset) for name, s in surfaces.items()}
    row.update(scan_id=record.scan_id, cls=record.cls, pixel_nm=record.pixel_nm)
    row.update(group_id=record.group_id, blind_debris=bool(step_info["blind_debris"]))
    print(record.scan_id, {k: round(row[k], 3) for k in SURFACES}, flush=True)
    return row


def summary(values) -> dict:
    """Mean, median and count."""
    return {"n": len(values), "mean": float(np.mean(values)), "median": float(np.median(values))}


def difference(rows: list[dict], a: str, b: str, draws: int = 3000, seed: int = 0) -> dict:
    """Mean of a - b per scan, with a 95% interval from resampling base surfaces."""
    diff = np.array([r[a] - r[b] for r in rows])
    groups: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        groups.setdefault(r["group_id"], []).append(i)
    members = list(groups.values())
    rng = np.random.default_rng(seed)
    means = [
        diff[
            np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        ].mean()
        for _ in range(draws)
    ]
    return {
        "mean": float(diff.mean()),
        "interval_95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
        "better": int((diff < 0).sum()),
        "worse": int((diff > 0).sum()),
    }


def report_rows(rows: list[dict]) -> dict:
    """Summaries per surface, per class and the paired differences that matter."""
    out: dict = {name: summary([r[name] for r in rows]) for name in SURFACES}
    out["by_class"] = {
        str(c): {name: summary([r[name] for r in rows if r["cls"] == c]) for name in SURFACES}
        for c in sorted({r["cls"] for r in rows})
    }
    out["differences"] = {
        "levelled - baseline": difference(rows, "levelled", "baseline"),
        "levelled - unlevelled": difference(rows, "levelled", "unlevelled"),
        "levelled - default": difference(rows, "levelled", "default"),
        "baseline - default": difference(rows, "baseline", "default"),
    }
    return out


def main() -> None:
    """Score every set and write the results file."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--set", action="append", required=True, dest="sets")
    parser.add_argument("--predictions", type=Path, default=ROOT / "outputs" / "predictions")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    config = DataConfig.load(ROOT / "configs" / "data.yaml")
    organizers = config.path("organizers")
    report: dict = {
        "metric": "organizers' metrics.surface_rmse from the true onset, nm",
        "sets": {},
    }
    for name in args.sets:
        # only analytic scenes have a true surface that can be rebuilt from the manifest
        records = [
            r for r in read_set(config, name).records if r.cls > 0 and r.source == "analytic"
        ]
        jobs = [(r, args.predictions, organizers) for r in records]
        with ProcessPoolExecutor(args.workers) as pool:
            rows = list(pool.map(score_scan, jobs))
        report["sets"][name] = {**report_rows(rows), "scans": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    for name, rows in report["sets"].items():
        line = "  ".join(f"{s} {rows[s]['mean']:.2f}/{rows[s]['median']:.2f}" for s in SURFACES)
        print(f"{name}: n={rows['default']['n']}  {line}")
        for key, d in rows["differences"].items():
            low, high = d["interval_95"]
            print(f"  {key}: {d['mean']:+.2f} [{low:+.2f}, {high:+.2f}] better {d['better']}")


if __name__ == "__main__":
    main()
