r"""Tip radius RMSE of the submitted system, recomputed from stored predictions.

The submitted detector turns the classifier's ``tok_rlog`` (mean log of radius / 2 nm per token of
four lines) into one radius per line in ``TipMonitor.finalize``. This script does the same and
scores each scan with the organizers' ``metrics.radius_rmse`` against the true radius per line
(``ScanRecord.stored_radius()``, which is max(R, plateau radius) as in the organizers' truth files).
The organizers average radius RMSE over blunting and fracture scans only
(``metrics.RADIUS_CLASSES``), so this script does too.

Each ``--tokens NAME=SET:FOLDER`` scores stored classifier tokens. Each
``--harness NAME=SET:FOLDER`` scores the ``tip_radius_per_line`` written by the organizers'
``score.py run`` (our detector or their baseline run through the harness). Two reference rows
are added to every set. Every row is also split by class, and every prediction gets its mean gain
over the constant, with a 95% interval from resampling base surfaces:

    nominal    2 nm on every line, what score.py stores when a detector returns no radius
    constant   the median post-onset radius of the public train blunting and fracture scans

Run that wrote results/scores/radius_rmse.json. ``../project`` is the pipeline used before this
package; the d3 tokens come from it because ``tipmonitor predict`` was never run on d3. Its tokens
are a batch replica of the submitted path: on public val they give 7.68 / 5.18 nm against
7.69 / 5.14 nm for the submitted detector run through the harness. The baseline folder is the
organizers' ``score.py run`` of their ``BaselineDetector`` on the 50 gated val containers; it
reproduces their published 12.07 / 9.58 nm
(``workstreams/WP4_validation/baseline_t009_scores.json``)::

    OLD=../project
    python scripts/radius_rmse.py \
      --tokens submitted=public_val:outputs/predictions \
      --harness submitted_harness=public_val:$OLD/results/official/cls_nn_s1patch2d_v5ens_val \
      --harness organizers_baseline=public_val:outputs/radius_rmse/organizers_baseline_public_val \
      --tokens submitted=d2b:outputs/predictions \
      --tokens submitted_batch=d3:$OLD/outputs/cls_preds/v5ens/d3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tipmonitor.config import DataConfig
from tipmonitor.data.labels import NOMINAL_RADIUS_NM
from tipmonitor.data.sets import read_set
from tipmonitor.evaluation.storage import prediction_path
from tipmonitor.models.classifier import LINES_PER_TOKEN
from tipmonitor.organizers import use_organizer_code

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "scores" / "radius_rmse.json"


def radius_from_tokens(tok_rlog: np.ndarray, n_lines: int) -> np.ndarray:
    """Radius per line exactly as TipMonitor.finalize returns it."""
    log_radius = np.repeat(np.asarray(tok_rlog, float), LINES_PER_TOKEN)
    return (NOMINAL_RADIUS_NM * np.exp(log_radius)[:n_lines]).astype(np.float32)


def summary(values: list[float]) -> dict:
    """Mean, median and count, as the organizers' score.py reports them."""
    return {"n": len(values), "mean": float(np.mean(values)), "median": float(np.median(values))}


def by_class(values: list[float], records) -> dict:
    """Summary per damage class (1 blunting, 2 fracture)."""
    return {
        str(c): summary([v for v, r in zip(values, records, strict=True) if r.cls == c])
        for c in sorted({r.cls for r in records})
    }


def gain_interval(gain: np.ndarray, records, draws: int = 3000, seed: int = 0) -> list[float]:
    """95% interval of the mean per-scan gain, resampling base surfaces."""
    groups: dict[str, list[int]] = {}
    for i, r in enumerate(records):
        groups.setdefault(r.group_id, []).append(i)
    members = list(groups.values())
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(draws):
        picked = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        means.append(gain[picked].mean())
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def parse_source(text: str) -> tuple[str, str, Path]:
    """Split NAME=SET:FOLDER."""
    name, rest = text.split("=", 1)
    set_name, folder = rest.split(":", 1)
    return name, set_name, Path(folder)


def train_median_radius(config: DataConfig) -> float:
    """Median post-onset radius of the public train blunting and fracture scans."""
    records = [r for r in read_set(config, "public_train_deg").records if r.cls in (1, 2)]
    return float(np.median(np.concatenate([r.stored_radius()[r.onset :] for r in records])))


def main() -> None:
    """Score every source and write the results file."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tokens", action="append", default=[], help="NAME=SET:FOLDER")
    parser.add_argument("--harness", action="append", default=[], help="NAME=SET:FOLDER")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    config = DataConfig.load(ROOT / "configs" / "data.yaml")
    use_organizer_code(config.path("organizers"))
    from evaluation import metrics

    constant = train_median_radius(config)
    sources = [(*parse_source(s), "tokens") for s in args.tokens]
    sources += [(*parse_source(s), "harness") for s in args.harness]
    report: dict = {
        "metric": "organizers' metrics.radius_rmse from the true onset, nm",
        "classes": list(metrics.RADIUS_CLASSES),
        "constant_nm": constant,
        "sets": {},
    }
    for set_name in dict.fromkeys(s[1] for s in sources):
        records = [r for r in read_set(config, set_name).records if r.cls in metrics.RADIUS_CLASSES]
        truths = {r.scan_id: r.stored_radius() for r in records}
        rows: dict = {}
        scored: dict = {}
        for name, wanted, folder, kind in sources:
            if wanted != set_name:
                continue
            values = []
            for r in records:
                with np.load(prediction_path(folder, r)) as z:
                    if kind == "tokens":
                        predicted = radius_from_tokens(z["tok_rlog"], truths[r.scan_id].size)
                    else:
                        predicted = z["tip_radius_per_line"]
                values.append(metrics.radius_rmse(predicted, truths[r.scan_id], r.onset))
            scored[name] = values
            rows[name] = {
                **summary(values),
                "by_class": by_class(values, records),
                "source": kind,
                "folder": str(folder),
            }
        for name, value in (("nominal", NOMINAL_RADIUS_NM), ("constant", constant)):
            values = [
                metrics.radius_rmse(np.full(t.size, value), t, r.onset)
                for r, t in ((r, truths[r.scan_id]) for r in records)
            ]
            scored[name] = values
            rows[name] = {**summary(values), "by_class": by_class(values, records)}
            rows[name]["source"] = "reference"
        for name in [n for n in scored if n not in ("nominal", "constant")]:
            gain = np.array(scored["constant"]) - np.array(scored[name])
            rows[name]["mean_gain_over_constant"] = {
                "mean": float(gain.mean()),
                "interval_95": gain_interval(gain, records),
                "scans_better": int((gain > 0).sum()),
            }
        report["sets"][set_name] = rows
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    for set_name, rows in report["sets"].items():
        for name, row in rows.items():
            scores = f"{row['mean']:6.2f} / {row['median']:5.2f}"
            print(f"{set_name:12s} {name:24s} n={row['n']:3d} {scores}")


if __name__ == "__main__":
    main()
