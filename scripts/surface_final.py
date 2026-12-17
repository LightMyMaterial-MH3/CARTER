r"""One-shot surface RMSE on the final set d3, every surface method side by side.

Every damaged d3 scan is simulated from its seed and run once through the organizers' harness with
TipMonitor and with their BaselineDetector. Surfaces, all scored with ``metrics.surface_rmse``:

    default    the trace/retrace mean, what score.py stores when a detector returns no surface
    baseline   the organizers' BaselineDetector surface
    erosion    min(trace, retrace) eroded with TipMonitor's radius, blind-tip debris step (PR #4)
    levelled   the same on the levelled image, tip-shape step off
    final      what TipMonitor.finalize() returns: levelled, with the tip-shape step

Run in shards, then summarise::

    python scripts/surface_final.py run --shard 0 --n-shards 3 --workers 4
    python scripts/surface_final.py summarise outputs/surface_final/*.json

The results file also holds the real_test rows, which were produced with the same methods by
the real-map simulation code of the analysis/false-alarms branch (not on main).
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from tipmonitor.config import DataConfig
from tipmonitor.organizers import use_organizer_code

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "scores" / "surface_final.json"
METHODS = ("default", "baseline", "erosion", "levelled", "final")
CLASSES = {1: "blunting", 2: "fracture", 3: "double tip", 4: "debris"}


def score_scan(job) -> dict:
    """Score every method on one scan."""
    spec, organizers = job
    use_organizer_code(organizers)
    from evaluation import harness, metrics
    from evaluation.baseline import BaselineDetector

    from tipmonitor.data.simulation import _surface, simulate
    from tipmonitor.detectors.levelling import level_scan
    from tipmonitor.detectors.monitor import TipMonitor
    from tipmonitor.detectors.surface import reconstruct_surface

    arrays, label = simulate(spec)
    trace, retrace = arrays["height_trace"], arrays["height_retrace"]
    truth = _surface(spec)
    px, onset = spec["pixel_size_nm"], int(label["onset_line"])
    info = {"pixel_size_nm": px, "nominal_R0_nm": 2.0, "nominal_alpha_deg": 15.0}
    os.environ["TIPMONITOR_TIP_SHAPE"] = "1"
    run = harness.run_scan(TipMonitor, trace, retrace, info)
    radius = np.asarray(run["outputs"]["tip_radius_per_line"], np.float64)
    p, probs = run["p_deg"], run["class_probs"][-1]
    os.environ["TIPMONITOR_TIP_SHAPE"] = "0"
    erosion, _ = reconstruct_surface(np.minimum(trace, retrace), radius, px, p, probs)
    levelled, _ = reconstruct_surface(level_scan(trace, retrace), radius, px, p, probs)
    os.environ["TIPMONITOR_TIP_SHAPE"] = "1"
    base = harness.run_scan(BaselineDetector, trace, retrace, info)["outputs"]["surface"]

    def rmse(surface) -> float:
        return float(metrics.surface_rmse(surface, truth, onset))

    return {
        "id": spec["scan_id"],
        "cls": spec["degradation_class"],
        "kind": spec["surface_kind"],
        "px": px,
        "pred": int(np.argmax(probs)),
        "onset": onset,
        "default": rmse(0.5 * (trace.astype(np.float64) + retrace)),
        "baseline": rmse(base),
        "erosion": rmse(erosion),
        "levelled": rmse(levelled),
        "final": rmse(run["outputs"]["surface"]),
    }


def difference(rows: list[dict], a: str, b: str, group, draws: int = 4000, seed: int = 0) -> dict:
    """Mean of a - b with a 95% bootstrap interval over groups, and the win counts."""
    groups: dict = {}
    for r in rows:
        groups.setdefault(group(r), []).append(r[a] - r[b])
    sums = np.array([sum(v) for v in groups.values()])
    counts = np.array([len(v) for v in groups.values()])
    pick = np.random.default_rng(seed).integers(0, len(sums), (draws, len(sums)))
    boot = sums[pick].sum(1) / counts[pick].sum(1)
    return {
        "mean": float(sums.sum() / counts.sum()),
        "low": float(np.quantile(boot, 0.025)),
        "high": float(np.quantile(boot, 0.975)),
        "better": int(sum(r[a] < r[b] for r in rows)),
        "worse": int(sum(r[a] > r[b] for r in rows)),
    }


def table(rows: list[dict], group) -> dict:
    """Means of every method and the final method's differences."""
    return {
        "n": len(rows),
        "mean": {m: float(np.mean([r[m] for r in rows])) for m in METHODS},
        "final_minus": {
            b: difference(rows, "final", b, group) for b in ("baseline", "erosion", "levelled")
        },
    }


def summarise(rows: list[dict], group) -> dict:
    """Tables overall, by class, by class and pixel size, and by scene."""
    out = {"all": table(rows, group)}
    for c, name in CLASSES.items():
        sub = [r for r in rows if r["cls"] == c]
        out[name] = table(sub, group)
        for px in (1.0, 5.0):
            out[f"{name}, {px:g} nm/px"] = table([r for r in sub if r["px"] == px], group)
    for kind in sorted({r["kind"] for r in rows}):
        out[kind] = table([r for r in rows if r["kind"] == kind], group)
    return out


def main() -> None:
    """Run a shard of d3, or summarise shard files into the results file."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--shard", type=int, default=0)
    run.add_argument("--n-shards", type=int, default=1)
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "surface_final")
    summ = commands.add_parser("summarise")
    summ.add_argument("files", nargs="+", type=Path)
    summ.add_argument(
        "--real-test", type=Path, help="real_test rows (analysis/false-alarms branch)"
    )
    summ.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    config = DataConfig.load(ROOT / "configs" / "data.yaml")
    organizers = config.path("organizers")
    if args.command == "run":
        use_organizer_code(organizers)
        from tipmonitor.data.simulation import plan

        specs = [s for s in plan(config.raw["sets"]["d3"]["recipe"]) if s["degradation_class"] > 0]
        specs = specs[args.shard :: args.n_shards]
        args.out_dir.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(args.workers) as pool:
            rows = list(pool.map(score_scan, [(s, organizers) for s in specs]))
        (args.out_dir / f"d3_{args.shard}.json").write_text(json.dumps(rows, indent=1))
        return

    rows = {r["id"]: r for f in args.files for r in json.loads(f.read_text())}
    d3 = sorted(rows.values(), key=lambda r: r["id"])
    result = {"d3": {"rows": d3, "summary": summarise(d3, lambda r: r["id"])}}
    if args.real_test:
        real = json.loads(args.real_test.read_text())
        # six consecutive specs per real map, four of them damaged: resample maps
        result["real_test"] = {
            "rows": real,
            "summary": summarise(real, lambda r: int(r["id"][-5:]) // 6),
        }
    args.out.write_text(json.dumps(result, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
