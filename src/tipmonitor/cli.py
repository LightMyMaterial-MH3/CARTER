"""Command line interface: ``tipmonitor <command> --help`` describes each command."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tipmonitor.config import DataConfig, SubmissionConfig, load_yaml
from tipmonitor.organizers import use_organizer_code


def _data_config(args) -> DataConfig:
    config = DataConfig.load(args.data_config)
    use_organizer_code(config.path("organizers"))
    return config


def decode(args) -> None:
    """Decode the public train and val containers."""
    from tipmonitor.data.decode import decode_split

    config = _data_config(args)
    gated = config.path("organizers").parent / "data" / "gated"
    for split in ("train", "val"):
        count = decode_split(gated / split, config.path("public_scans") / split)
        print(f"{split}: {count} scans decoded")


def simulate(args) -> None:
    """Generate simulated sets from their recipes."""
    from tipmonitor.data.simulation import build_set, plan

    config = _data_config(args)
    for name in args.sets:
        entry = config.raw["sets"][name]
        specs = plan(entry["recipe"])
        folder = config.root / entry["path"]
        cache_only = entry.get("cache_only", False)
        build_set(specs, folder, args.workers, cache_only, config.warmup)
        print(f"{name}: {len(specs)} scans in {folder}")


def audit(args) -> None:
    """Check the sets for leakage between training and evaluation."""
    from tipmonitor.data.sets import audit as audit_sets
    from tipmonitor.data.sets import is_available, read_set

    config = _data_config(args)
    names = [name for name in config.raw["sets"] if is_available(config, name)]
    problems = audit_sets([read_set(config, name) for name in names])
    print(json.dumps({"sets": names, "problems": problems}, indent=1))
    if problems:
        raise SystemExit(1)


def train(args) -> None:
    """Train the stream model or the classifier."""
    from tipmonitor.training.classifier import train_classifier
    from tipmonitor.training.stream import train_stream

    config = _data_config(args)
    model_config = load_yaml(args.config)
    trainer = train_stream if args.model == "stream" else train_classifier
    checkpoint = trainer(config, model_config, Path(args.out), args.seed)
    print(f"saved {checkpoint}")


def predict(args) -> None:
    """Write batch predictions of the submitted system for some sets."""
    from tipmonitor.data.sets import read_set
    from tipmonitor.evaluation.predict import predict_scans
    from tipmonitor.models.classifier import ScanClassifier
    from tipmonitor.models.stream import StreamModel

    config = _data_config(args)
    submission = SubmissionConfig.load(args.submission)
    streams = [StreamModel.from_checkpoint(p) for p in submission.stream_checkpoints]
    classifiers = [ScanClassifier.from_checkpoint(p) for p in submission.classifier_checkpoints]
    for name in args.sets:
        records = read_set(config, name).records
        predict_scans(records, streams, classifiers, Path(args.out), args.workers)
        print(f"{name}: {len(records)} scans predicted")


def _manifest_entries(args) -> list[dict]:
    entries = json.loads(Path(args.manifest).read_text())
    if args.ids:
        wanted = set(Path(args.ids).read_text().split())
        entries = [e for e in entries if e["scan_id"] in wanted]
        if len(entries) != len(wanted):
            raise SystemExit(f"{len(wanted) - len(entries)} listed ids are not in the manifest")
    return entries


def rebuild(args) -> None:
    """Rebuild scans of an organizer-format manifest into a set folder for training."""
    from tipmonitor.data.simulation import rebuild_set

    config = _data_config(args)
    entries = _manifest_entries(args)
    folder = config.root / config.raw["sets"][args.name]["path"]
    rebuild_set(entries, folder, args.workers)
    print(f"{args.name}: {len(entries)} scans in {folder}")


def replay(args) -> None:
    """Evaluate on an organizer-format manifest by rebuilding its scans batch by batch."""
    from tipmonitor.evaluation.replayed import balanced_subset, replay_and_predict
    from tipmonitor.models.classifier import ScanClassifier
    from tipmonitor.models.stream import StreamModel

    config = _data_config(args)
    submission = SubmissionConfig.load(args.submission)
    entries = _manifest_entries(args)
    if args.per_cell:
        entries = balanced_subset(entries, args.per_cell)
    count = replay_and_predict(
        entries,
        args.name,
        config.root / config.raw["sets"][args.name]["path"],
        Path(args.predictions),
        [StreamModel.from_checkpoint(p) for p in submission.stream_checkpoints],
        [ScanClassifier.from_checkpoint(p) for p in submission.classifier_checkpoints],
        workers=args.workers,
    )
    print(f"{args.name}: {count} scans replayed and predicted")


def score(args) -> None:
    """Score stored predictions with the official metrics."""
    from tipmonitor.data.sets import read_set
    from tipmonitor.evaluation import scoring

    config = _data_config(args)
    folder = Path(args.predictions)
    cleans = [
        r for name in ("public_tau_train", "public_tau_val") for r in read_set(config, name).records
    ]
    tau = float(args.tau) if args.tau else scoring.official_tau(cleans, folder)
    report = {"tau": tau, "sets": {}}
    for name in args.sets:
        rows = scoring.score_records(read_set(config, name).records, folder, tau)
        summary = scoring.summarize(rows)
        summary["macro_f1_interval"] = scoring.bootstrap_interval(rows)
        report["sets"][name] = summary
    print(json.dumps(report, indent=1))


def main(argv: list[str] | None = None) -> None:
    """Run the command named on the command line."""
    parser = argparse.ArgumentParser(prog="tipmonitor", description=__doc__)
    parser.add_argument("--data-config", default="configs/data.yaml")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("decode", help=decode.__doc__).set_defaults(run=decode)

    command = commands.add_parser("simulate", help=simulate.__doc__)
    command.add_argument("sets", nargs="+")
    command.add_argument("--workers", type=int, default=8)
    command.set_defaults(run=simulate)

    commands.add_parser("audit", help=audit.__doc__).set_defaults(run=audit)

    command = commands.add_parser("train", help=train.__doc__)
    command.add_argument("model", choices=("stream", "classifier"))
    command.add_argument("--config", required=True)
    command.add_argument("--out", required=True)
    command.add_argument("--seed", type=int, default=0)
    command.set_defaults(run=train)

    command = commands.add_parser("predict", help=predict.__doc__)
    command.add_argument("sets", nargs="+")
    command.add_argument("--out", required=True)
    command.add_argument("--submission", default="configs/submission.yaml")
    command.add_argument("--workers", type=int, default=4)
    command.set_defaults(run=predict)

    command = commands.add_parser("rebuild", help=rebuild.__doc__)
    command.add_argument("manifest")
    command.add_argument("--name", required=True, help="set name in configs/data.yaml")
    command.add_argument("--ids", help="file listing the scan ids to keep")
    command.add_argument("--workers", type=int, default=8)
    command.set_defaults(run=rebuild)

    command = commands.add_parser("replay", help=replay.__doc__)
    command.add_argument("manifest")
    command.add_argument("--name", required=True, help="set name in configs/data.yaml")
    command.add_argument("--per-cell", type=int, help="balanced subset: scans per cell")
    command.add_argument("--ids", help="file listing the scan ids to keep")
    command.add_argument("--predictions", required=True)
    command.add_argument("--submission", default="configs/submission.yaml")
    command.add_argument("--workers", type=int, default=8)
    command.set_defaults(run=replay)

    command = commands.add_parser("score", help=score.__doc__)
    command.add_argument("sets", nargs="+")
    command.add_argument("--predictions", required=True)
    command.add_argument("--tau", help="fixed threshold; default: calibrated on the public cleans")
    command.set_defaults(run=score)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
