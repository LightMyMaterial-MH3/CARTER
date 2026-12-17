"""Command line interface: ``carter <command> --help`` describes each command."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from carter.config import DataConfig, SubmissionConfig, load_yaml
from carter.organizers import use_organizer_code


def _data_config(args) -> DataConfig:
    config = DataConfig.load(args.data_config)
    use_organizer_code(config.path("organizers"))
    return config


def decode(args) -> None:
    """Decode the public train and val containers."""
    from carter.data.decode import decode_split

    config = _data_config(args)
    gated = config.path("organizers").parent / "data" / "gated"
    for split in ("train", "val"):
        count = decode_split(gated / split, config.path("public_scans") / split)
        print(f"{split}: {count} scans decoded")


def simulate(args) -> None:
    """Generate simulated sets from their recipes."""
    from carter.data.simulation import build_set, plan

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
    from carter.data.sets import audit as audit_sets
    from carter.data.sets import is_available, read_set

    config = _data_config(args)
    names = [name for name in config.raw["sets"] if is_available(config, name)]
    problems = audit_sets([read_set(config, name) for name in names])
    print(json.dumps({"sets": names, "problems": problems}, indent=1))
    if problems:
        raise SystemExit(1)


def train(args) -> None:
    """Train the stream model or the classifier."""
    from carter.training.classifier import train_classifier
    from carter.training.stream import train_stream

    config = _data_config(args)
    model_config = load_yaml(args.config)
    trainer = train_stream if args.model == "stream" else train_classifier
    checkpoint = trainer(config, model_config, Path(args.out), args.seed)
    print(f"saved {checkpoint}")


def predict(args) -> None:
    """Write batch predictions of the submitted system for some sets."""
    from carter.data.sets import read_set
    from carter.evaluation.predict import predict_scans
    from carter.evaluation.storage import bind_checkpoints
    from carter.models.classifier import ScanClassifier
    from carter.models.stream import StreamModel

    config = _data_config(args)
    submission = SubmissionConfig.load(args.submission)
    streams = [StreamModel.from_checkpoint(p) for p in submission.stream_checkpoints]
    classifiers = [ScanClassifier.from_checkpoint(p) for p in submission.classifier_checkpoints]
    bind_checkpoints(Path(args.out), submission)
    for name in args.sets:
        records = read_set(config, name).records
        predict_scans(records, streams, classifiers, Path(args.out), args.workers)
        print(f"{name}: {len(records)} scans predicted")


def rebuild(args) -> None:
    """Write the missing images of release-format sets, rebuilt from their manifests."""
    from carter.data.sets import read_set
    from carter.data.simulation import rebuild_images

    config = _data_config(args)
    for name in args.sets:
        written = rebuild_images(read_set(config, name).records, args.workers)
        print(f"{name}: {written} scans rebuilt")


def score(args) -> None:
    """Score stored predictions with the official metrics."""
    from carter.data.sets import read_set
    from carter.evaluation import scoring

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


def split_real(args) -> None:
    """Group the real maps and write the per-source panel and training lists."""
    from concurrent.futures import ProcessPoolExecutor

    import numpy as np

    from carter.data import real_maps
    from carter.data.external import external_scene

    config = _data_config(args)
    settings = config.raw["real_maps"]
    maps = real_maps.inventory(config.root, settings)
    scenes = [external_scene(m.source, str(config.root / m.path)) for m in maps]
    with ProcessPoolExecutor(args.workers) as pool:
        thumbs = np.stack(list(pool.map(_thumbnail, scenes, chunksize=4)))
    groups = real_maps.group_maps(maps, thumbs)
    keys = _protected_keys(settings.get("protect", {}), config.root)
    excluded = np.array([_is_protected(m, keys) for m in maps])
    lists = real_maps.assign_panels(maps, groups, excluded, settings)
    folder = config.root / settings["lists"]
    for name, indices in lists.items():
        real_maps.write_map_list(folder / f"{name}.txt", maps, indices, groups)
    report = {
        "maps": len(maps),
        "groups": len(set(groups.tolist())),
        "excluded_maps": int(excluded.sum()),
        "lists": {name: len(indices) for name, indices in lists.items()},
    }
    (folder / "split_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def _thumbnail(scene: dict):
    from carter.data.external import external_surface
    from carter.data.real_maps import thumbnail

    return thumbnail(external_surface(scene))


def _protected_keys(protect: dict, root: Path) -> dict:
    """Upstream ids and file ids of the maps behind scans that must stay unseen.

    ``protect`` lists ``manifests`` (public, final and locked sets, in either manifest format)
    and ``lists`` (map lists of other held-out maps).
    """
    from carter.data.real_maps import file_id, read_map_list

    upstream, image_ids = set(), set()
    for manifest in protect.get("manifests", []):
        entries = json.loads((root / manifest).read_text())
        for entry in entries if isinstance(entries, list) else entries["scans"]:
            details = entry.get("source_details") or {}
            if entry.get("sample_source") == "afMLevel" and "upstream_id" in details:
                upstream.add((details.get("upstream_split", "train"), int(details["upstream_id"])))
            if "image_sha256" in details:
                image_ids.add(details["image_sha256"][:16])
            scene = entry.get("scene") or {}
            if scene.get("type") == "external":
                image_ids.add(scene["image_id"])
    for listed in protect.get("lists", []):
        for _, path, _ in read_map_list(root / listed):
            if (root / path).exists():
                image_ids.add(file_id(root / path))
    return {"upstream": upstream, "image_ids": image_ids}


def _is_protected(item, keys: dict) -> bool:
    from carter.data.real_maps import upstream_key

    if item.source == "afMLevel" and upstream_key(item.path) in keys["upstream"]:
        return True
    return item.image_id in keys["image_ids"]


def compare(args) -> None:
    """Compare two systems' stored predictions on real-map panels and challenge sets."""
    from carter.data.sets import read_set
    from carter.evaluation import real_data, scoring

    config = _data_config(args)
    folders = {"candidate": Path(args.candidate), "reference": Path(args.reference)}
    cleans = [
        r for name in ("public_tau_train", "public_tau_val") for r in read_set(config, name).records
    ]
    given = {"candidate": args.tau_candidate, "reference": args.tau_reference}
    official = {
        key: float(given[key] or scoring.official_tau(cleans, folder))
        for key, folder in folders.items()
    }
    calibration = dict(pair.split("=", 1) for pair in args.calibration)
    report = {"official_tau": official, "sets": {}}
    for name in args.sets:
        records = read_set(config, name).records
        rows = {key: real_data.load_rows(records, folder) for key, folder in folders.items()}
        entry = {}
        for key in folders:
            entry[key] = {"at_official_tau": real_data.panel_summary(rows[key], official[key])}
            if name in calibration:
                calib = read_set(config, calibration[name]).records
                tau = real_data.source_tau(real_data.load_rows(calib, folders[key]))
                entry[key]["at_source_tau"] = real_data.panel_summary(rows[key], tau)
        paired = {}
        statistics = {
            "peak_auroc": real_data.peak_auroc,
            "oracle_type_accuracy": real_data.oracle_type_accuracy,
        }
        for label, statistic in statistics.items():
            paired[label] = real_data.paired_difference(
                rows["candidate"], rows["reference"], statistic
            )
        entry["paired_candidate_minus_reference"] = paired
        report["sets"][name] = entry
    text = json.dumps(report, indent=1)
    if args.out:
        Path(args.out).write_text(text)
    print(text)


def describe(args) -> None:
    """Print what a checkpoint records about how it was trained (no weights)."""
    import torch

    for path in args.checkpoints:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        info = {k: v for k, v in checkpoint.items() if k not in ("state_dict", "optimizer")}
        print(json.dumps({"checkpoint": str(path), **info}, indent=1, default=str))


def main(argv: list[str] | None = None) -> None:
    """Run the command named on the command line."""
    parser = argparse.ArgumentParser(prog="carter", description=__doc__)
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
    command.add_argument("sets", nargs="+")
    command.add_argument("--workers", type=int, default=8)
    command.set_defaults(run=rebuild)

    command = commands.add_parser("score", help=score.__doc__)
    command.add_argument("sets", nargs="+")
    command.add_argument("--predictions", required=True)
    command.add_argument("--tau", help="fixed threshold; default: calibrated on the public cleans")
    command.set_defaults(run=score)

    command = commands.add_parser("split-real", help=split_real.__doc__)
    command.add_argument("--workers", type=int, default=8)
    command.set_defaults(run=split_real)

    command = commands.add_parser("compare", help=compare.__doc__)
    command.add_argument("sets", nargs="+")
    command.add_argument("--candidate", required=True, help="prediction folder of the candidate")
    command.add_argument("--reference", required=True, help="prediction folder of the reference")
    command.add_argument("--tau-candidate", help="default: calibrated on the public cleans")
    command.add_argument("--tau-reference", help="default: calibrated on the public cleans")
    command.add_argument(
        "--calibration",
        nargs="*",
        default=[],
        metavar="SET=CALIB",
        help="also score SET at the threshold set on the clean scans of CALIB",
    )
    command.add_argument("--out", help="also write the report to this file")
    command.set_defaults(run=compare)

    command = commands.add_parser("describe", help=describe.__doc__)
    command.add_argument("checkpoints", nargs="+")
    command.set_defaults(run=describe)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
