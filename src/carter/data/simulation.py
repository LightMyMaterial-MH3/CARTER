"""Simulated scan sets, generated with the organizers' own simulator and samplers.

Every scan is described by a small spec of seeds, from which the simulator replays it exactly.
Two plans build the sets in configs/data.yaml:

* ``analytic``: class x pixel size x the six analytic surface kinds.
* ``mixed``: the same grid plus three composite scenes whose content changes along y (they are the
  hardest clean scans), and random surface transforms (mirrors, x shift, height scale). Scene
  weights are the same for every class, so the scene cannot predict the class.
* ``external``: real AFM height maps listed in a file (:mod:`carter.data.external`), as
  independent scans or as clean and damaged twins of each map.

Any plan can add ``late_start``: the surface rows before that line become flat substrate, so every
object first appears late in the scan. On a damaged scan the line is moved to the onset at the
latest, so the damage starts on objects, at the earliest where they first appear.

Each scan file stores the trace and retrace, the effective tip radius per line and the per-line
change of the ideal image (``d_max``, ``d_l2``), from which the visibility labels follow.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from carter.data import labels
from carter.data.preprocess import preprocess_scan

N_LINES = labels.N_LINES
PIXEL_SIZES = (1.0, 5.0)
CLASSES = (0, 1, 2, 3, 4)
COMPOSITE_SCENES = ("composite_gradient", "composite_split", "composite_entering")
VISIBLE_CHANGE_NM = 0.3
TRANSFORM_PROBABILITIES = {"mirror_x": 0.5, "mirror_y": 0.5, "shift_x": 0.3, "height_scale": 0.3}
LATE_MARGIN = 0
MIN_LATE_START = 64


def _seeds(base_seed: int, index: int, count: int) -> list[int]:
    state = np.random.SeedSequence([base_seed, index]).generate_state(count, dtype=np.uint64)
    return [int(x) for x in state % (2**63)]


def analytic_spec(index: int, base_seed: int, kind: str, cls: int, pixel_nm: float) -> dict:
    """Spec of one scan on an analytic surface."""
    surface_seed, tip_seed, noise_seed = _seeds(base_seed, index, 3)
    return {
        "scan_id": f"sim_{base_seed}_{index:05d}",
        "surface_kind": kind,
        "degradation_class": cls,
        "pixel_size_nm": float(pixel_nm),
        "surface_seed": surface_seed,
        "tip_seed": tip_seed,
        "seed": noise_seed,
    }


def mixed_spec(index: int, base_seed: int, scene_name: str, cls: int, pixel_nm: float) -> dict:
    """Spec of one scan on an analytic or composite scene, with random surface transforms."""
    surface_seed, tip_seed, noise_seed, transform_seed = _seeds(base_seed, index, 4)
    if scene_name in COMPOSITE_SCENES:
        scene = {"type": "composite", "name": scene_name, "surface_seed": surface_seed}
    else:
        scene = {"type": "analytic", "kind": scene_name, "surface_seed": surface_seed}

    rng = np.random.Generator(np.random.PCG64(transform_seed))
    p = TRANSFORM_PROBABILITIES
    transforms = {
        "mirror_x": bool(rng.uniform() < p["mirror_x"]),
        "mirror_y": bool(rng.uniform() < p["mirror_y"]),
    }
    if rng.uniform() < p["shift_x"]:
        transforms["shift_x_px"] = int(rng.integers(-200, 201))
    if rng.uniform() < p["height_scale"]:
        transforms["height_scale"] = float(np.exp(rng.uniform(np.log(0.75), np.log(1.33))))
    return {
        "scan_id": f"gen_{base_seed}_{index:05d}",
        "surface_kind": scene_name,
        "scene": scene,
        "transforms": transforms,
        "degradation_class": int(cls),
        "pixel_size_nm": float(pixel_nm),
        "surface_seed": surface_seed,
        "tip_seed": tip_seed,
        "seed": noise_seed,
        "widen": False,
    }


def external_specs(recipe: dict) -> list[dict]:
    """Specs of scans on the real maps listed in ``recipe["maps"]``.

    ``maps`` names one list file or several, read in order, with one map per line
    (:func:`carter.data.real_maps.read_map_list`). Three ways to
    choose the scans of a map:

    * ``twins``: one clean scan and one damaged scan of the same map, with the same pixel size,
      mirrors, noise and acquisition settings, so they agree exactly before the onset. The damaged
      classes cycle through 1 to 4 along the list.
    * ``classes_per_map``: one scan per listed class.
    * ``scans_per_map``: that many scans with uniformly drawn classes.

    The pixel size is drawn per scan (per map for twins), and with ``mirrors`` each scan is
    mirrored in x and y at random.
    """
    from carter.data.external import external_scene, resolve
    from carter.data.real_maps import read_map_list

    base_seed = recipe["base_seed"]
    specs = []
    lists = recipe["maps"] if isinstance(recipe["maps"], list) else [recipe["maps"]]
    maps = [entry for listed in lists for entry in read_map_list(resolve(listed))]
    for position, (source, path, _) in enumerate(maps):
        scene = external_scene(source, path)
        rng = np.random.default_rng([base_seed, int(scene["image_id"], 16) % 2**32])
        kind = f"{source}:{Path(path).parent.name}"
        if recipe.get("twins"):
            specs += _twin_specs(scene, kind, rng, base_seed, position, recipe.get("mirrors"))
            continue
        if "classes_per_map" in recipe:
            classes = list(recipe["classes_per_map"])
        else:
            classes = list(rng.choice(CLASSES, recipe["scans_per_map"]))
        for cls in classes:
            index = len(specs)
            surface_seed, tip_seed, noise_seed = _seeds(base_seed, index, 3)
            transforms = {}
            if recipe.get("mirrors"):
                transforms = {"mirror_x": bool(rng.integers(2)), "mirror_y": bool(rng.integers(2))}
            specs.append(
                {
                    "scan_id": f"real_{source}_{base_seed}_{index:05d}",
                    "surface_kind": kind,
                    "scene": scene,
                    "transforms": transforms,
                    "degradation_class": int(cls),
                    "pixel_size_nm": float(rng.choice(PIXEL_SIZES)),
                    "surface_seed": surface_seed,
                    "tip_seed": tip_seed,
                    "seed": noise_seed,
                    "widen": False,
                }
            )
    return specs


def _twin_specs(scene, kind, rng, base_seed: int, position: int, mirrors: bool) -> list[dict]:
    """Make a clean and a damaged scan of one map that differ only in the tip."""
    surface_seed, tip_seed, noise_seed = _seeds(base_seed, position, 3)
    transforms = {}
    if mirrors:
        transforms = {"mirror_x": bool(rng.integers(2)), "mirror_y": bool(rng.integers(2))}
    shared = {
        "surface_kind": kind,
        "scene": scene,
        "transforms": transforms,
        "pixel_size_nm": float(rng.choice(PIXEL_SIZES)),
        "surface_seed": surface_seed,
        "tip_seed": tip_seed,
        "seed": noise_seed,
        "widen": False,
    }
    stem = f"real_{scene['source']}_{base_seed}_{position:05d}"
    return [
        {"scan_id": f"{stem}_clean", "degradation_class": 0, **shared},
        {"scan_id": f"{stem}_damaged", "degradation_class": 1 + position % 4, **shared},
    ]


def plan(recipe: dict) -> list[dict]:
    """Expand a recipe from configs/data.yaml into the specs of every scan."""
    from simulator.surfaces import SURFACE_KINDS

    if recipe["plan"] == "external":
        specs = external_specs(recipe)
    else:
        if recipe["plan"] == "analytic":
            scenes, make_spec = SURFACE_KINDS, analytic_spec
        elif recipe["plan"] == "mixed":
            scenes, make_spec = tuple(SURFACE_KINDS) + COMPOSITE_SCENES, mixed_spec
        else:
            raise ValueError(f"unknown plan {recipe['plan']!r}")
        specs = []
        for cls in recipe.get("classes", CLASSES):
            for pixel_nm in PIXEL_SIZES:
                for scene in scenes:
                    for _ in range(recipe["n_per_cell"]):
                        index = len(specs)
                        specs.append(make_spec(index, recipe["base_seed"], scene, cls, pixel_nm))
    late = recipe.get("late_start")
    if late is not None:
        for index, spec in enumerate(specs):
            if isinstance(late, list):
                rng = np.random.default_rng([recipe["base_seed"], index, 7])
                spec["late_start"] = int(rng.integers(late[0], late[1] + 1))
            else:
                spec["late_start"] = int(late)
    return specs


def late_start_line(spec: dict, onset: int) -> int:
    """Line before which the surface is made flat, or 0 for none."""
    start = int(spec.get("late_start") or 0)
    if start and spec["degradation_class"] > 0:
        start = min(start, onset - LATE_MARGIN)
    return start if start >= MIN_LATE_START else 0


def flat_before(surface: np.ndarray, start: int) -> np.ndarray:
    """Replace the rows before ``start`` with the substrate level of the surface."""
    from carter.data.preprocess import shorth_mode

    surface = np.array(surface, np.float32)
    substrate = float(shorth_mode(surface[::4, ::4].ravel()[None, :])[0])
    surface[:start] = substrate
    return surface


def _stamp_features(surface, kind, pixel_nm, rng, count, sample_y):
    from simulator.surfaces import _PRESETS, _stamp

    radii, lengths, heights, _ = _PRESETS[kind]
    width = surface.shape[1] * pixel_nm
    for _ in range(count):
        center = (rng.uniform(0, width), sample_y())
        radius = rng.uniform(*radii)
        half_length = rng.uniform(*lengths)
        height = radius if heights is None else rng.uniform(*heights)
        _stamp(surface, kind, pixel_nm, center, radius, half_length, height, rng.uniform(0, np.pi))


def _feature_count(kind: str, pixel_nm: float, factor: float) -> int:
    from simulator.surfaces import _PRESETS

    area = (N_LINES * pixel_nm / 1024) ** 2
    return max(1, int(round(_PRESETS[kind][3] * area * factor)))


def composite_surface(name: str, seed: int, pixel_nm: float) -> np.ndarray:
    """Build a scene whose content changes along y, with the organizers' feature presets.

    gradient: one feature kind whose density ramps up or down the image.
    split: one kind above a random line, another below it.
    entering: a sparse kind plus one to three bacteria that appear after line 200.
    """
    from simulator.surfaces import _PRESETS

    kinds = tuple(_PRESETS)
    rng = np.random.Generator(np.random.PCG64([int(seed), 11]))
    depth = N_LINES * pixel_nm
    surface = np.zeros((N_LINES, N_LINES), np.float32)
    if name == "composite_gradient":
        kind = kinds[int(rng.integers(len(kinds)))]
        increasing = bool(rng.integers(2))

        def sample_y():
            u = np.sqrt(rng.uniform())
            return depth * (u if increasing else 1 - u)

        count = _feature_count(kind, pixel_nm, rng.uniform(0.5, 2.0))
        _stamp_features(surface, kind, pixel_nm, rng, count, sample_y)
    elif name == "composite_split":
        first, second = rng.choice(len(kinds), 2, replace=False)
        upper, lower = kinds[int(first)], kinds[int(second)]
        cut = rng.uniform(150, 900) * pixel_nm
        upper_count = max(1, int(_feature_count(upper, pixel_nm, 1.0) * cut / depth))
        lower_count = max(1, int(_feature_count(lower, pixel_nm, 1.0) * (depth - cut) / depth))
        _stamp_features(surface, upper, pixel_nm, rng, upper_count, lambda: rng.uniform(0, cut))
        _stamp_features(surface, lower, pixel_nm, rng, lower_count, lambda: rng.uniform(cut, depth))
    elif name == "composite_entering":
        base = ("beads", "linear_fibers", "circular_fibers", "pores")[int(rng.integers(4))]
        count = _feature_count(base, pixel_nm, rng.uniform(0.3, 1.0))
        _stamp_features(surface, base, pixel_nm, rng, count, lambda: rng.uniform(0, depth))
        bacteria = int(rng.integers(1, 4))
        _stamp_features(
            surface, "bacteria", pixel_nm, rng, bacteria, lambda: rng.uniform(200 * pixel_nm, depth)
        )
    else:
        raise ValueError(f"unknown composite scene {name!r}")
    return surface


def transform_surface(surface: np.ndarray, transforms: dict) -> np.ndarray:
    """Mirror, shift (padding with flat substrate) and scale a surface before it is imaged."""
    surface = np.asarray(surface, np.float32)
    if transforms.get("mirror_x"):
        surface = surface[:, ::-1]
    if transforms.get("mirror_y"):
        surface = surface[::-1, :]
    shift = int(transforms.get("shift_x_px", 0))
    if shift:
        shifted = np.zeros_like(surface)
        if shift > 0:
            shifted[:, shift:] = surface[:, :-shift]
        else:
            shifted[:, :shift] = surface[:, -shift:]
        surface = shifted
    scale = float(transforms.get("height_scale", 1.0))
    if scale != 1.0:
        surface = surface * np.float32(scale)
    return np.ascontiguousarray(surface, dtype=np.float32)


def _surface(spec: dict) -> np.ndarray:
    from simulator.surfaces import generate_surface

    pixel_nm = spec["pixel_size_nm"]
    scene = spec.get("scene") or {
        "type": "analytic",
        "kind": spec["surface_kind"],
        "surface_seed": spec["surface_seed"],
    }
    if scene["type"] == "analytic":
        surface = generate_surface(
            scene["kind"], seed=scene["surface_seed"], pixel_size_nm=pixel_nm
        )
    elif scene["type"] == "composite":
        surface = composite_surface(scene["name"], scene["surface_seed"], pixel_nm)
    elif scene["type"] == "external":
        from carter.data.external import external_surface

        surface = external_surface(scene)
    else:
        raise ValueError(f"unsupported scene type {scene['type']!r}")
    if "transforms" in spec:
        surface = transform_surface(surface, spec["transforms"])
    return surface


def simulate(spec: dict) -> tuple[dict, dict]:
    """Simulate one scan; return its arrays and its label."""
    from simulator.tips import CLASSES as TIP_CLASSES
    from simulator.tips import TipState, hold_tip_state, sample_tip_schedule
    from simulator.twin import sample_confounders, sample_line_rate_hz, simulate_scan

    pixel_nm = spec["pixel_size_nm"]
    cls = spec["degradation_class"]
    surface = _surface(spec)
    schedule, tip_meta = sample_tip_schedule(
        TIP_CLASSES[cls], seed=spec["tip_seed"], pixel_size_nm=pixel_nm, n_lines=N_LINES
    )
    late_start = late_start_line(spec, int(tip_meta["onset_line"]))
    if late_start:
        surface = flat_before(surface, late_start)
    confounders = sample_confounders(spec["seed"])
    line_rate = sample_line_rate_hz(spec["seed"], pixel_nm)
    imaging = {"confounders": confounders, "line_rate_hz": line_rate}
    scan = simulate_scan(surface, schedule, pixel_nm, seed=spec["seed"], **imaging)

    if cls > 0:
        intact_tip = hold_tip_state(TipState(), N_LINES)
        intact = simulate_scan(surface, intact_tip, pixel_nm, seed=spec["seed"], **imaging)
        change = scan["ideal"].astype(np.float64) - intact["ideal"]
        change_max = np.abs(change).max(axis=1)
        change_l2 = np.sqrt((change * change).sum(axis=1))
    else:
        change_max = np.zeros(N_LINES)
        change_l2 = np.zeros(N_LINES)
    visible = np.flatnonzero(change_max > VISIBLE_CHANGE_NM)

    arrays = {
        "height_trace": scan["height_trace"],
        "height_retrace": scan["height_retrace"],
        "reff": labels.radius_from_schedule(schedule).astype(np.float32),
        "d_max": change_max.astype(np.float32),
        "d_l2": change_l2.astype(np.float32),
    }
    label = dict(spec)
    label.update(
        onset_line=int(tip_meta["onset_line"]),
        tip_params=tip_meta["tip_params"],
        line_rate_hz=line_rate,
        confounders={key: getattr(confounders, key) for key in confounders.__dataclass_fields__},
        first_observable_line=int(visible[0]) if visible.size else -1,
        max_abs_D_nm=float(change_max.max()),
        late_start_effective=late_start,
        surface_sha256=hashlib.sha256(np.ascontiguousarray(surface).tobytes()).hexdigest(),
    )
    return arrays, label


def replay_release_entry(entry: dict) -> tuple[dict, dict]:
    """Rebuild one analytic scan from a manifest entry in the organizers' release format.

    The entry already holds every random draw (surface seed, tip parameters, confounders, line
    rate and noise seed), so the simulator reproduces the scan exactly. The label is returned in
    this package's format, with the scene stored as ``surface_kind``.
    """
    from simulator.surfaces import generate_surface
    from simulator.tips import CLASSES as TIP_CLASSES
    from simulator.tips import tip_schedule
    from simulator.twin import Confounders, simulate_scan

    if entry["sample_source"] != "analytic":
        raise ValueError(f"{entry['scan_id']}: only analytic scenes can be replayed")
    pixel_nm = entry["pixel_size_nm"]
    surface = generate_surface(
        entry["sample_category"], seed=entry["surface_seed"], pixel_size_nm=pixel_nm
    )
    schedule = tip_schedule(
        TIP_CLASSES[entry["degradation_class"]],
        entry["onset_line"],
        n_lines=N_LINES,
        **entry["tip_params"],
    )
    scan = simulate_scan(
        surface,
        schedule,
        pixel_nm,
        seed=entry["seed"],
        confounders=Confounders(**entry["confounders"]),
        line_rate_hz=entry["line_rate_hz"],
    )
    arrays = {"height_trace": scan["height_trace"], "height_retrace": scan["height_retrace"]}
    return arrays, dict(entry, surface_kind=entry["sample_category"])


def cache_arrays(trace, retrace, warmup: int) -> dict:
    """Preprocess a scan into the float16 cache format used for classifier training."""
    scan = preprocess_scan(trace, retrace, warmup)
    return {
        "trace": scan["trace"].astype(np.float16),
        "retrace": scan["retrace"].astype(np.float16),
        "offs": np.stack([scan["off_trace"], scan["off_retrace"]], 1).astype(np.float32),
        "sigma": np.asarray(scan["sigma"], np.float32),
    }


def _write_scan(job) -> dict:
    spec, folder, cache_only, warmup = job
    target = Path(folder) / f"{spec['scan_id']}.npz"
    label_file = target.with_suffix(".json")
    if target.exists() and label_file.exists():
        return json.loads(label_file.read_text())
    arrays, label = simulate(spec)
    partial = target.with_name(target.name + ".partial.npz")
    if cache_only:
        cached = cache_arrays(arrays["height_trace"], arrays["height_retrace"], warmup)
        np.savez_compressed(partial, **cached, reff=arrays["reff"])
    else:
        np.savez(partial, **arrays)
    os.replace(partial, target)
    label_file.write_text(json.dumps(label))
    return label


def build_set(
    specs: list[dict], folder: Path, workers: int = 8, cache_only: bool = False, warmup: int = 32
) -> list[dict]:
    """Simulate every spec into ``folder`` and write its manifest.

    Finished scans are skipped, so an interrupted build can be resumed. With ``cache_only`` the
    raw images are not kept, only the preprocessed float16 copy used to train the classifier.
    """
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(spec, str(folder), cache_only, warmup) for spec in specs]
    context = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        labels_ = list(pool.map(_write_scan, jobs, chunksize=2))
    (folder / "manifest.json").write_text(json.dumps(labels_))
    return labels_


def _rebuild(job) -> bool:
    entry, path = job
    path = Path(path)
    if path.exists():
        return False
    arrays, _ = replay_release_entry(entry)
    partial = path.with_name(path.name + ".partial.npz")
    np.savez(partial, **arrays)
    os.replace(partial, path)
    return True


def rebuild_images(records, workers: int = 8) -> int:
    """Write the missing image files of release-format records; return how many were written.

    Training reads each scan many times, so rebuilding the images once is much faster than
    rebuilding them on every read.
    """
    jobs = [(r.replay_entry, str(r.path)) for r in records if r.replay_entry is not None]
    if not jobs:
        return 0
    Path(jobs[0][1]).parent.mkdir(parents=True, exist_ok=True)
    context = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        return sum(pool.map(_rebuild, jobs, chunksize=2))
