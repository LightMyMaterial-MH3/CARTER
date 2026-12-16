"""PyTorch datasets for training and batch prediction.

Both datasets run the same causal preprocessing as the detectors, so the models see in training
exactly what they see when a scan streams in.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from tipmonitor.data import labels
from tipmonitor.data.augment import augment_preprocessed, augment_raw
from tipmonitor.data.preprocess import preprocess_scan
from tipmonitor.data.records import ScanRecord
from tipmonitor.data.simulation import cache_arrays

FIRST_POSSIBLE_ONSET = 103
DEFAULT_SENSOR_NOISE_NM = 0.05


def _rng(seed: int, index: int) -> np.random.Generator:
    # The torch draw differs between epochs and DataLoader workers, so augmentations do too.
    return np.random.default_rng([seed, index, int(torch.randint(0, 2**31 - 1, ()))])


class StreamScans(Dataset):
    """Whole scans with per-line targets for the stream model.

    Parameters
    ----------
    records : list of ScanRecord
        The scans.
    data_settings : dict
        The ``augment``, ``labels`` and ``preprocess`` sections of configs/data.yaml.
    train : bool
        Apply random augmentations.
    seed : int
        Seed of the augmentations.
    """

    def __init__(self, records: list[ScanRecord], data_settings: dict, train=False, seed=0):
        self.records = list(records)
        self.augment = data_settings["augment"]
        self.snr_clip = data_settings["labels"]["snr_clip"]
        self.warmup = data_settings["preprocess"]["warmup"]
        self.train, self.seed = train, seed

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        trace, retrace = record.images()
        if self.train:
            confounders = record.meta.get("confounders", {})
            sigma_now = float(confounders.get("sensor_noise_nm", DEFAULT_SENSOR_NOISE_NM))
            rng = _rng(self.seed, index)
            trace, retrace = augment_raw(trace, retrace, record.cls, sigma_now, rng, self.augment)
        scan = preprocess_scan(trace, retrace, self.warmup)

        targets = record.line_targets()
        weights = labels.line_weights(
            targets, record.change_l2(), float(scan["sigma"][-1]), self.snr_clip
        )
        n = len(targets)
        y = np.arange(n)
        damaged = (targets == 1).astype(np.float32)
        first_damaged = int(np.flatnonzero(targets == 1)[0]) if damaged.any() else n
        must_stay_silent = (y >= FIRST_POSSIBLE_ONSET) & ((record.cls == 0) | (y < record.onset))
        radius = record.stored_radius()
        radius_known = np.isfinite(radius) & (radius > 0)
        log_radius = np.log(np.where(radius_known, radius, 2.0) / 2.0)
        offsets = np.stack([scan["off_trace"], scan["off_retrace"]], 1)
        log_radius = np.where(radius_known, log_radius, 0).astype(np.float32)
        line_cls = np.where(damaged > 0, record.cls - 1, -1).astype(np.int64)

        return {
            "trace": torch.from_numpy(np.ascontiguousarray(scan["trace"], np.float32)),
            "retrace": torch.from_numpy(np.ascontiguousarray(scan["retrace"], np.float32)),
            "offsets": torch.from_numpy(offsets.astype(np.float32)),
            "sigma": torch.from_numpy(np.asarray(scan["sigma"], np.float32)),
            "pixel_size": torch.tensor(float(record.pixel_nm)),
            "onset": torch.tensor(record.onset),
            "scan_cls": torch.tensor(record.cls),
            "damaged": torch.from_numpy(damaged),
            "known": torch.from_numpy((targets != labels.IGNORE).astype(np.float32)),
            "silent": torch.from_numpy(must_stay_silent.astype(np.float32)),
            "weight": torch.from_numpy(weights),
            "since_visible": torch.from_numpy(np.maximum(y - first_damaged, 0).astype(np.float32)),
            "log_radius": torch.from_numpy(log_radius),
            "radius_known": torch.from_numpy(radius_known.astype(np.float32)),
            "line_cls": torch.from_numpy(line_cls),
        }


def cache_path(cache_root: Path, record: ScanRecord) -> Path:
    """Location of a scan's preprocessed float16 copy."""
    return cache_root / record.origin.replace(":", "_") / f"{record.scan_id}.npz"


class ClassifierScans(Dataset):
    """Whole preprocessed scans with scan-level and token targets for the classifier.

    Training reads float16 preprocessed copies from ``cache_root`` and writes any that are
    missing. Without a cache root the scans are preprocessed on the fly at full precision, as the
    detector does.

    Parameters
    ----------
    records : list of ScanRecord
        The scans.
    augment : dict or None
        ``p_mirror`` and ``p_noise`` for training; None for no augmentation.
    cache_root : Path or None
        Folder of the preprocessed copies.
    ignore_invisible_damage : bool
        Give no class loss to damaged scans whose change never becomes visible.
    seed : int
        Seed of the augmentations.
    warmup : int
        Preprocessing warmup.
    """

    def __init__(
        self,
        records: list[ScanRecord],
        augment: dict | None = None,
        cache_root: Path | None = None,
        ignore_invisible_damage: bool = False,
        seed: int = 0,
        warmup: int = 32,
    ):
        self.records = list(records)
        self.augment, self.cache_root = augment, cache_root
        self.ignore_invisible_damage = ignore_invisible_damage
        self.seed, self.warmup = seed, warmup

    def __len__(self) -> int:
        return len(self.records)

    def _load(self, record: ScanRecord) -> dict:
        if self.cache_root is None:
            scan = preprocess_scan(*record.images(), self.warmup)
            offsets = np.stack([scan["off_trace"], scan["off_retrace"]], 1)
            return {
                "trace": scan["trace"],
                "retrace": scan["retrace"],
                "offsets": offsets.astype(np.float32),
                "sigma": np.asarray(scan["sigma"], np.float32),
            }
        path = cache_path(self.cache_root, record)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(".partial.npz")
            np.savez_compressed(partial, **cache_arrays(*record.images(), self.warmup))
            partial.replace(path)
        with np.load(path) as z:
            return {
                "trace": z["trace"].astype(np.float32),
                "retrace": z["retrace"].astype(np.float32),
                "offsets": z["offs"].astype(np.float32),
                "sigma": z["sigma"].astype(np.float32),
            }

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        scan = self._load(record)
        if self.augment is not None:
            scan = augment_preprocessed(
                scan,
                record.cls,
                _rng(self.seed, index),
                self.augment["p_mirror"],
                self.augment["p_noise"],
            )
        radius = np.asarray(record.radius(), np.float64)
        radius_known = bool(np.all(np.isfinite(radius)) and np.all(radius > 0))
        if not radius_known:
            radius = np.full(labels.N_LINES, labels.NOMINAL_RADIUS_NM)
        damage, mask, log_radius = labels.token_targets(
            record.cls, record.onset, record.first_visible, radius
        )
        invisible = record.cls > 0 and record.first_visible < 0
        class_weight = 0.0 if (self.ignore_invisible_damage and invisible) else 1.0
        return {
            "trace": torch.from_numpy(np.ascontiguousarray(scan["trace"])),
            "retrace": torch.from_numpy(np.ascontiguousarray(scan["retrace"])),
            "offsets": torch.from_numpy(np.ascontiguousarray(scan["offsets"])),
            "sigma": torch.from_numpy(np.ascontiguousarray(scan["sigma"])),
            "pixel_size": torch.tensor(float(record.pixel_nm)),
            "cls": torch.tensor(record.cls),
            "cls_weight": torch.tensor(class_weight),
            "tok_det": torch.from_numpy(damage),
            "tok_mask": torch.from_numpy(mask),
            "tok_rlog": torch.from_numpy(log_radius),
            "radius_known": torch.tensor(float(radius_known)),
            "index": torch.tensor(index),
        }
