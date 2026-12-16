"""Train the whole-scan classifier from cached preprocessed scans."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from tipmonitor.config import DataConfig
from tipmonitor.data.datasets import ClassifierScans
from tipmonitor.data.sets import training_records
from tipmonitor.models.classifier import ScanClassifier, classification_loss
from tipmonitor.training.common import JsonLog, seed_everything, to_device, warmup_cosine

MAX_WARMUP_STEPS = 100


def _forward(model, batch, device):
    on_gpu = torch.device(device).type == "cuda"
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=on_gpu):
        outputs = model(
            batch["trace"], batch["retrace"], batch["pixel_size"], batch["offsets"], batch["sigma"]
        )
    return {key: value.float() for key, value in outputs.items()}


@torch.no_grad()
def evaluate_holdout(model, loader, device) -> dict:
    """Hold-out accuracy over five classes, accuracy among damaged scans, and log loss."""
    model.eval()
    probabilities, classes = [], []
    for batch in loader:
        batch = to_device(batch, device)
        probabilities.append(torch.softmax(_forward(model, batch, device)["cls"], -1).cpu().numpy())
        classes.append(batch["cls"].cpu().numpy())
    model.train()
    p, y = np.concatenate(probabilities), np.concatenate(classes)
    damaged = y > 0
    result = {
        "accuracy": float((p.argmax(1) == y).mean()),
        "log_loss": float(-np.log(p[np.arange(len(y)), y] + 1e-9).mean()),
    }
    if damaged.any():
        result["damage_type_accuracy"] = float((p[damaged, 1:].argmax(1) + 1 == y[damaged]).mean())
    return result


def train_classifier(data_config: DataConfig, config: dict, out: Path, seed: int = 0) -> Path:
    """Train one classifier and return the path of its checkpoint.

    Parameters
    ----------
    data_config : DataConfig
        The data configuration; its cache folder holds the preprocessed copies.
    config : dict
        The contents of configs/classifier.yaml.
    out : Path
        Output folder for ``model.pt`` and ``log.jsonl``.
    seed : int
        Seed of initialization, data order and augmentation.
    """
    seed_everything(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    settings = config["train"]
    fit, holdout = training_records(data_config, settings["sets"], settings["holdout_fraction"])
    if settings.get("limit"):
        fit, holdout = fit[: settings["limit"]], holdout[: settings["limit"]]
    cache = data_config.path("cache")
    warmup = data_config.warmup

    train_set = ClassifierScans(
        fit,
        augment=data_config.raw["augment"],
        cache_root=cache,
        ignore_invisible_damage=settings["ignore_invisible_damage"],
        seed=seed,
        warmup=warmup,
    )
    workers = settings["workers"]
    train_loader = DataLoader(
        train_set,
        batch_size=settings["batch"],
        shuffle=True,
        drop_last=True,
        num_workers=workers,
        persistent_workers=workers > 0,
        pin_memory=device == "cuda",
    )
    holdout_loader = DataLoader(
        ClassifierScans(holdout, cache_root=cache, warmup=warmup),
        batch_size=settings["batch"],
        num_workers=workers,
    )

    model = ScanClassifier(**config["model"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"]
    )
    accumulate = settings["accumulate"]
    steps = settings["epochs"] * (len(train_loader) // accumulate)
    schedule = warmup_cosine(optimizer, min(MAX_WARMUP_STEPS, steps // 10), steps)

    out.mkdir(parents=True, exist_ok=True)
    log = JsonLog(out / "log.jsonl")
    log.write({"fit_scans": len(fit), "holdout_scans": len(holdout), "seed": seed})
    start = time.time()
    model.train()
    for epoch in range(settings["epochs"]):
        totals: dict[str, float] = {}
        for i, batch in enumerate(train_loader):
            batch = to_device(batch, device)
            loss, terms = classification_loss(_forward(model, batch, device), batch)
            (loss / accumulate).backward()
            for key, value in terms.items():
                totals[key] = totals.get(key, 0.0) + value
            if (i + 1) % accumulate == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                schedule.step()
        batches = max(len(train_loader), 1)
        log.write(
            {
                "epoch": epoch,
                **{key: value / batches for key, value in totals.items()},
                **evaluate_holdout(model, holdout_loader, device),
            }
        )

    checkpoint = out / "model.pt"
    torch.save(
        {
            "model_cfg": model.config,
            "state_dict": model.state_dict(),
            "seed": seed,
            "train_sets": settings["sets"],
            "minutes": round((time.time() - start) / 60, 1),
        },
        checkpoint,
    )
    return checkpoint
