"""Train the whole-scan classifier from cached preprocessed scans.

Three optional settings serve fine-tuning: ``init_checkpoint`` starts from a trained classifier
(``{seed}`` in the path is replaced by the seed, so each seed starts from its own classifier),
``mix`` or ``weights`` draw each epoch with fixed shares instead of uniformly (see
:func:`carter.training.common.training_data`; ``epoch_scans`` then sets the draws per epoch),
and ``save_epochs`` also keeps the model after the listed epochs, counted from 1, as
``epoch_XX.pt``.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from carter.config import DataConfig
from carter.data.datasets import ClassifierScans
from carter.models.classifier import ScanClassifier, classification_loss
from carter.training.common import (
    JsonLog,
    seed_everything,
    to_device,
    training_data,
    warmup_cosine,
)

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
    fit, holdout, weights = training_data(data_config, settings)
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
    sampling = {"shuffle": True}
    if weights is not None:
        order = torch.Generator().manual_seed(seed)
        weights = torch.tensor(weights, dtype=torch.double)
        draws = int(settings.get("epoch_scans") or len(fit))
        sampling = {"sampler": WeightedRandomSampler(weights, draws, generator=order)}
    train_loader = DataLoader(
        train_set,
        batch_size=settings["batch"],
        drop_last=True,
        num_workers=workers,
        persistent_workers=workers > 0,
        pin_memory=device == "cuda",
        **sampling,
    )
    holdout_loader = DataLoader(
        ClassifierScans(holdout, cache_root=cache, warmup=warmup),
        batch_size=settings["batch"],
        num_workers=workers,
    )

    if settings.get("init_checkpoint"):
        initial = data_config.root / settings["init_checkpoint"].format(seed=seed)
        model = ScanClassifier.from_checkpoint(initial).train().to(device)
    else:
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
        if epoch + 1 in settings.get("save_epochs", []):
            torch.save(_checkpoint(model, settings, seed, start), out / f"epoch_{epoch + 1:02d}.pt")

    checkpoint = out / "model.pt"
    torch.save(_checkpoint(model, settings, seed, start), checkpoint)
    return checkpoint


def _checkpoint(model, settings: dict, seed: int, start: float) -> dict:
    return {
        "model_cfg": model.config,
        "state_dict": model.state_dict(),
        "seed": seed,
        "train_sets": settings.get("sets"),
        "init_checkpoint": (settings.get("init_checkpoint") or "").format(seed=seed) or None,
        "mix": settings.get("mix"),
        "weights": settings.get("weights"),
        "minutes": round((time.time() - start) / 60, 1),
    }
