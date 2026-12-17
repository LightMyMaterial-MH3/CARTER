"""Train the stream model.

The hold-out (a fixed hash of base surfaces) is monitored only: the last checkpoint is kept, never
the best one, so the hold-out stays unbiased. The 40 public clean scans are never used here,
because they set the official threshold.

Two optional settings serve fine-tuning: ``init_checkpoint`` starts from a trained model, and
``mix`` or ``weights`` draw each batch with fixed shares instead of uniformly
(:func:`carter.training.common.training_data`).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from carter.config import DataConfig
from carter.data.datasets import FIRST_POSSIBLE_ONSET, StreamScans
from carter.models.losses import stream_loss
from carter.models.stream import StreamModel
from carter.training.common import (
    JsonLog,
    seed_everything,
    to_device,
    training_data,
    warmup_cosine,
)

CLEAN_ALARMS_ALLOWED = 2


def _scores(model, batch):
    return model(
        batch["trace"], batch["retrace"], batch["pixel_size"], batch["offsets"], batch["sigma"]
    )


@torch.no_grad()
def evaluate_holdout(model, loader, device, loss_weights: dict) -> dict:
    """Hold-out loss and mean alarm latency at the threshold that lets two clean scans fire.

    A missed or premature alarm counts as the rest of the scan after the onset.
    """
    model.eval()
    losses, clean_peaks, damaged_scans = [], [], []
    for batch in loader:
        batch = to_device(batch, device)
        outputs = _scores(model, batch)
        losses.append(stream_loss(outputs, batch, **loss_weights)[0].item())
        p = torch.sigmoid(outputs["logit"])
        p[:, :FIRST_POSSIBLE_ONSET] = 0
        for scores, cls, onset in zip(
            p.cpu().numpy(), batch["scan_cls"], batch["onset"], strict=True
        ):
            if int(cls) == 0:
                clean_peaks.append(scores.max())
            elif int(onset) >= 0:
                damaged_scans.append((scores, int(onset)))
    model.train()

    result = {"holdout_loss": float(np.mean(losses))}
    if len(clean_peaks) > CLEAN_ALARMS_ALLOWED and damaged_scans:
        tau = float(np.nextafter(sorted(clean_peaks, reverse=True)[CLEAN_ALARMS_ALLOWED], np.inf))
        latencies = []
        for scores, onset in damaged_scans:
            hits = np.flatnonzero(scores >= tau)
            on_time = hits.size and hits[0] >= onset
            latencies.append(hits[0] - onset if on_time else len(scores) - onset)
        result["holdout_latency"] = float(np.mean(latencies))
    return result


def train_stream(data_config: DataConfig, config: dict, out: Path, seed: int = 0) -> Path:
    """Train one stream model and return the path of its checkpoint.

    Parameters
    ----------
    data_config : DataConfig
        The data configuration.
    config : dict
        The contents of configs/stream.yaml.
    out : Path
        Output folder for ``model.pt`` and ``log.jsonl``.
    seed : int
        Seed of initialization, data order and augmentation.
    """
    seed_everything(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    settings = config["train"]
    fit, holdout, weights = training_data(data_config, settings)

    workers = settings["workers"]
    order = torch.Generator().manual_seed(seed)
    sampling = {"shuffle": True}
    if weights is not None:
        draws = settings["steps"] * settings["batch"]
        weights = torch.tensor(weights, dtype=torch.double)
        sampling = {"sampler": WeightedRandomSampler(weights, draws, generator=order)}
    train_loader = DataLoader(
        StreamScans(fit, data_config.raw, train=True, seed=seed),
        batch_size=settings["batch"],
        drop_last=True,
        generator=order,
        num_workers=workers,
        persistent_workers=workers > 0,
        **sampling,
    )
    holdout_loader = DataLoader(
        StreamScans(holdout, data_config.raw),
        batch_size=settings["batch"],
        num_workers=workers,
    )

    if settings.get("init_checkpoint"):
        model = StreamModel.from_checkpoint(data_config.root / settings["init_checkpoint"]).train()
        model = model.to(device)
    else:
        model = StreamModel(**config["model"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"]
    )
    steps = settings["steps"]
    schedule = warmup_cosine(optimizer, settings["warmup_steps"], steps)
    loss_weights = config["loss"]

    out.mkdir(parents=True, exist_ok=True)
    log = JsonLog(out / "log.jsonl")
    log.write({"fit_scans": len(fit), "holdout_scans": len(holdout), "seed": seed})
    step, start = 0, time.time()
    if settings.get("init_checkpoint"):
        # the starting point: equals the initial model's hold-out loss, so the checkpoint loaded
        log.write({"step": 0, **evaluate_holdout(model, holdout_loader, device, loss_weights)})
    while step < steps:
        for batch in train_loader:
            batch = to_device(batch, device)
            loss, terms = stream_loss(_scores(model, batch), batch, **loss_weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["grad_clip"])
            optimizer.step()
            schedule.step()
            step += 1
            if step % 25 == 0:
                log.write({"step": step, "loss": loss.item(), **terms})
            if step % 500 == 0 or step == steps:
                log.write(
                    {"step": step, **evaluate_holdout(model, holdout_loader, device, loss_weights)}
                )
            if step >= steps:
                break

    checkpoint = out / "model.pt"
    torch.save(
        {
            "model_cfg": model.config,
            "state_dict": model.state_dict(),
            "seed": seed,
            "train_sets": settings.get("sets"),
            "init_checkpoint": settings.get("init_checkpoint"),
            "mix": settings.get("mix"),
            "weights": settings.get("weights"),
            "minutes": round((time.time() - start) / 60, 1),
        },
        checkpoint,
    )
    return checkpoint
