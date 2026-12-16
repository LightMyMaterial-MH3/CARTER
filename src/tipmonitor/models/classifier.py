"""Whole-scan damage classifier, run once when the last line has arrived.

An AFM image is the surface dilated by the tip, so a tip change prints on feature flanks. The
classes differ in kernel shape and in time course: blunting ramps up the radius over tens to
hundreds of lines, a fracture is a step, a double tip adds shifted ghost copies, and debris adds a
large lopsided kernel. The model therefore keeps full lateral resolution and both channels:

1. A 2-D CNN turns each band of four lines into a token (256 tokens per scan).
2. Each token is standardized against tokens 8 to 24 (lines 32 to 99), which are always imaged by
   the intact tip because damage starts at line 103 or later.
3. A bidirectional GRU reads the tokens, and three heads give the scan's class, a per-token damage
   logit and a per-token log tip radius.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

LINES_PER_TOKEN = 4
REFERENCE_TOKENS = (8, 25)
SIDE_FEATURES = 6
CONV_STAGES = (((5, 7), (1, 2)), ((3, 5), (2, 2)), ((3, 5), (2, 2)), ((3, 3), (1, 2)))
INPUT_CHANNELS = 6
NUM_CLASSES = 5


def image_channels(trace, retrace):
    """Build the six input channels from levelled rows (B, T, W).

    The channels are the compressed trace and retrace heights, their line to line differences, the
    compressed pointwise minimum (the contact image, since parachuting only raises heights) and the
    compressed trace minus retrace.
    """
    x = torch.stack([torch.nan_to_num(trace), torch.nan_to_num(retrace)], 1)
    heights = torch.asinh(x / 2.0)
    dy = torch.diff(x, dim=2, prepend=x[:, :, :1])
    contact = torch.asinh(x.amin(1, keepdim=True) / 2.0)
    disagreement = torch.asinh((x[:, :1] - x[:, 1:]) / 0.5)
    return torch.cat([heights, torch.asinh(dy / 0.5), contact, disagreement], 1)


def side_features(offsets, sigma):
    """Per-line scalars from the levelling offsets (B, T, 2) and noise estimate (B, T).

    Every damage class raises the whole line a little, which shows in the offset increments.
    """
    rise = torch.asinh(torch.diff(offsets, dim=1, prepend=offsets[:, :1]) / 0.5)
    drift = torch.asinh((offsets - offsets[:, :1]) / 5.0)
    noise = torch.log(sigma + 1e-3)[..., None]
    return torch.cat([rise, drift, noise, (rise[..., :1] - rise[..., 1:]).abs()], -1)


class ScanClassifier(nn.Module):
    """Classify a whole preprocessed scan and estimate the tip radius along it."""

    def __init__(
        self,
        widths: tuple[int, ...] = (24, 32, 48, 64),
        d: int = 128,
        h: int = 96,
        gru_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.config = {
            "widths": tuple(widths),
            "d": d,
            "h": h,
            "gru_layers": gru_layers,
            "dropout": dropout,
        }
        layers, channels = [], INPUT_CHANNELS
        for ((ky, kx), (sy, sx)), width in zip(CONV_STAGES, widths, strict=True):
            layers += [
                nn.Conv2d(channels, width, (ky, kx), stride=(sy, sx), padding=(ky // 2, kx // 2)),
                nn.GroupNorm(4, width),
                nn.GELU(),
            ]
            channels = width
        self.cnn = nn.Sequential(*layers)
        self.side_mlp = nn.Sequential(nn.Linear(2 * SIDE_FEATURES, 32), nn.GELU())
        self.mix = nn.Sequential(nn.Linear(2 * channels + 32, d), nn.GELU(), nn.Linear(d, d))
        self.film = nn.Linear(1, 2 * d)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.norm = nn.LayerNorm(d)
        self.gru = nn.GRU(
            3 * d,
            h,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )
        k = 2 * h
        self.tok_det = nn.Linear(k, 1)
        self.tok_rad = nn.Linear(k, 1)
        self.att = nn.Linear(k, 1)
        self.head = nn.Sequential(
            nn.Linear(3 * k + 1, k), nn.GELU(), nn.Dropout(dropout), nn.Linear(k, NUM_CLASSES)
        )

    def _tokens(self, trace, retrace, pixel_size, offsets, sigma):
        B = trace.shape[0]
        features = self.cnn(image_channels(trace, retrace))
        tokens = torch.cat([features.mean(-1), features.amax(-1)], 1).transpose(1, 2)
        n = tokens.shape[1]
        side = side_features(offsets, sigma)[:, : n * LINES_PER_TOKEN]
        side = side.reshape(B, n, LINES_PER_TOKEN, SIDE_FEATURES)
        side = torch.cat([side.mean(2), side.abs().amax(2)], -1)
        tokens = self.mix(torch.cat([tokens, self.side_mlp(side)], -1))
        log_px = torch.log(pixel_size).view(B, 1, 1)
        gain, bias = self.film(log_px.expand(B, n, 1)).chunk(2, -1)
        return self.norm(tokens * (1 + gain) + bias), log_px

    def forward(self, trace, retrace, pixel_size, offsets, sigma):
        """Classify whole scans.

        Parameters
        ----------
        trace, retrace : Tensor
            Levelled rows, (B, T, W).
        pixel_size : Tensor
            Pixel size in nm, (B,).
        offsets, sigma : Tensor
            Levelling offsets (B, T, 2) and noise estimate (B, T) from the preprocessing.

        Returns
        -------
        dict
            ``cls`` (B, 5) class logits, ``tok_det`` (B, T / 4) damage logits per token and
            ``tok_rlog`` (B, T / 4) log of radius / 2 nm per token.
        """
        tokens, log_px = self._tokens(trace, retrace, pixel_size, offsets, sigma)
        reference = tokens[:, REFERENCE_TOKENS[0] : REFERENCE_TOKENS[1]]
        mean, spread = reference.mean(1, keepdim=True), reference.std(1, keepdim=True) + 0.1
        dz = (tokens - mean) / spread
        z, _ = self.gru(torch.cat([tokens, dz.clamp(-10, 10), torch.log1p(dz.abs())], -1))

        weights = torch.softmax(self.att(z)[..., 0], -1)
        pooled = torch.cat(
            [(weights[..., None] * z).sum(1), z.mean(1), z.amax(1), log_px.view(-1, 1)], -1
        )
        return {
            "cls": self.head(pooled),
            "tok_det": self.tok_det(z)[..., 0],
            "tok_rlog": self.tok_rad(z)[..., 0],
        }

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> ScanClassifier:
        """Load a trained model, including checkpoints written by the hackathon code."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        config = checkpoint["model_cfg"]
        if "width" in config:
            config = _convert_hackathon_config(config)
        model = cls(**config)
        model.load_state_dict(checkpoint["state_dict"])
        return model.eval()


def _convert_hackathon_config(config: dict) -> dict:
    if config.get("chans") != INPUT_CHANNELS or not config.get("ref", True):
        raise ValueError(f"only the six-channel model with a scan reference is supported: {config}")
    return {
        "widths": tuple(config["width"]),
        "d": config["d"],
        "h": config["h"],
        "gru_layers": config.get("layers", 2),
        "dropout": config["dropout"],
    }


def classification_loss(outputs, batch, w_damage=0.5, w_radius=0.2, label_smoothing=0.05):
    """Training loss: class cross-entropy plus masked token damage and token radius terms.

    ``batch["cls_weight"]`` switches the class term off for damaged scans whose change never shows.
    """
    per_scan = F.cross_entropy(
        outputs["cls"], batch["cls"], label_smoothing=label_smoothing, reduction="none"
    )
    weight = batch["cls_weight"]
    class_term = (per_scan * weight).sum() / weight.sum().clamp_min(1.0)

    mask = batch["tok_mask"]
    bce = F.binary_cross_entropy_with_logits(outputs["tok_det"], batch["tok_det"], reduction="none")
    damage_term = (bce * mask).sum() / mask.sum().clamp_min(1.0)

    radius_mask = batch["radius_known"][:, None].expand_as(outputs["tok_rlog"])
    squared = (outputs["tok_rlog"] - batch["tok_rlog"]) ** 2
    radius_term = (squared * radius_mask).sum() / radius_mask.sum().clamp_min(1.0)

    total = class_term + w_damage * damage_term + w_radius * radius_term
    parts = {
        "class": float(class_term.detach()),
        "damage": float(damage_term.detach()),
        "radius": float(radius_term.detach()),
    }
    return total, parts
