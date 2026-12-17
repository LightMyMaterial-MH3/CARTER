"""Streaming tip-change detector.

For every received line the model outputs a damage logit, the log tip radius and four damage
class logits. It has three parts:

1. :class:`PatchEncoder` turns the newest lines into one embedding. A small 2-D CNN sees the last
   seven lines of trace and retrace, each in its own scan direction, so a tip change, which shows in
   both channels, is told apart from features that show in one.
2. :class:`LaggedReference` compares that embedding with the same scan's earlier lines. The
   question asked is "is the tip still the one that imaged lines y - 575 to y - 64?".
3. :class:`GRUBlock` accumulates the evidence over time.

Every part works on a whole scan at once (training) and one line at a time (detection), and both
paths give the same numbers.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

FIRST_POSSIBLE_ONSET = 103
SIDE_FEATURES = 4
CONV_KERNELS = ((3, 7), (3, 5), (3, 5), (1, 3))
CONV_WIDTHS = (16, 32, 48, 64)


def line_inputs(trace, retrace, offsets, sigma, previous=None):
    """Turn levelled rows into encoder inputs.

    Parameters
    ----------
    trace, retrace : Tensor
        Levelled rows, shaped (B, T, W) for a whole scan or (B, W) for one line.
    offsets : Tensor
        Levelling offsets of trace and retrace, (B, T, 2) or (B, 2).
    sigma : Tensor
        Noise estimate, (B, T) or (B,).
    previous : tuple or None
        For one line, the (rows, offsets) of the line before, or None on the first line. Leave it
        None for a whole scan.

    Returns
    -------
    heights, differences : Tensor
        Compressed heights and line to line differences, shaped (..., 2, W). Branch 0 is the
        trace, branch 1 the retrace flipped into its own scan direction.
    side : Tensor
        Four scalars per line: the smallest and largest offset rise and noise over both branches.
    state : tuple
        The (rows, offsets) to pass as ``previous`` with the next line.
    """
    rows = torch.stack([torch.nan_to_num(trace), torch.nan_to_num(retrace).flip(-1)], dim=-2)
    offsets = offsets.to(rows.dtype)
    if previous is None and rows.dim() == 4:
        previous_rows = torch.cat([rows[:, :1], rows[:, :-1]], dim=1)
        previous_offsets = torch.cat([offsets[:, :1], offsets[:, :-1]], dim=1)
    elif previous is None:
        previous_rows, previous_offsets = rows, offsets
    else:
        previous_rows, previous_offsets = previous

    heights = torch.asinh(rows / 2.0)
    differences = torch.asinh((rows - previous_rows) / 0.5)
    rise = torch.asinh((offsets - previous_offsets) / 0.5)
    noise = torch.log(sigma.to(rows.dtype) + 1e-3)[..., None].expand_as(rise)
    side = torch.stack([rise.amin(-1), rise.amax(-1), noise.amin(-1), noise.amax(-1)], dim=-1)
    return heights, differences, side, (rows, offsets)


class FiLM(nn.Module):
    """Scale and shift an embedding by the log pixel size."""

    def __init__(self, d: int):
        super().__init__()
        self.lin = nn.Linear(1, 2 * d)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, embedding, log_pixel_size):
        """Apply the scale and shift."""
        gain, bias = self.lin(log_pixel_size).chunk(2, -1)
        return embedding * (1 + gain) + bias


class PatchEncoder(nn.Module):
    """2-D CNN over the last seven lines, shared by the trace and retrace branches."""

    def __init__(self, d: int = 128):
        super().__init__()
        self.convs = nn.ModuleList()
        channels = 2
        for (ky, kx), width in zip(CONV_KERNELS, CONV_WIDTHS, strict=True):
            self.convs.append(
                nn.Conv2d(channels, width, (ky, kx), stride=(1, 2), padding=(0, kx // 2))
            )
            channels = width
        self.history_lines = sum(conv.kernel_size[0] - 1 for conv in self.convs)
        branch_features = 2 * CONV_WIDTHS[-1]
        self.mix = nn.Sequential(
            nn.Linear(3 * branch_features + SIDE_FEATURES, d), nn.GELU(), nn.Linear(d, d)
        )
        self.film = FiLM(d)

    def _convolve(self, x):
        for conv in self.convs:
            x = F.gelu(conv(x))
        return torch.cat([x.mean(-1), x.amax(-1)], 1)

    def _embed(self, branches, side, pixel_size):
        # Combine the branches symmetrically: what both see, their average and their disagreement.
        combined = torch.cat(
            [
                branches.min(-2).values,
                branches.mean(-2),
                (branches[..., 0, :] - branches[..., 1, :]).abs(),
            ],
            dim=-1,
        )
        embedding = self.mix(torch.cat([combined, side], -1))
        log_px = torch.log(pixel_size).view(-1, *([1] * (embedding.dim() - 1)))
        return self.film(embedding, log_px.expand(*embedding.shape[:-1], 1))

    def forward(self, trace, retrace, pixel_size, offsets, sigma):
        """Embed every line of whole scans: rows (B, T, W) give embeddings (B, T, d)."""
        heights, differences, side, _ = line_inputs(trace, retrace, offsets, sigma)
        B, T, _, W = heights.shape
        x = torch.stack([heights, differences], 2)
        x = x.permute(0, 3, 2, 1, 4).reshape(B * 2, 2, T, W)
        x = F.pad(x, (0, 0, self.history_lines, 0))
        features = self._convolve(x)
        branches = features.view(B, 2, -1, T).permute(0, 3, 1, 2)
        return self._embed(branches, side, pixel_size)

    def initial_state(self) -> dict:
        """Return the state before the first line of a scan."""
        return {"previous": None, "lines": None}

    def step(self, trace, retrace, pixel_size, offsets, sigma, state):
        """Embed one line: rows (B, W) give an embedding (B, d) and the updated state."""
        heights, differences, side, state["previous"] = line_inputs(
            trace, retrace, offsets, sigma, state["previous"]
        )
        B, _, W = heights.shape
        x = torch.stack([heights, differences], 2).reshape(B * 2, 2, 1, W)
        if state["lines"] is None:
            state["lines"] = torch.zeros(
                B * 2, 2, self.history_lines, W, dtype=x.dtype, device=x.device
            )
        window = torch.cat([state["lines"], x], 2)
        state["lines"] = window[:, :, 1:]
        branches = self._convolve(window)[:, :, -1].view(B, 2, -1)
        return self._embed(branches, side, pixel_size), state


class LaggedReference(nn.Module):
    """Standardize each line's embedding against earlier lines of the same scan.

    The reference for line y is lines y - gap - history + 1 to y - gap. Its mean and variance come
    from running sums in float64, so streaming costs the same for every line.
    """

    def __init__(
        self, d: int, gap: int = 64, history: int = 512, min_count: int = 16, clip: float = 8.0
    ):
        super().__init__()
        self.d, self.gap, self.history = d, gap, history
        self.min_count, self.clip = min_count, clip
        self.out_dim = 2 * d + 1

    def _standardize(self, embedding, sum1, sum2, count):
        n = count.clamp(min=1).to(sum1.dtype)[..., None]
        mean = sum1 / n
        variance = (sum2 / n - mean**2).clamp(min=0)
        z = (embedding.to(sum1.dtype) - mean) / torch.sqrt(variance + 1e-4)
        valid = (count >= self.min_count).to(embedding.dtype)
        z = torch.clamp(z.to(embedding.dtype), -self.clip, self.clip) * valid[..., None]
        return torch.cat([embedding, z, valid[..., None]], dim=-1)

    def forward(self, embedding):
        """Compare every line of whole scans: (B, T, d) gives (B, T, 2d + 1)."""
        B, T, D = embedding.shape
        e64 = embedding.double()
        zero = torch.zeros(B, 1, D, dtype=torch.float64, device=embedding.device)
        sums1 = torch.cat([zero, torch.cumsum(e64, 1)], 1)
        sums2 = torch.cat([zero, torch.cumsum(e64**2, 1)], 1)
        y = torch.arange(T, device=embedding.device)
        end = (y - self.gap + 1).clamp(min=0)
        start = (end - self.history).clamp(min=0)
        count = (end - start)[None].expand(B, T)
        return self._standardize(
            embedding, sums1[:, end] - sums1[:, start], sums2[:, end] - sums2[:, start], count
        )

    def initial_state(self, batch: int) -> dict:
        """Return the state before the first line of a scan."""
        zero = torch.zeros(batch, self.d, dtype=torch.float64)
        return {"line": 0, "sums1": [zero], "sums2": [zero.clone()]}

    def step(self, embedding, state):
        """Compare one line: (B, d) gives (B, 2d + 1) and the updated state."""
        y = state["line"]
        e64 = embedding.double()
        state["sums1"].append(state["sums1"][-1] + e64)
        state["sums2"].append(state["sums2"][-1] + e64**2)
        end = y - self.gap + 1
        start = max(0, end - self.history)
        end = max(end, 0)
        count = torch.full((embedding.shape[0],), end - start, device=embedding.device)
        state["line"] = y + 1
        return (
            self._standardize(
                embedding,
                state["sums1"][end] - state["sums1"][start],
                state["sums2"][end] - state["sums2"][start],
                count,
            ),
            state,
        )


class GRUBlock(nn.Module):
    """Causal GRU over the compared embeddings."""

    def __init__(self, d_in: int, h: int = 128, layers: int = 2):
        super().__init__()
        self.h, self.layers = h, layers
        self.inp = nn.Linear(d_in, h)
        self.rnn = nn.GRU(h, h, num_layers=layers, batch_first=True)

    def forward(self, x):
        """Run whole scans: (B, T, d_in) gives (B, T, h)."""
        return self.rnn(self.inp(x))[0]

    def initial_state(self, batch: int):
        """Return the hidden state before the first line."""
        return torch.zeros(self.layers, batch, self.h)

    def step(self, x, state):
        """Run one line: (B, d_in) gives (B, h) and the new hidden state."""
        out, state = self.rnn(self.inp(x)[:, None], state)
        return out[:, 0], state


class StreamModel(nn.Module):
    """Patch encoder, lagged reference and GRU, with three heads per line."""

    def __init__(
        self, d: int = 128, h: int = 128, gru_layers: int = 2, gap: int = 64, history: int = 512
    ):
        super().__init__()
        self.config = {"d": d, "h": h, "gru_layers": gru_layers, "gap": gap, "history": history}
        self.front = PatchEncoder(d)
        self.compare = LaggedReference(d, gap=gap, history=history)
        self.temporal = GRUBlock(self.compare.out_dim, h, gru_layers)
        self.det = nn.Linear(h, 1)
        self.rad = nn.Linear(h, 1)
        self.cls = nn.Linear(h, 4)

    def _heads(self, z):
        return {"logit": self.det(z)[..., 0], "rlog": self.rad(z)[..., 0], "cls": self.cls(z)}

    def forward(self, trace, retrace, pixel_size, offsets, sigma):
        """Score every line of whole scans.

        Returns a dict with ``logit`` (B, T), ``rlog`` (B, T), the log of radius / 2 nm, and
        ``cls`` (B, T, 4), the logits of damage classes 1 to 4.
        """
        embedding = self.front(trace, retrace, pixel_size, offsets, sigma)
        return self._heads(self.temporal(self.compare(embedding)))

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> StreamModel:
        """Load a trained model, including checkpoints written by the hackathon code."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        config = checkpoint["model_cfg"]
        if "front" in config:
            config = _convert_hackathon_config(config)
        model = cls(**config)
        model.load_state_dict(checkpoint["state_dict"])
        return model.eval()


def _convert_hackathon_config(config: dict) -> dict:
    supported = (
        config["front"] == "patch2d"
        and config["temporal"] == "gru"
        and config.get("front_kw", {}).get("level") is False
    )
    if not supported:
        raise ValueError(f"only the patch2d + GRU model on levelled input is supported: {config}")
    return {
        "d": config["d"],
        "h": config["h"],
        "gru_layers": config.get("temporal_kw", {}).get("layers", 2),
        "gap": config["gap"],
        "history": config["history"],
    }


class StreamRunner:
    """Run a :class:`StreamModel` on one scan, one line at a time, without gradients."""

    def __init__(self, model: StreamModel, pixel_size: float):
        self.model = model
        self.pixel_size = torch.tensor([float(pixel_size)])
        self.front_state = model.front.initial_state()
        self.compare_state = model.compare.initial_state(1)
        self.temporal_state = model.temporal.initial_state(1)

    @torch.no_grad()
    def step(self, trace_row, retrace_row, offsets, sigma) -> dict:
        """Score one preprocessed line; returns ``logit``, ``rlog`` and ``cls`` as numpy values."""

        def batch_of_one(value):
            return torch.as_tensor(np.asarray(value, np.float32))[None]

        embedding, self.front_state = self.model.front.step(
            batch_of_one(trace_row),
            batch_of_one(retrace_row),
            self.pixel_size,
            batch_of_one(offsets),
            batch_of_one(sigma),
            self.front_state,
        )
        compared, self.compare_state = self.model.compare.step(embedding, self.compare_state)
        z, self.temporal_state = self.model.temporal.step(compared, self.temporal_state)
        return {key: value[0].numpy() for key, value in self.model._heads(z).items()}
