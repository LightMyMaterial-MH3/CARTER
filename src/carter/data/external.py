"""Real AFM height maps used as base surfaces, imaged by the organizers' simulator.

The recipe is the one that built ext_v1, so a scene here gives the same surface:

* SimuScan PNG: grey / 255 times an assumed relief (dna 2 nm, bacteria 50 nm, geometric and mixed
  20 nm), resampled to 1024 x 1024.
* afMLevel TIFF and AFMDB ``.spm`` (measured heights in nm): masked row and polynomial levelling,
  substrate mode set to 0, cropped to a square and resampled to 1024 x 1024 at the assigned pixel
  size (1 or 5 nm), as the organizers do.

A measured map is the true surface already dilated by the tip that recorded it. It is not eroded:
erosion of a noisy map is biased, and the simulator's tip then adds to the original one.
"""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from carter.data.preprocess import shorth_mode

SIZE = 1024
SIMUSCAN_RELIEF_NM = {"dna": 2.0, "bacteria": 50.0, "geometric": 20.0, "mixed": 20.0}
SOURCE_GLOBS = {
    "SimuScan": "data/real/simuscan/extracted/*/*.png",
    "afMLevel": "data/real/afmlevel/test_image/*.tiff",
    "AFMDB": "data/real/afmdb/*.spm",
}
REPOSITORY = Path(__file__).resolve().parents[3]


def image_id(path: str | Path) -> str:
    """Identify a map by the hash of its file, so copies under other names share the id."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def simuscan_relief(path: str | Path) -> float:
    """Assumed relief of a SimuScan PNG, from the category in its path."""
    lowered = str(path).lower()
    category = next((name for name in SIMUSCAN_RELIEF_NM if name in lowered), "mixed")
    return SIMUSCAN_RELIEF_NM[category]


def read_afmlevel_tiff(path: Path) -> np.ndarray:
    """Read one afMLevel height image in nm."""
    import tifffile

    image = tifffile.imread(str(path)).astype(np.float64)
    if image.ndim != 2:
        raise ValueError(f"expected one 2-D height image in {path}")
    return image


def _header_number(text: str) -> float:
    match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)
    if match is None:
        raise ValueError(f"no number in {text!r}")
    return float(match.group(0))


def read_spm_height(path: Path, prefer=("Height Sensor", "Height")) -> np.ndarray:
    """Read the height channel of a Bruker ``.spm`` file in nm."""
    raw = path.read_bytes()
    end = raw.find(b"\\*File list end")
    if end < 0:
        raise ValueError(f"{path} is not a NanoScope file")
    header = raw[:end].decode("latin-1")
    sensitivities = {}
    for line in header.split("\r\n"):
        match = re.match(r"\\@Sens\. (\w+): V ([-+0-9.eE]+) nm/V", line)
        if match:
            sensitivities[match.group(1)] = float(match.group(2))
    blocks = []
    for block in header.split("\\*Ciao image list")[1:]:
        fields = {}
        for line in block.split("\r\n"):
            if line.startswith("\\@2:Image Data:"):
                fields["name"] = line.split('"')[1]
            elif line.startswith("\\@2:Z scale:"):
                match = re.search(r"\[Sens\. (\w+)\] \(([-+0-9.eE]+) V/LSB\)", line)
                if match:
                    fields["sens_key"], fields["v_per_lsb"] = match.group(1), float(match.group(2))
            elif ":" in line and line.startswith("\\"):
                key, value = line[1:].split(":", 1)
                fields[key.strip()] = value.strip()
        blocks.append(fields)
    block = next((b for name in prefer for b in blocks if b.get("name") == name), None)
    if block is None or block.get("sens_key") not in sensitivities:
        raise ValueError(f"no height channel with a known sensitivity in {path}")
    rows, columns = (
        int(_header_number(block["Number of lines"])),
        int(_header_number(block["Samps/line"])),
    )
    dtype = {2: "<i2", 4: "<i4"}[int(_header_number(block["Bytes/pixel"]))]
    offset = int(_header_number(block["Data offset"]))
    counts = np.frombuffer(raw, dtype=dtype, count=rows * columns, offset=offset)
    counts = counts.reshape(rows, columns).astype(np.float64)
    return counts * block["v_per_lsb"] * sensitivities[block["sens_key"]]


def level_measured(height: np.ndarray, iterations: int = 5, degree: int = 3) -> np.ndarray:
    """Level a measured map whose features are raised above a flat substrate.

    Per-row medians and a 2-D polynomial are fitted on substrate pixels only (below the substrate
    mode plus max(3 sigma, 0.5 nm)), and the substrate mode is set to 0.
    """
    h = np.asarray(height, np.float64)
    h = h - np.nanmedian(h)
    ny, nx = h.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    x, y = (xx / nx * 2 - 1).ravel(), (yy / ny * 2 - 1).ravel()
    terms = np.stack(
        [x**i * y**j for i in range(degree + 1) for j in range(degree + 1 - i)], axis=1
    )
    mask = np.ones_like(h, bool)
    for _ in range(iterations):
        rows = np.array(
            [
                np.median(row[m]) if m.sum() > 0.1 * nx else np.median(row)
                for row, m in zip(h, mask, strict=True)
            ]
        )
        h = h - rows[:, None]
        coefficients, *_ = np.linalg.lstsq(terms[mask.ravel()], h.ravel()[mask.ravel()], rcond=None)
        h = h - (terms @ coefficients).reshape(ny, nx)
        mode = shorth_mode(h.reshape(1, -1))[0]
        quiet = h[np.abs(h - mode) < np.percentile(np.abs(h - mode), 25)]
        sigma = 1.4826 * np.median(np.abs(quiet - np.median(quiet)))
        mask = h < mode + max(3 * sigma, 0.5)
    return h - shorth_mode(h.reshape(1, -1))[0]


def resample_square(image: np.ndarray, size: int = SIZE) -> np.ndarray:
    """Crop the centred square and resample it bilinearly to ``size`` x ``size``."""
    from scipy.ndimage import zoom

    image = np.asarray(image, np.float64)
    n = min(image.shape)
    y0, x0 = (image.shape[0] - n) // 2, (image.shape[1] - n) // 2
    image = image[y0 : y0 + n, x0 : x0 + n]
    if n == size:
        return image
    return zoom(image, size / n, order=1, mode="nearest")[:size, :size]


def resolve(path: str | Path) -> Path:
    """Resolve a path given relative to the repository root."""
    path = Path(path)
    return path if path.is_absolute() else REPOSITORY / path


@lru_cache(maxsize=8)
def _load(source: str, path: str, relief_nm: float | None) -> np.ndarray:
    file = resolve(path)
    if source == "SimuScan":
        from PIL import Image

        grey = np.asarray(Image.open(file).convert("L"), np.float64) / 255.0
        return resample_square(grey * float(relief_nm)).astype(np.float32)
    if source == "afMLevel":
        return resample_square(level_measured(read_afmlevel_tiff(file))).astype(np.float32)
    if source == "AFMDB":
        return resample_square(level_measured(read_spm_height(file))).astype(np.float32)
    raise ValueError(f"unknown external source {source!r}")


def external_surface(scene: dict) -> np.ndarray:
    """Surface in nm of an external scene. The pixel size only labels the grid."""
    return _load(scene["source"], scene["path"], scene.get("relief_nm")).copy()


def external_scene(source: str, path: str) -> dict:
    """Scene description of one map, as stored in a scan's label."""
    relief = simuscan_relief(path) if source == "SimuScan" else None
    return {
        "type": "external",
        "source": source,
        "path": str(path),
        "image_id": image_id(resolve(path)),
        "relief_nm": relief,
    }
