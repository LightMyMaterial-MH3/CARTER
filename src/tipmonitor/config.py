"""Configuration files and paths.

Relative paths in a configuration file are resolved against the repository root, which is the
folder that holds the ``configs`` folder (configuration files may sit in its subfolders).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

SUBMISSION_CONFIG_ENV = "TIPMONITOR_CONFIG"
DEFAULT_SUBMISSION_CONFIG = Path("configs/submission.yaml")


def load_yaml(path: str | Path) -> dict:
    """Read a YAML file into a dict."""
    return yaml.safe_load(Path(path).read_text())


def repository_root(config_path: str | Path) -> Path:
    """Return the repository root of a configuration file stored under ``<root>/configs``."""
    path = Path(config_path).resolve()
    for folder in path.parents:
        if folder.name == "configs":
            return folder.parent
    raise ValueError(f"{config_path} is not inside a configs folder")


def resolve(root: Path, path: str | Path) -> Path:
    """Resolve ``path`` against ``root`` unless it is already absolute."""
    path = Path(path)
    return path if path.is_absolute() else root / path


@dataclass(frozen=True)
class DataConfig:
    """The data configuration (configs/data.yaml) with its paths resolved."""

    root: Path
    raw: dict

    @classmethod
    def load(cls, path: str | Path = "configs/data.yaml") -> DataConfig:
        """Read a data configuration file."""
        return cls(repository_root(path), load_yaml(path))

    def path(self, name: str) -> Path:
        """Return one of the folders listed under ``paths``."""
        return resolve(self.root, self.raw["paths"][name])

    @property
    def warmup(self) -> int:
        """Number of early lines used by the preprocessing."""
        return int(self.raw["preprocess"]["warmup"])


@dataclass(frozen=True)
class SubmissionConfig:
    """Checkpoints and threshold of the submitted system."""

    stream_checkpoints: tuple[Path, ...]
    classifier_checkpoints: tuple[Path, ...]
    tau: str

    @classmethod
    def load(cls, path: str | Path | None = None) -> SubmissionConfig:
        """Read the submission file named by ``path``, by TIPMONITOR_CONFIG or by the default."""
        path = Path(path or os.environ.get(SUBMISSION_CONFIG_ENV, DEFAULT_SUBMISSION_CONFIG))
        raw = load_yaml(path)
        root = repository_root(path)
        return cls(
            stream_checkpoints=tuple(resolve(root, p) for p in raw["stream_checkpoints"]),
            classifier_checkpoints=tuple(resolve(root, p) for p in raw["classifier_checkpoints"]),
            tau=str(raw["tau"]),
        )
