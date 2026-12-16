"""Access to the organizers' package: their simulator and their evaluation code.

The package comes with the challenge data and is not part of this repository. Its folder is set in
configs/data.yaml under ``paths.organizers``. This module is the only place that adds it to the
import path.
"""

from __future__ import annotations

import sys
from pathlib import Path


def use_organizer_code(folder: str | Path) -> None:
    """Make the organizers' ``simulator`` and ``evaluation`` packages importable."""
    folder = Path(folder).resolve()
    if not (folder / "simulator").is_dir() or not (folder / "evaluation").is_dir():
        raise FileNotFoundError(f"the organizers' package was not found in {folder}")
    if str(folder) not in sys.path:
        sys.path.append(str(folder))
