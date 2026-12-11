"""Shared runtime helpers for CLI entry points: logging setup and device resolution.

Centralizes the logging format string and the ``--device`` default idiom used by the CLI entry points.
"""

import logging
from typing import Optional

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def configure_logging(level=logging.INFO) -> None:
    """Apply the standard gene_finder logging format at the given level.

    ``level`` may be an int (e.g. ``logging.INFO``) or a string (e.g. ``"INFO"``),
    as accepted by :func:`logging.basicConfig`.
    """
    logging.basicConfig(level=level, format=LOG_FORMAT)


def torch_device(requested: Optional[str] = "cuda"):
    """``torch.device(requested)``, or the CPU when no CUDA device is visible (the ``--device`` rule of the
    benchmark / tuning / training CLIs: ``--device cuda`` on a CPU-only machine runs on the CPU)."""
    import torch

    return torch.device(requested if requested and torch.cuda.is_available() else "cpu")


def resolve_device(explicit: Optional[str] = None) -> str:
    """Return ``explicit`` if given, else ``cuda:0`` when a GPU is available, else ``cpu``."""
    import torch

    return explicit or ("cuda:0" if torch.cuda.is_available() else "cpu")
