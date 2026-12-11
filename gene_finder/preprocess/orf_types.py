"""Shared ORF result types and constants for GPU and CPU ORF finders.

Both ``find_orf`` (CuPy/GPU) and ``find_orf_cpu`` (NumPy/CPU) share these
data structures and constants.  Array fields are typed as ``np.ndarray``
because CuPy arrays support the same interface.
"""

__all__ = [
    "ORFScanResult",
    "ORFSearchResult",
    "DEFAULT_START_CODONS",
    "DEFAULT_STOP_CODONS",
    "START_FLAG",
    "STOP_FLAG",
]

from typing import NamedTuple, Tuple

import numpy as np

# ---- Shared Constants ----

DEFAULT_START_CODONS: Tuple[str, ...] = ("ATG", "GTG", "TTG")
DEFAULT_STOP_CODONS: Tuple[str, ...] = ("TAA", "TAG", "TGA")
START_FLAG: int = 1
STOP_FLAG: int = 2


# ---- Result Data Structures ----


class ORFScanResult(NamedTuple):
    """Container for ORFs found on a single strand.

    Attributes:
        starts: 1D array of inclusive start coordinates.
        stops: 1D array of exclusive end coordinates.
    """

    starts: np.ndarray
    stops: np.ndarray

    @property
    def num_orfs(self) -> int:
        """Number of ORFs found."""
        return int(self.starts.size)

    @property
    def lengths(self) -> np.ndarray:
        """Length of each ORF (stops - starts)."""
        return self.stops - self.starts

    @property
    def is_empty(self) -> bool:
        """True if no ORFs were found."""
        return self.starts.size == 0


class ORFSearchResult(NamedTuple):
    """Container for ORFs on both forward and reverse strands.

    Attributes:
        forward: An ORFScanResult for the forward (+) strand.
        reverse: An ORFScanResult for the reverse (-) strand.
    """

    forward: ORFScanResult
    reverse: ORFScanResult

    @property
    def num_orfs(self) -> int:
        """Total ORFs across both strands."""
        return self.forward.num_orfs + self.reverse.num_orfs

    @property
    def is_empty(self) -> bool:
        """True if no ORFs on either strand."""
        return self.forward.is_empty and self.reverse.is_empty
