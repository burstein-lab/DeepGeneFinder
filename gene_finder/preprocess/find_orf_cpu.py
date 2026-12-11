"""CPU-only ORF finder using NumPy.

Drop-in replacement for ``find_orf.ORFFinder`` when CuPy / CUDA is unavailable.
API and result semantics are identical to the GPU version.
"""

__all__ = ["ORFFinder", "ORFScanResult", "ORFSearchResult"]

from typing import Iterable, Optional, Tuple

import numpy as np

from gene_finder.preprocess.find_orf_base import ORFFinderBase
from gene_finder.preprocess.orf_types import ORFScanResult, ORFSearchResult


class ORFFinder(ORFFinderBase):
    """
    A CPU-only tool to find Open Reading Frames (ORFs) in DNA sequences.

    This is a pure-NumPy reimplementation of the GPU-accelerated ``ORFFinder``
    in ``find_orf.py``.  It produces identical results and is used automatically
    when CuPy or a CUDA device is unavailable.

    Example:
        >>> finder = ORFFinder(min_len=15)
        >>> results = finder.find("CCATGAAACCCGGGTTTAAACCCTAAGG")
        >>> print(results.forward.starts)
        [2]
        >>> print(results.forward.stops)
        [26]
    """

    def __init__(
        self,
        start_codons: Optional[Iterable[str]] = None,
        stop_codons: Optional[Iterable[str]] = None,
        min_len: int = 0,
        max_len: int = 10_000_000_000,
        threads_per_block: int = 256,  # accepted for API compat, ignored
        max_n_fraction: float = 0.1,
    ):
        super().__init__(
            np,
            start_codons=start_codons,
            stop_codons=stop_codons,
            min_len=min_len,
            max_len=max_len,
            max_n_fraction=max_n_fraction,
        )

    def _find_start_stop_indices(self, seq_ascii: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorised codon scanning on both strands (replaces CUDA kernel)."""
        n = seq_ascii.size
        if n < 3:
            empty = np.array([], dtype=np.int32)
            return (empty, empty, empty, empty)

        # Map ASCII bytes to 2-bit codes
        seq2bit = self._base2bit[seq_ascii.view(np.uint8)]

        # --- Forward Strand ---
        codon_idx_fwd = (seq2bit[:-2].astype(np.uint8) << 4) | (seq2bit[1:-1].astype(np.uint8) << 2) | seq2bit[2:]
        flags_fwd = self._codon_lut[codon_idx_fwd]

        # --- Reverse Complement Strand ---
        rc2bit = np.ascontiguousarray((3 - seq2bit)[::-1])
        codon_idx_rc = (rc2bit[:-2].astype(np.uint8) << 4) | (rc2bit[1:-1].astype(np.uint8) << 2) | rc2bit[2:]
        flags_rc = self._codon_lut[codon_idx_rc]

        # --- Ambiguity-aware codon suppression ---
        # Any codon with a base that is not A/C/G/T/U (N, IUPAC codes, ...): suppress start and stop flags
        is_n = self._invalid_base_mask(seq_ascii)
        if is_n.any():
            codon_has_n = is_n[:-2] | is_n[1:-1] | is_n[2:]
            clear_mask = np.uint8(~np.uint8(self._START_FLAG | self._STOP_FLAG))
            flags_fwd[codon_has_n] &= clear_mask

            rc_is_n = is_n[::-1]
            rc_codon_has_n = rc_is_n[:-2] | rc_is_n[1:-1] | rc_is_n[2:]
            flags_rc[rc_codon_has_n] &= clear_mask

        fwd_starts = np.where(flags_fwd & self._START_FLAG)[0].astype(np.int64)
        fwd_stops = np.where(flags_fwd & self._STOP_FLAG)[0].astype(np.int64)
        rc_starts = np.where(flags_rc & self._START_FLAG)[0].astype(np.int64)
        rc_stops = np.where(flags_rc & self._STOP_FLAG)[0].astype(np.int64)

        return fwd_starts, fwd_stops, rc_starts, rc_stops
