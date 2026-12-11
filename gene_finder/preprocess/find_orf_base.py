"""Shared base class for GPU and CPU ORF finders."""

__all__ = ["ORFFinderBase"]

from abc import ABC, abstractmethod
from typing import Iterable, Optional, Tuple

import numpy as np

from gene_finder.preprocess.orf_types import (
    DEFAULT_START_CODONS,
    DEFAULT_STOP_CODONS,
    START_FLAG,
    STOP_FLAG,
    ORFScanResult,
    ORFSearchResult,
)


class ORFFinderBase(ABC):
    """Abstract base for ORF finders.

    Subclasses pass their array library (numpy or cupy) as ``xp`` to ``__init__`` and
    implement ``_find_start_stop_indices``. Import a finder through
    ``gene_finder.preprocess.orf_api.ORFFinder`` (CUDA when usable, else NumPy).
    """

    # Re-exported from orf_types for convenience
    DEFAULT_START_CODONS = DEFAULT_START_CODONS
    DEFAULT_STOP_CODONS = DEFAULT_STOP_CODONS
    _START_FLAG = START_FLAG
    _STOP_FLAG = STOP_FLAG

    def __init__(
        self,
        xp,
        start_codons: Optional[Iterable[str]] = None,
        stop_codons: Optional[Iterable[str]] = None,
        min_len: int = 0,
        max_len: int = 10_000_000_000,
        max_n_fraction: float = 0.1,
    ):
        self.xp = xp
        self.min_len = max(0, min_len)
        self.max_len = max(0, max_len)
        self.max_n_fraction = max(0.0, min(1.0, max_n_fraction))

        # Build ASCII -> 2-bit DNA code mapping (A=0, C=1, G=2, T/U=3), either case.
        # Every other byte (N, IUPAC ambiguity codes R/Y/K/M/S/W/B/D/H/V, gaps, ...) maps to 0 (A), but a codon
        # containing one is never a start or stop: _find_start_stop_indices masks it via ``_valid_base``
        # (otherwise e.g. "TRA" would read as TAA, a phantom stop). Mirrors the C++ ORF finder.
        self._base2bit = xp.full(256, xp.uint8(0), dtype=xp.uint8)
        self._valid_base = xp.zeros(256, dtype=bool)
        for code, letters in ((0, "Aa"), (1, "Cc"), (2, "Gg"), (3, "TtUu")):
            for ch in letters:
                self._base2bit[ord(ch)] = code
                self._valid_base[ord(ch)] = True

        # Build the 64-entry codon lookup table (LUT). None = the defaults; an explicitly empty set is an error.
        for name, codons in (("start_codons", start_codons), ("stop_codons", stop_codons)):
            if codons is not None and len(codons) == 0:
                raise ValueError(f"{name} is empty; pass None for the default set")
        self._codon_lut = self._build_codon_lut(
            self.DEFAULT_START_CODONS if start_codons is None else start_codons,
            self.DEFAULT_STOP_CODONS if stop_codons is None else stop_codons,
        )

    def _codon_to_index(self, codon: str) -> int:
        """Converts a 3-letter codon string to a 6-bit index (0-63)."""
        b0 = self._base2bit[ord(codon[0])]
        b1 = self._base2bit[ord(codon[1])]
        b2 = self._base2bit[ord(codon[2])]
        return int((b0 << 4) | (b1 << 2) | b2)

    def _build_codon_lut(self, start_codons: Iterable[str], stop_codons: Iterable[str]):
        """Builds a 64-entry LUT where bit0 marks start and bit1 marks stop."""
        xp = self.xp
        lut = xp.zeros(64, dtype=xp.uint8)
        for s in start_codons:
            lut[self._codon_to_index(s)] |= self._START_FLAG
        for t in stop_codons:
            lut[self._codon_to_index(t)] |= self._STOP_FLAG
        return lut

    def _validate_and_convert_seq(self, seq):
        """Validate and convert a DNA sequence to a uint8 ASCII array on ``self.xp``.

        Strings are uppercased (to handle soft-masked assemblies) and bulk-loaded
        via ``np.frombuffer``; pre-built uint8 arrays are passed through.
        """
        xp = self.xp
        if isinstance(seq, (np.ndarray, xp.ndarray)):  # a NumPy array works on the GPU finder too
            assert seq.dtype == np.uint8, f"Expected uint8 array, got {seq.dtype}"
            return xp.asarray(seq)
        seq_np = np.frombuffer(seq.upper().encode("ascii"), dtype=np.uint8)
        return xp.asarray(seq_np)

    @abstractmethod
    def _find_start_stop_indices(self, seq_arr) -> Tuple:
        """Find all start/stop codon positions on both strands."""

    def _pair_codons_to_orfs(self, starts, stops) -> ORFScanResult:
        """Vectorized pairing of start codons to their nearest downstream stop codon."""
        xp = self.xp
        if starts.size == 0 or stops.size == 0:
            return ORFScanResult(xp.array([], dtype=xp.int32), xp.array([], dtype=xp.int32))

        all_orf_starts, all_orf_stops = [], []

        # Process each of the three reading frames
        for frame in range(3):
            frame_starts = starts[starts % 3 == frame]
            frame_stops = stops[stops % 3 == frame]

            if frame_starts.size == 0 or frame_stops.size == 0:
                continue

            # For each start, find the index of the first valid stop codon after it
            stop_indices = xp.searchsorted(frame_stops, frame_starts, side="right")

            # Filter for valid pairs where a stop was found within the array bounds
            valid_pairs = stop_indices < frame_stops.size
            if not valid_pairs.any():
                continue

            orf_starts = frame_starts[valid_pairs]
            orf_stops = frame_stops[stop_indices[valid_pairs]] + 3  # Exclusive end

            all_orf_starts.append(orf_starts)
            all_orf_stops.append(orf_stops)

        if not all_orf_starts:
            return ORFScanResult(xp.array([], dtype=xp.int32), xp.array([], dtype=xp.int32))

        # Combine results from all frames
        final_starts = xp.concatenate(all_orf_starts)
        final_stops = xp.concatenate(all_orf_stops)

        # Filter by length
        lengths = final_stops - final_starts
        len_mask = (lengths >= self.min_len) & (lengths <= self.max_len)

        # Sort by start coordinate
        order = xp.argsort(final_starts[len_mask])
        return ORFScanResult(
            starts=final_starts[len_mask][order].astype(xp.int32),
            stops=final_stops[len_mask][order].astype(xp.int32),
        )

    def _invalid_base_mask(self, seq_arr):
        """Boolean mask of bytes that are not A/C/G/T/U (either case). Codons touching one are masked."""
        return ~self._valid_base[seq_arr.view(self.xp.uint8)]

    def _build_n_count_cumsum(self, seq_arr):
        """Build prefix sum of N counts (N/n only - other ambiguity codes do not count toward
        ``max_n_fraction``). O(n) precompute, O(1) per-ORF fraction check.

        Returns None if no Ns exist (fast path).
        """
        xp = self.xp
        is_n = (seq_arr == ord(b"N")) | (seq_arr == ord(b"n"))
        if not is_n.any():
            return None
        ps = xp.zeros(len(seq_arr) + 1, dtype=xp.int32)
        ps[1:] = xp.cumsum(is_n.astype(xp.int32))
        return ps

    def _filter_n_fraction_orfs(self, orfs, n_cs):
        """Drop ORFs where N-fraction exceeds max_n_fraction. O(1) per ORF via prefix sum."""
        if orfs.is_empty:
            return orfs
        xp = self.xp
        lengths = (orfs.stops - orfs.starts).astype(xp.float64)
        n_counts = (n_cs[orfs.stops] - n_cs[orfs.starts]).astype(xp.float64)
        keep = n_counts <= self.max_n_fraction * lengths
        if keep.all():
            return orfs
        return ORFScanResult(orfs.starts[keep], orfs.stops[keep])

    def find(self, seq) -> ORFSearchResult:
        """Finds all ORFs in a DNA sequence.

        Args:
            seq: The DNA sequence as a string ('ACGT') or an array of ASCII codes.

        Returns:
            An ORFSearchResult containing the ORFs for forward and reverse strands.
        """
        xp = self.xp
        seq_arr = self._validate_and_convert_seq(seq)
        n = seq_arr.size

        # 1. Find all start/stop codon indices on both strands
        fwd_s, fwd_t, rc_s, rc_t = self._find_start_stop_indices(seq_arr)

        # 2. Pair codons to form ORFs for each strand
        fwd_orfs = self._pair_codons_to_orfs(fwd_s, fwd_t)
        rc_orfs = self._pair_codons_to_orfs(rc_s, rc_t)

        # 3. Map reverse-complement ORF coordinates back to the forward strand
        rev_starts = (n - rc_orfs.stops).astype(xp.int32)
        rev_stops = (n - rc_orfs.starts).astype(xp.int32)

        # Sort reverse strand results by start coordinate
        order = xp.argsort(rev_starts)
        rev_orfs = ORFScanResult(rev_starts[order], rev_stops[order])

        # 4. Post-filter: drop ORFs with too many Ns (1.0 = disabled)
        if self.max_n_fraction < 1.0:
            n_cs = self._build_n_count_cumsum(seq_arr)
            if n_cs is not None:
                fwd_orfs = self._filter_n_fraction_orfs(fwd_orfs, n_cs)
                rev_orfs = self._filter_n_fraction_orfs(rev_orfs, n_cs)

        return ORFSearchResult(forward=fwd_orfs, reverse=rev_orfs)
