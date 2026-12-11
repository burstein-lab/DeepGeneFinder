__all__ = ["ORFFinder", "ORFScanResult", "ORFSearchResult"]

import functools
from typing import Iterable, Optional, Tuple

import cupy as cp
import numpy as np

from gene_finder.preprocess.find_orf_base import ORFFinderBase
from gene_finder.preprocess.orf_types import ORFScanResult, ORFSearchResult


class ORFFinder(ORFFinderBase):
    """
    A GPU-accelerated tool to find Open Reading Frames (ORFs) in DNA sequences.

    Builds the codon lookup table once; the CUDA kernel compiles on first use. It finds ORFs on
    both the forward and reverse-complement strands of a given sequence.

    Example:
        >>> finder = ORFFinder(min_len=15)
        >>> dna_sequence = "CCATGAAACCCGGGTTTAAACCCTAAGG"
        >>> results = finder.find(dna_sequence)
        >>> print(results.forward.starts)
        [2]
        >>> print(results.forward.stops)
        [26]
    """

    # ---- CUDA Kernel (compiled lazily on first use) ----
    _FIND_CODONS_KERNEL_SOURCE = r"""
    extern "C" __global__
    void find_codons_packed(
        const unsigned char* __restrict__ seq2bit,
        const unsigned char* __restrict__ lut64,
        const long long      length,
        char* __restrict__   start_mask,
        char* __restrict__   stop_mask
    ) {
        long long idx    = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        long long stride = (long long)blockDim.x * gridDim.x;

        for (long long i = idx; i <= length - 3; i += stride) {
            unsigned char b0 = seq2bit[i];
            unsigned char b1 = seq2bit[i+1];
            unsigned char b2 = seq2bit[i+2];

            // Combine 3 bases (2-bits each) into a 6-bit codon index
            unsigned char codon_idx = (b0 << 4) | (b1 << 2) | b2;
            unsigned char flags     = lut64[codon_idx];

            start_mask[i] = (flags & 1);      // Check start flag (bit 0)
            stop_mask[i]  = ((flags >> 1) & 1); // Check stop flag (bit 1)
        }
    }
    """

    @functools.cached_property
    def _FIND_CODONS_KERNEL(self):
        """Lazily compile the CUDA kernel on first use (avoids import-time CUDA init)."""
        return cp.RawKernel(self._FIND_CODONS_KERNEL_SOURCE, "find_codons_packed")

    def __init__(
        self,
        start_codons: Optional[Iterable[str]] = None,
        stop_codons: Optional[Iterable[str]] = None,
        min_len: int = 0,
        max_len: int = 10_000_000_000,
        threads_per_block: int = 256,
        max_n_fraction: float = 0.1,
    ):
        self.threads_per_block = threads_per_block
        super().__init__(
            cp,
            start_codons=start_codons,
            stop_codons=stop_codons,
            min_len=min_len,
            max_len=max_len,
            max_n_fraction=max_n_fraction,
        )

    def _find_start_stop_indices(self, seq_gpu: cp.ndarray) -> Tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]:
        """Runs the CUDA kernel to find all start/stop codon positions."""
        n = seq_gpu.size
        if n < 3:
            empty = cp.array([], dtype=cp.int32)
            return (empty, empty, empty, empty)

        # Map ASCII bytes to 2-bit codes
        seq2bit = cp.take(self._base2bit, seq_gpu.view(cp.uint8))

        # Allocate masks for kernel output
        start_mask_fwd = cp.zeros(n, dtype=cp.int8)
        stop_mask_fwd = cp.zeros(n, dtype=cp.int8)
        start_mask_rev = cp.zeros(n, dtype=cp.int8)
        stop_mask_rev = cp.zeros(n, dtype=cp.int8)

        blocks = (n + self.threads_per_block - 1) // self.threads_per_block
        kernel_args = (blocks,), (self.threads_per_block,)
        n_i64 = np.int64(n)  # Match kernel's long long parameter type

        # --- Forward Strand ---
        self._FIND_CODONS_KERNEL(*kernel_args, args=(seq2bit, self._codon_lut, n_i64, start_mask_fwd, stop_mask_fwd))

        # --- Reverse Complement Strand ---
        rc2bit = cp.ascontiguousarray((3 - seq2bit)[::-1])
        self._FIND_CODONS_KERNEL(*kernel_args, args=(rc2bit, self._codon_lut, n_i64, start_mask_rev, stop_mask_rev))

        # --- Ambiguity-aware codon suppression ---
        # Any codon with a base that is not A/C/G/T/U (N, IUPAC codes, ...): suppress start and stop flags
        is_n = self._invalid_base_mask(seq_gpu)
        if is_n.any():
            codon_has_n = is_n[:-2] | is_n[1:-1] | is_n[2:]
            start_mask_fwd[: len(codon_has_n)][codon_has_n] = 0
            stop_mask_fwd[: len(codon_has_n)][codon_has_n] = 0

            rc_is_n = cp.ascontiguousarray(is_n[::-1])
            rc_codon_has_n = rc_is_n[:-2] | rc_is_n[1:-1] | rc_is_n[2:]
            start_mask_rev[: len(rc_codon_has_n)][rc_codon_has_n] = 0
            stop_mask_rev[: len(rc_codon_has_n)][rc_codon_has_n] = 0

        return (
            start_mask_fwd.nonzero()[0],
            stop_mask_fwd.nonzero()[0],
            start_mask_rev.nonzero()[0],
            stop_mask_rev.nonzero()[0],
        )
