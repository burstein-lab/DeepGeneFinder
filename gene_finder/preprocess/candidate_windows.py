"""Vectorized whole-genome candidate enumeration + window / feature extraction.

The fast path for processing *every* candidate ORF in a contig at once (used by build-halo-cache, the re-ranker,
partial genes and the benchmark protocol):

* the upstream window (with its ``halo`` extension) and the start window gathered here are the
  windows single-pass inference slices per ORF;
* the per-candidate features match ``preprocess.codon_features`` (same GC cumsum tables).

This is the single home for these primitives.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from gene_finder.preprocess.codon_features import _array_module, _codon_gc_cumsums
from gene_finder.preprocess.orf_api import ORFFinder
from gene_finder.preprocess.sequence_encoder import (
    FORWARD_STRAND,
    REVERSE_STRAND,
    encode_sequence,
)

MINLEN = 90
MIN_CONTIG = 20000  # skip very short contigs (shared with the genome benchmark protocol)

Cand = Tuple[int, int, int]  # (start, stop, strand)


def enumerate_candidates(
    seq: str,
    min_len: int = MINLEN,
    start_codons: Optional[Iterable[str]] = None,
    stop_codons: Optional[Iterable[str]] = None,
) -> List[Cand]:
    """All (start, stop, strand) candidate ORFs >= ``min_len`` via the shared ORF finder.
    Single source of the enumeration logic (the genome benchmark uses this directly). ``start_codons`` /
    ``stop_codons``: another table's codon sets (e.g. ``start_set_for(4)`` / ``stop_set_for(4)``); None = the ORF
    finder's table-11 defaults."""
    finder = ORFFinder(min_len=min_len, start_codons=start_codons, stop_codons=stop_codons)
    res = finder.find(seq)
    cands: List[Cand] = []
    for strand, sr in ((1, res.forward), (-1, res.reverse)):
        st = np.asarray(sr.starts.get() if hasattr(sr.starts, "get") else sr.starts)
        sp = np.asarray(sr.stops.get() if hasattr(sr.stops, "get") else sr.stops)
        for a, b in zip(st, sp):
            cands.append((int(a), int(b), strand))
    return cands


def genome_candidates(
    seq: str,
    min_len: int = MINLEN,
    start_codons: Optional[Iterable[str]] = None,
    stop_codons: Optional[Iterable[str]] = None,
):
    """Candidates (via :func:`enumerate_candidates`, same codon arguments) plus the forward/reverse token
    encodings and contig length for the vectorized window/feature gathers. Returns ``(cands, fwd, rcv, n)``."""
    fwd = encode_sequence(seq, FORWARD_STRAND)
    rcv = encode_sequence(seq, REVERSE_STRAND)
    cands = enumerate_candidates(seq, min_len, start_codons=start_codons, stop_codons=stop_codons)
    return cands, fwd, rcv, len(fwd)


def _gather(arr: np.ndarray, base: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Vectorized window gather: arr[base[:,None] + offsets], zero-padded off-ends."""
    n = len(arr)
    idx = base[:, None] + offsets[None, :]
    valid = (idx >= 0) & (idx < n)
    out = arr[np.clip(idx, 0, n - 1)]
    out[~valid] = 0
    return out.astype(np.uint8)


def up_start_windows(fwd, rcv, n, cands: Sequence[Cand], up_w: int, head_w: int, halo: int = 0):
    """up + start windows, strand-oriented. ``halo`` > 0 -> halo-extend the up window to
    ``[start-up_w-halo, start+halo)`` (single-pass: the model slices the valid interior);
    ``halo`` == 0 -> the plain up window ``[start-up_w, start)``."""
    cs = np.array(cands, dtype=np.int64)
    starts, stops, strands = cs[:, 0], cs[:, 1], cs[:, 2]
    fm, rm = strands == 1, strands == -1
    up = np.zeros((len(cands), up_w + 2 * halo), np.uint8)
    st = np.zeros((len(cands), head_w), np.uint8)
    up_off, st_off = np.arange(-up_w - halo, halo), np.arange(0, head_w)
    if fm.any():
        s = starts[fm]
        up[fm] = _gather(fwd, s, up_off)
        st[fm] = _gather(fwd, s, st_off)
    if rm.any():
        s = n - stops[rm]
        up[rm] = _gather(rcv, s, up_off)
        st[rm] = _gather(rcv, s, st_off)
    return up, st


def candidate_feats(cands: Sequence[Cand], fwd, rcv, n) -> np.ndarray:
    """(N, 4) [GC1, GC2, GC3, log-length] - identical definition to codon_features.codon_gc_loglen,
    computed vectorized via the shared codon-GC cumsum tables. Array-module-agnostic: pass cupy ``fwd``/
    ``rcv`` to compute the cumsums + gathers on the GPU (numpy stays the default, bit-identical)."""
    xp = _array_module(fwd)
    cs = xp.asarray(np.asarray(cands, dtype=np.int64))
    starts, stops, strands = cs[:, 0], cs[:, 1], cs[:, 2]
    out = xp.zeros((len(cands), 4), xp.float32)
    out[:, 3] = xp.log((stops - starts).clip(1))
    fgc, fcnt = _codon_gc_cumsums(fwd)
    rgc, rcnt = _codon_gc_cumsums(rcv)
    for fwd_strand, mask in ((True, strands == 1), (False, strands == -1)):
        if not bool(mask.any()):
            continue
        lo = starts[mask] if fwd_strand else (n - stops[mask])
        hi = stops[mask] if fwd_strand else (n - starts[mask])
        gccs, cntcs = (fgc, fcnt) if fwd_strand else (rgc, rcnt)
        for j in range(3):
            r = (lo + j) % 3
            g = gccs[r, hi] - gccs[r, lo]
            c = xp.maximum(cntcs[r, hi] - cntcs[r, lo], 1)
            out[mask, j] = (g / c).astype(xp.float32)
    return out
