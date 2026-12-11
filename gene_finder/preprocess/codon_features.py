"""Codon-position GC-bias + length features for the lean / single-pass models.

GC1/GC2/GC3 = GC fraction at the 1st/2nd/3rd codon position of an ORF (per-frame GC
prefix-sums phased to the ORF's reading frame); the GC3-vs-GC1/2 skew is a strong
coding-potential signal. These are the per-ORF scalar features ``fv`` that
the lean / single-pass ``GeneModel`` configs consume. k=1 token encoding: C=3, G=4.

This is a **shared** preprocessing primitive: the halo candidate caches
(``preprocess/candidate_windows.py``), inference (``inference/pipeline.py``),
and the genome-level benchmark all compute the per-ORF feature vector from here. ``codon_gc_loglen`` is the
canonical token-based definition; ``codon_gc_features_torch`` (the batched single-pass inference form) and
``orf_features`` (per ORF, used by the tests) compute the *same* values via cumsum tables (parity-tested).
"""

import numpy as np

from gene_finder.preprocess.sequence_encoder import C_TOKEN, G_TOKEN

N_FEATURES = 4  # [GC1, GC2, GC3, log(length)]


def _array_module(arr):
    """numpy or cupy, matching the input array's backend (so the cumsum tables + gathers stay on the
    same device). Falls back to numpy when cupy is absent or the input is a host array. Decided by the array's own type
    (its module), so CuPy is imported only for a CuPy array."""
    if type(arr).__module__.split(".")[0] == "cupy":
        import cupy

        return cupy
    return np


def _codon_gc_cumsums(arr):
    """Per-frame GC and count prefix-sums over a token array. Returns (gc, cnt), each (3, n+1).
    Array-module-agnostic: a numpy array in -> numpy tables; a cupy array in -> cupy (GPU) tables."""
    xp = _array_module(arr)
    gc = ((arr == C_TOKEN) | (arr == G_TOKEN)).astype(xp.int64)
    pos_mod = xp.arange(len(arr)) % 3
    gc_cs, cnt_cs = [], []
    for r in range(3):
        mr = pos_mod == r
        z = xp.zeros(1, dtype=xp.int64)
        gc_cs.append(xp.concatenate([z, xp.cumsum(gc * mr)]))
        cnt_cs.append(xp.concatenate([z, xp.cumsum(mr)]))
    return xp.stack(gc_cs), xp.stack(cnt_cs)


def precompute_codon_gc(forward_list, reverse_list):
    """One (gc, cnt) cumsum table per sequence per strand. Cheap; O(genome) once."""
    fwd = [_codon_gc_cumsums(a) for a in forward_list]
    rev = [_codon_gc_cumsums(a) for a in reverse_list]
    return fwd, rev


def codon_gc_loglen(orf_tokens: np.ndarray, length: int = None) -> np.ndarray:
    """(4,) float32 [GC1, GC2, GC3, log-length] from a *frame-aligned* ORF token array.

    The array must start at the start codon on the ORF's coding strand (as a strand-oriented
    ORF body does), so ``orf_tokens[j::3]`` is codon position ``j``. This is the single canonical
    definition; :func:`codon_gc_features_torch` is the batched inference form and :func:`orf_features` the
    per-ORF cumsum form (same values). Used as the reference in the parity tests (Python cumsum
    path and the C++ ``codon_gc_features``).
    """
    arr = np.asarray(orf_tokens)
    gc = (arr == C_TOKEN) | (arr == G_TOKEN)
    out = np.zeros(N_FEATURES, np.float32)
    for j in range(3):
        sel = gc[j::3]
        out[j] = float(sel.mean()) if sel.size else 0.0
    out[3] = np.log(max(int(length) if length is not None else arr.size, 1))
    return out


def orf_features(seq_idx: int, start: int, stop: int, strand: int, seq_len: int, fwd_tables, rev_tables) -> np.ndarray:
    """(4,) float32 [GC1, GC2, GC3, log-length] for one ORF, phased to its reading frame."""
    out = np.zeros(N_FEATURES, np.float32)
    out[3] = np.log(max(stop - start, 1))
    if strand == 1:
        lo, hi, (gc_cs, cnt_cs) = start, stop, fwd_tables[seq_idx]
    else:  # reverse strand: ORF body on the reverse-complement array
        lo, hi, (gc_cs, cnt_cs) = seq_len - stop, seq_len - start, rev_tables[seq_idx]
    for j in range(3):
        r = (lo + j) % 3
        g = gc_cs[r, hi] - gc_cs[r, lo]
        c = max(cnt_cs[r, hi] - cnt_cs[r, lo], 1)
        out[j] = g / c
    return out


def codon_gc_features_torch(contig, lo, hi):
    """Vectorized ``(N, 4)`` [GC1, GC2, GC3, log-length] for all ORFs of one (sequence, strand) group,
    computed on ``contig``'s device with torch. ``contig`` is the strand-oriented k=1 token tensor;
    ``lo``/``hi`` are the reading-orientation ORF spans (``os``/``oe``). Same values as :func:`orf_features`
    computed per-ORF (phase ``(lo+j)%3`` prefix-sums; GC = tokens in {C=3, G=4}) - the batched, on-device
    form used by the single-pass inference path, so the whole per-group fv avoids the Python per-ORF loop.
    """
    import torch

    L = int(contig.shape[0])
    dev = contig.device
    gc = ((contig == C_TOKEN) | (contig == G_TOKEN)).to(torch.int64)
    phase = torch.arange(L, device=dev) % 3
    gc_cs = torch.zeros((3, L + 1), dtype=torch.int64, device=dev)
    cnt_cs = torch.zeros((3, L + 1), dtype=torch.int64, device=dev)
    for r in range(3):
        mr = (phase == r).to(torch.int64)
        gc_cs[r, 1:] = torch.cumsum(gc * mr, 0)
        cnt_cs[r, 1:] = torch.cumsum(mr, 0)
    lo = lo.to(torch.int64)
    hi = hi.to(torch.int64)
    out = torch.empty((lo.shape[0], N_FEATURES), dtype=torch.float32, device=dev)
    for j in range(3):
        r = (lo + j) % 3
        g = gc_cs[r, hi] - gc_cs[r, lo]
        c = torch.clamp(cnt_cs[r, hi] - cnt_cs[r, lo], min=1)
        out[:, j] = g.to(torch.float32) / c.to(torch.float32)
    out[:, 3] = torch.log(torch.clamp((hi - lo).to(torch.float32), min=1.0))
    return out
