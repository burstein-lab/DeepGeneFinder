"""Partial-gene candidate rows: 3'-open candidate enumeration and the per-key argmax that turns network scores into the
``C`` (complete) / ``P3`` (3'-open) rows consumed by :mod:`.core`.

3'-open candidates (new candidate type, not produced by the ORF finder): for each strand and frame f, with
``E = n - ((n - f) mod 3)`` the frame-aligned oriented 3' end, scan ``p = E-3, E-6, ...`` while ``p >= f`` up to the
first stop codon; every start codon with ``E - p >= 90`` is a candidate oriented ``[p, E)``. They are scored by the
network exactly like a complete ORF with these coordinates, so they can simply be appended to the ``orf_data``
handed to :meth:`GenePredictionPipeline.score_candidates` (see :func:`open3_orf_data` / :func:`split_rows`).

Only :func:`score_rows` touches torch (lazily); the rest is numpy + stdlib.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Set, Tuple

import numpy as np

from gene_finder.preprocess.fasta import revcomp

from .core import MINLEN, _stop_key, codon_sets, norm_seq

Cand = Tuple[int, int, int]  # (start, stop|edge, strand), forward 0-based half-open


def open3_candidates(seq: str, table: int = 11, min_len: int = MINLEN) -> List[Cand]:
    """3'-open candidates of one sequence (start codon to the frame-aligned 3' edge, no in-frame stop), in the
    order strand +1 then -1, frame 0..2, scanning from the 3' end. Codon sets of the resolved ``table``."""
    starts, stops = codon_sets(table)
    s = norm_seq(seq)
    n = len(s)
    out: List[Cand] = []
    for strand, o in ((1, s), (-1, revcomp(s))):
        for f in range(3):
            E = n - ((n - f) % 3)
            p = E - 3
            while p >= f:
                c = o[p : p + 3]
                if c in stops:
                    break
                if c in starts and E - p >= min_len:
                    out.append((p, E, 1) if strand == 1 else (n - E, n - p, -1))
                p -= 3
    return out


def complete_candidates(seq: str, table: int = 11, min_len: int = MINLEN) -> List[Cand]:
    """Complete candidates via the shared ORF finder under the resolved table (table 11 == the genome benchmark's
    :func:`gene_finder.preprocess.candidate_windows.enumerate_candidates`)."""
    from gene_finder.preprocess.candidate_windows import enumerate_candidates

    if int(table) == 11:
        return enumerate_candidates(seq, min_len)
    starts, stops = codon_sets(table)
    return enumerate_candidates(seq, min_len, start_codons=sorted(starts), stop_codons=sorted(stops))


def open3_orf_data(sequences: Sequence[str], table: int = 11, min_len: int = MINLEN) -> np.ndarray:
    """(N, 4) int64 ``[seq_idx, start, edge, strand]`` rows of every sequence's 3'-open candidates -- append them to
    the pipeline's complete ``orf_data`` to score both kinds in one ``score_candidates`` call."""
    rows = [(i, a, b, st) for i, s in enumerate(sequences) for a, b, st in open3_candidates(s, table, min_len)]
    return np.array(rows, np.int64).reshape(-1, 4)


def split_rows(positions, seq_ids, strands, scores, open3_keys: Set[Tuple[int, int, int, int]], n_seqs: int):
    """Per-key argmax of scored candidates -> per sequence ``(C, P3)`` float64 (k, 4) arrays.

    ``open3_keys``: set of ``(seq_idx, start, edge, strand)`` marking 3'-open candidates (everything else is
    complete). Key = (seq, kind, strand, stop on + / start on -); the first maximum in scoring order wins (as the
    engine's argmax); rows are emitted in first-seen key order."""
    best: Dict[Tuple[int, int, int, int], Tuple[Cand, float]] = {}
    for (a, b), si, st, v in zip(positions, seq_ids, strands, scores):
        a, b, si, st, v = int(a), int(b), int(si), int(st), float(v)
        k = 1 if (si, a, b, st) in open3_keys else 0
        key = (si, k, st, _stop_key(a, b, st))
        if key not in best or v > best[key][1]:
            best[key] = ((a, b, st), v)
    per: List[Tuple[list, list]] = [([], []) for _ in range(n_seqs)]
    for (si, k, _st, _x), (c, v) in best.items():
        per[si][k].append((c[0], c[1], c[2], v))
    return [(np.array(c, np.float64).reshape(-1, 4), np.array(p, np.float64).reshape(-1, 4)) for c, p in per]


def score_rows(
    pipeline, sequences: Sequence[str], table: int = 11, with_open3: bool = True, min_len: int = MINLEN
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Score complete + 3'-open candidates of ``sequences`` through the shared inference core
    (``pipeline.score_candidates`` with precomputed ``orf_data``) -> per sequence raw ``(C, P3)`` rows (softmax
    probability of class 1, float32 values). One call; pack sequences yourself (see :func:`score_rows_packed`)."""
    import torch

    cands: List[Tuple[int, int, int, int]] = []
    o3: Set[Tuple[int, int, int, int]] = set()
    for i, s in enumerate(sequences):
        cands += [(i, a, b, st) for a, b, st in complete_candidates(s, table, min_len)]
        if with_open3:
            o = [(i, a, b, st) for a, b, st in open3_candidates(s, table, min_len)]
            cands += o
            o3.update(o)
    empty = [(np.zeros((0, 4)), np.zeros((0, 4))) for _ in sequences]
    if not cands:
        return empty
    with torch.inference_mode():
        logits, positions, seq_ids, strands, _f, _n = pipeline.score_candidates(
            list(sequences), orf_data=np.array(cands, dtype=np.int64)
        )
    if logits is None or len(positions) == 0:
        return empty
    sc = torch.softmax(logits.float(), dim=1)[:, 1].numpy()
    return split_rows(positions, seq_ids, strands, sc, o3, len(sequences))


def score_rows_packed(pipeline, sequences: Iterable[str], table: int = 11, pack_bp: int = 400_000):
    """:func:`score_rows` over sequences packed into calls of about ``pack_bp`` bases."""
    out, batch, bp = [], [], 0
    for s in sequences:
        batch.append(s)
        bp += len(s)
        if bp >= pack_bp:
            out += score_rows(pipeline, batch, table)
            batch, bp = [], 0
    if batch:
        out += score_rows(pipeline, batch, table)
    return out
