"""Partial-gene calling: features, classifiers and the call logic (the Python twin of the C++ engine's partial-gene
step).

Behavioral contract, pinned by ``tests/inference/test_partial_genes.py`` and the C++ goldens: the same groups / frames
/ feature values (tolerance 0), bit-equal probabilities and identical call lists in both backends. Start / stop
codon sets come from the RESOLVED genetic code via :mod:`gene_finder.codon_table` instead of a hard-coded table 11.
The C++ twin is ``gene_finder_cpp/src/partial_genes_contig.cpp`` (``wiki/Partial-Genes-Cpp.md``, "How it runs"); the
user-level description is ``wiki/Partial-Genes.md``.

"v0" below means the engine's complete calls without the partial-gene step: the WIS survivors of the raw ``C`` rows
that pass the length threshold (what ``predict`` outputs without ``--partial-genes``).

Per contig the inputs are the network's RAW per-key argmax rows (forward 0-based half-open coordinates):

* ``C[i]  = (start, stop, strand, score)`` -- complete candidates, best start per (strand, biological stop);
* ``P3[k] = (start, edge, strand, score)`` -- 3'-open candidates (see :mod:`.candidates`), best start per
  (strand, frame-aligned 3' edge).

and the output is a list of calls of kind ``c`` (complete), ``p5`` (5'-open: start off the contig), ``p3``
(3'-open: stop off the contig) or ``p53`` (both ends open). Numpy + stdlib only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from gene_finder.inference.thresholds_sidecar import LEN_EDGES
from gene_finder.preprocess.fasta import revcomp

from ..wis import _wis_dp

# ----------------------------------------------------------------------------- constants (frozen; = bundle constants)
MINLEN = 90  # min ORF / open-stretch length (bp)
MIN_INSIDE = 90  # 5'-open group: oriented end-of-stop coordinate must be >= this
OVL_COMP = 60  # competitor overlap (bp) for m0_comp / m0_p3comp
WIS_BUDGET = 60  # engine WIS overlap budget
N_START_MIN_DIST = 90  # n_starts counts start codons >= this far upstream of the group's end
NO_ROW_SCORE = -0.1
NO_ROW_RELPOS = -1.0
HEX_SCALE_LOG2 = 24
DEFAULT_LENGTH_EDGES = tuple(LEN_EDGES[:-1])  # (0, 150, 240, 360, 600): the sidecar bins, last one open-ended

KIND_COMPLETE, KIND_P5, KIND_P3, KIND_BOTH = "c", "p5", "p3", "p53"
KINDS = (KIND_COMPLETE, KIND_P5, KIND_P3, KIND_BOTH)

F5_NAMES = [
    "open_len",
    "frame",
    "frag_len",
    "llr",
    "llr_max_other",
    "llr_delta",
    "llr_rank",
    "llr_mean_other",
    "gc_region",
    "gc3_region",
    "gc_frag",
    "n_starts",
    "m0_score",
    "m0_relpos",
    "m0_comp",
    "m0_p3comp",
]
F3_NAMES = [
    "len",
    "frag_len",
    "fully_open",
    "start_from_edge",
    "start_from_upstop",
    "n_upstream_starts",
    "llr",
    "llr_max_other",
    "llr_delta",
    "llr_rank",
    "gc_frag",
    "m0_p3score",
]
FF_NAMES = ["len", "frag_len", "llr", "llr_max_other", "llr_delta", "llr_rank", "gc_frag", "p3max"]

# Prodigal-style GFF ``partial=XY`` (X = left / lower forward coordinate open, Y = right open), by (strand, kind)
PARTIAL_FROM_KIND: Dict[Tuple[int, str], str] = {
    (1, KIND_COMPLETE): "00",
    (-1, KIND_COMPLETE): "00",
    (1, KIND_P5): "10",
    (1, KIND_P3): "01",
    (-1, KIND_P5): "01",
    (-1, KIND_P3): "10",
    (1, KIND_BOTH): "11",
    (-1, KIND_BOTH): "11",
}
KIND_FROM_PARTIAL: Dict[Tuple[int, str], str] = {(st, p): k for (st, k), p in PARTIAL_FROM_KIND.items()}

_B2I = np.full(256, -1, np.int64)
for _i, _b in enumerate(b"ACGT"):
    _B2I[_b] = _i


# ----------------------------------------------------------------------------- genetic code
def codon_sets(table: int) -> Tuple[frozenset, frozenset]:
    """(starts, stops) of a resolved NCBI table via the shared codon-table module (11: TAA/TAG/TGA; 4, 25: TAA/TAG;
    starts ATG/GTG/TTG for all -- the ORF finder's start set). Raises ``ValueError`` for unsupported tables."""
    from gene_finder.codon_table import PROKARYOTIC_TABLES, start_set_for, stop_set_for

    t = int(table)
    if t not in PROKARYOTIC_TABLES:
        raise ValueError(f"partial genes support NCBI tables {sorted(PROKARYOTIC_TABLES)}, not {t}")
    return frozenset(start_set_for(t)), frozenset(stop_set_for(t))


# ----------------------------------------------------------------------------- sequence helpers
def norm_seq(seq: str) -> str:
    """Upper-case only; every other byte (N, IUPAC, U, '-') is kept: never a start / stop, invalidates hexamers."""
    return seq.upper()


def hex_track(o: str) -> np.ndarray:
    """int64[n-5]: 12-bit hexamer id (A=0,C=1,G=2,T=3; first base most significant) at each oriented position p
    (covering [p, p+6)); -1 if any byte is not A/C/G/T. Empty if n < 6."""
    c = _B2I[np.frombuffer(o.encode("latin-1"), np.uint8)]
    n = len(c)
    if n < 6:
        return np.zeros(0, np.int64)
    m = n - 5
    idx = np.zeros(m, np.int64)
    ok = np.ones(m, bool)
    for j in range(6):
        x = c[j : j + m]
        ok &= x >= 0
        idx = (idx << 2) | np.where(x >= 0, x, 0)
    idx[~ok] = -1
    return idx


class Contig:
    """Per-contig precomputation shared by all partial-gene features (oriented sequences, GC, hexamer LLR tracks)."""

    def __init__(self, seq: str, hex_table=None, table: int = 11):
        self.s = norm_seq(seq)
        self.n = n = len(self.s)
        self.o = {1: self.s, -1: revcomp(self.s)}
        self.starts, self.stops = codon_sets(table)
        gc = self.s.count("G") + self.s.count("C")
        self.gc = gc / max(1, n)
        self.qv: Dict[int, np.ndarray] = {}
        self.ok: Dict[int, np.ndarray] = {}
        if hex_table is None:  # codon scans only (open5 flags)
            return
        tab = hex_table.row(self.gc)
        for st in (1, -1):
            t = hex_track(self.o[st])
            self.ok[st] = t >= 0
            self.qv[st] = np.where(t >= 0, tab[np.maximum(t, 0)], 0).astype(np.int64)

    def mean_llr(self, st: int, lo: int, hi: int) -> float:
        """Mean hexamer LLR over codon-aligned oriented positions lo, lo+3, ... with p + 6 <= hi (exact int64 sum)."""
        m = len(self.qv[st])
        top = min(hi - 5, m)
        if lo >= top:
            return 0.0
        sl = slice(lo, top, 3)
        cnt = int(self.ok[st][sl].sum())
        if cnt == 0:
            return 0.0
        tot = int(self.qv[st][sl].sum())
        return (float(tot) / float(cnt)) * (2.0**-HEX_SCALE_LOG2)

    def llr6(self, st: int, lo: int, hi: int):
        """(this, [5 others]) for the oriented span [lo, hi) of strand st: others = frames lo+1, lo+2 on the same
        strand, then the 3 frames n-hi, n-hi+1, n-hi+2 of the opposite strand over [n-hi, n-lo)."""
        this = self.mean_llr(st, lo, hi)
        oth = [self.mean_llr(st, lo + 1, hi), self.mean_llr(st, lo + 2, hi)]
        olo, ohi = self.n - hi, self.n - lo
        oth += [self.mean_llr(-st, olo + k, ohi) for k in range(3)]
        return this, oth

    def is_stop(self, st: int, p: int) -> bool:
        return self.o[st][p : p + 3] in self.stops

    def is_start(self, st: int, p: int) -> bool:
        return self.o[st][p : p + 3] in self.starts


def _llr_block(this, oth):
    mx = oth[0]
    for x in oth[1:]:
        if x > mx:
            mx = x
    rank = 1 + sum(1 for x in oth if x > this)
    sm = 0.0
    for x in oth:
        sm += x
    return [this, mx, this - mx, float(rank), sm / 5.0]


def _gc_frac(s: str) -> float:
    return (s.count("G") + s.count("C")) / max(1, len(s))


def _stop_key(a: int, b: int, st: int) -> int:
    return b if st == 1 else a


def as_rows(rows) -> np.ndarray:
    """Any (k, 4) row container -> float64 (k, 4) (``[start, stop|edge, strand, score]``)."""
    return np.asarray(rows, np.float64).reshape(-1, 4)


# ----------------------------------------------------------------------------- 5'-open groups
def open_groups(ctg: Contig) -> List[Tuple[int, int, int, int, int]]:
    """[(strand, frame, end, lo, hi)]: per strand (+1 then -1) and frame f, the first in-frame stop scanning the
    oriented sequence from f; ``end`` = oriented coordinate after that stop. Kept iff a stop exists and
    end >= MIN_INSIDE. Forward extent (lo, hi) = (f, end) on +, (n-end, n-f) on -."""
    n = ctg.n
    out = []
    for st in (1, -1):
        for f in range(3):
            p = f
            while p + 3 <= n and not ctg.is_stop(st, p):
                p += 3
            if p + 3 > n:
                continue
            end = p + 3
            if end < MIN_INSIDE:
                continue
            out.append((1, f, end, f, end) if st == 1 else (-1, f, end, n - end, n - f))
    return out


def row_index(C) -> Dict[Tuple[int, int], int]:
    return {(int(r[2]), _stop_key(int(r[0]), int(r[1]), int(r[2]))): i for i, r in enumerate(C)}


def _max_overlapping(R: np.ndarray, lo: int, hi: int, skip: Optional[int] = None) -> float:
    """max(0.0, max score of rows overlapping [lo, hi) by >= OVL_COMP bp), excluding row ``skip``."""
    if not len(R):
        return 0.0
    m = (np.minimum(R[:, 1], hi) - np.maximum(R[:, 0], lo)) >= OVL_COMP
    if skip is not None:
        m[skip] = False
    if not m.any():
        return 0.0
    return max(0.0, float(R[m, 3].max()))


def feats5(ctg: Contig, groups, C, P3) -> np.ndarray:
    """float64[len(groups), 16] (F5_NAMES) for the 5'-open groups of this contig."""
    n = ctg.n
    C, P3 = as_rows(C), as_rows(P3)
    X = np.zeros((len(groups), len(F5_NAMES)), np.float64)
    lut = row_index(C)
    for gi, (st, f, end, lo, hi) in enumerate(groups):
        o = ctg.o[st]
        olen = end - f
        this, oth = ctg.llr6(st, f, end - 3)
        reg = o[f : end - 3]
        ns = 0
        q = end - N_START_MIN_DIST
        while q >= f:
            ns += ctg.is_start(st, q)
            q -= 3
        row = (
            [float(olen), float(f), float(n)]
            + _llr_block(this, oth)
            + [_gc_frac(reg), _gc_frac(reg[2::3]), ctg.gc, float(ns)]
        )
        i = lut.get((st, hi if st == 1 else lo))
        if i is None:
            row += [NO_ROW_SCORE, NO_ROW_RELPOS]
        else:
            a, b = int(C[i, 0]), int(C[i, 1])
            start_o = a if st == 1 else n - b
            row += [float(C[i, 3]), (start_o - f) / max(1, olen)]
        row += [_max_overlapping(C, lo, hi, skip=i), _max_overlapping(P3, lo, hi)]
        X[gi] = row
    return X


# ----------------------------------------------------------------------------- 3'-open rows + full frames
def feats3(ctg: Contig, P3) -> np.ndarray:
    """float64[len(P3), 12] (F3_NAMES), one row per P3 row in P3 order."""
    n = ctg.n
    P3 = as_rows(P3)
    X = np.zeros((len(P3), len(F3_NAMES)), np.float64)
    for k, r in enumerate(P3):
        a, b, st = int(r[0]), int(r[1]), int(r[2])
        start_o = a if st == 1 else n - b
        end_o = b if st == 1 else n - a
        f = start_o % 3
        fully = 1.0
        p = f
        while p + 3 <= start_o:
            if ctg.is_stop(st, p):
                fully = 0.0
                break
            p += 3
        p = start_o - 3
        while p >= 0 and not ctg.is_stop(st, p):
            p -= 3
        up_lo = p + 3 if p >= 0 else f
        nst = sum(1 for q in range(up_lo, start_o, 3) if ctg.is_start(st, q))
        this, oth = ctg.llr6(st, start_o, end_o)
        blk = _llr_block(this, oth)
        X[k] = (
            [float(end_o - start_o), float(n), fully, float(start_o), float(start_o - up_lo), float(nst)]
            + blk[:4]
            + [ctg.gc, float(r[3])]
        )
    return X


def full_frames(ctg: Contig, P3):
    """([(lo, hi, strand)], float64[k, 8] FF_NAMES): strand +1 then -1, frame 0..2; frame [f, end) with
    end = f + 3*floor((n-f)/3), kept iff end - f >= MINLEN and no in-frame stop at f, f+3, ..., end-3."""
    n = ctg.n
    P3 = as_rows(P3)
    out, X = [], []
    for st in (1, -1):
        for f in range(3):
            end = f + 3 * ((n - f) // 3)
            if end - f < MINLEN:
                continue
            if any(ctg.is_stop(st, p) for p in range(f, end - 2, 3)):
                continue
            this, oth = ctg.llr6(st, f, end)
            sc = [float(r[3]) for r in P3 if int(r[2]) == st and ((int(r[0]) if st == 1 else n - int(r[1])) % 3) == f]
            p3max = max(sc) if sc else NO_ROW_SCORE
            out.append((f, end, 1) if st == 1 else (n - end, n - f, -1))
            X.append([float(end - f), float(n)] + _llr_block(this, oth)[:4] + [ctg.gc, p3max])
    return out, np.array(X, np.float64).reshape(-1, len(FF_NAMES))


# ----------------------------------------------------------------------------- WIS + thresholds
def len_bin(L: int, edges: Sequence[int] = DEFAULT_LENGTH_EDGES) -> int:
    """Length-threshold bin of an ORF length (``stop - start``): bin i = [edges[i], edges[i+1]), last open-ended.

    The same binning as ``post_processing.length_threshold.apply_length_conditional_threshold`` (bins by ``max_len``
    = ``edges[i+1]``), kept as a per-length lookup over the bundle's ``length_edges``: that function returns a
    keep-mask, not the bin, and this one also refuses lengths below ``edges[0]``."""
    if L < edges[0]:
        raise ValueError(L)
    for i in range(len(edges) - 1, -1, -1):
        if L >= edges[i]:
            return i
    raise ValueError(L)


def wis_keep(lo, hi, w, budget: int = WIS_BUDGET) -> np.ndarray:
    """Cross-strand WIS on one contig with the FINAL float64 weights ``w``; rows sorted by (hi, lo) with a STABLE
    sort over the input order, then the engine's DP (take iff strictly better): the shared
    :func:`..wis._wis_dp`, as ``apply_wis`` runs it per sequence."""
    n = len(lo)
    keep = np.zeros(n, bool)
    if n == 0:
        return keep
    lo = np.asarray(lo, np.int64)
    hi = np.asarray(hi, np.int64)
    order = np.lexsort((lo, hi))  # stable
    keep[order[_wis_dp(np.asarray(w, np.float64)[order], lo[order], hi[order], budget)]] = True
    return keep


def complete_weights(C) -> np.ndarray:
    C = as_rows(C)
    return C[:, 3].astype(np.float32).astype(np.float64) * (C[:, 1] - C[:, 0]).astype(np.float64)


def open5_flags(ctg: Contig, C) -> np.ndarray:
    """Per C row: no in-frame stop between the oriented 5' edge and its start (only needed when ``dc != 0``)."""
    n = ctg.n
    C = as_rows(C)
    out = np.zeros(len(C), bool)
    for i, r in enumerate(C):
        a, b, st = int(r[0]), int(r[1]), int(r[2])
        so = a if st == 1 else n - b
        p = so - 3
        while p >= 0 and not ctg.is_stop(st, p):
            p -= 3
        out[i] = p < 0
    return out


class Prepared:
    """Parameter-free per-contig state: rows, base length thresholds per C row, the engine's v0 WIS keep mask."""

    def __init__(
        self,
        n: int,
        C,
        P3,
        thr_bins: Sequence[float],
        keep0=None,
        open_flags=None,
        length_edges: Sequence[int] = DEFAULT_LENGTH_EDGES,
    ):
        self.n = int(n)
        self.C = as_rows(C)
        self.P3 = as_rows(P3)
        self.thr = np.array([thr_bins[len_bin(int(r[1] - r[0]), length_edges)] for r in self.C], np.float64)
        if keep0 is None:
            keep0 = wis_keep(self.C[:, 0], self.C[:, 1], complete_weights(self.C))
        self.keep0 = np.asarray(keep0, bool)
        self.open = np.zeros(len(self.C), bool) if open_flags is None else np.asarray(open_flags, bool)

    def v0_mask(self) -> np.ndarray:
        """The engine's complete calls without partial genes (v0): the WIS survivors that pass the float32 length threshold."""
        if not len(self.C):
            return np.zeros(0, bool)
        return self.keep0 & (self.C[:, 3].astype(np.float32) >= self.thr.astype(np.float32))


def lock_active(n: int, prm: Dict, reranked: bool = False) -> bool:
    if reranked:  # the engine re-ranked this contig: its complete calls must stay the engine's
        return True
    if "lock_min_len" in prm:
        return n >= int(prm["lock_min_len"])
    return bool(prm.get("lock", False))


def decide_calls(q: Prepared, groups, p5, p3, full, pfull, prm: Dict, engine_complete=None, reranked: bool = False):
    """The partial-gene decision. Returns ``(calls, info)``; calls = ``[(lo, hi, strand, kind)]`` in
    output order (C rows first, then appended rows; in lock mode the engine's complete calls first).

    prm keys: dc, tp5, s5, tp3, use_p3, t53, s53, lock_min_len. ``engine_complete``: optional
    ``[(lo, hi, strand, ...)]`` = the engine's final complete calls (needed in lock mode on a re-ranked contig;
    default = v0 from the raw rows). ``p3=None`` -> the raw P3 score is used."""
    C, P3 = q.C, q.P3
    nC = len(C)
    dc, tp5, s5, tp3 = prm["dc"], prm["tp5"], prm["s5"], prm["tp3"]
    lock = lock_active(q.n, prm, reranked)
    a = C[:, 0].astype(np.int64).copy()
    b = C[:, 1].astype(np.int64).copy()
    st = C[:, 2].astype(np.int64).copy()
    w = complete_weights(C) if nC else np.zeros(0)
    kind = [KIND_COMPLETE] * nC
    thr_f = (q.thr + np.where(q.open, dc, 0.0)).astype(np.float32)
    emit = C[:, 3].astype(np.float32) >= thr_f if nC else np.zeros(0, bool)
    lut = row_index(C)
    A, B, S, W, K = [], [], [], [], []
    changed = False
    for (gst, f, end, lo, hi), pr in zip(groups, p5):
        i = lut.get((gst, hi if gst == 1 else lo))
        if i is not None and emit[i]:
            continue
        if not (pr >= tp5):
            continue
        changed = True
        if i is not None:
            a[i], b[i], w[i], kind[i], emit[i] = lo, hi, (s5 * pr) * float(hi - lo), KIND_P5, True
        else:
            A.append(lo)
            B.append(hi)
            S.append(gst)
            W.append((s5 * pr) * float(hi - lo))
            K.append(KIND_P5)
    if len(P3):
        use_raw = p3 is None or not prm.get("use_p3", True)
        ps = P3[:, 3].astype(np.float32).astype(np.float64) if use_raw else p3
        for r, v in zip(P3, ps):
            if v >= tp3:
                A.append(int(r[0]))
                B.append(int(r[1]))
                S.append(int(r[2]))
                W.append(float(v) * float(int(r[1]) - int(r[0])))
                K.append(KIND_P3)
                changed = True
    if prm.get("s53", 0.0) > 0:
        for (lo, hi, gst), v in zip(full, pfull):
            if v >= prm["t53"]:
                A.append(lo)
                B.append(hi)
                S.append(gst)
                W.append((prm["s53"] * v) * float(hi - lo))
                K.append(KIND_BOTH)
                changed = True
    na = len(A)
    if na:
        a = np.concatenate([a, np.array(A, np.int64)])
        b = np.concatenate([b, np.array(B, np.int64)])
        st = np.concatenate([st, np.array(S, np.int64)])
        w = np.concatenate([w, np.array(W, np.float64)])
        kind += K
        emit = np.concatenate([emit, np.ones(na, bool)])
    if len(a) == 0:
        calls = (
            [(int(x[0]), int(x[1]), int(x[2]), KIND_COMPLETE) for x in engine_complete]
            if (lock and engine_complete)
            else []
        )
        return calls, dict(changed=False, lock=lock)
    keep = q.keep0.copy() if not changed else wis_keep(a, b, w)
    if not lock:
        sel = [i for i in range(len(a)) if keep[i] and emit[i]]
        return [(int(a[i]), int(b[i]), int(st[i]), kind[i]) for i in sel], dict(changed=changed, lock=lock)
    # complete-call lock: complete calls := the engine's calls (unchanged, in their order); a partial WIS survivor
    # is appended (in row order) only if it overlaps no such complete call by more than WIS_BUDGET bp.
    if engine_complete is None:
        v0 = q.v0_mask()
        engine_complete = [(int(C[j, 0]), int(C[j, 1]), int(C[j, 2])) for j in range(nC) if v0[j]]
    out = [(int(x[0]), int(x[1]), int(x[2]), KIND_COMPLETE) for x in engine_complete]
    for i in range(len(a)):
        if not (keep[i] and emit[i]) or kind[i] == KIND_COMPLETE:
            continue
        if all(min(int(b[i]), int(x[1])) - max(int(a[i]), int(x[0])) <= WIS_BUDGET for x in engine_complete):
            out.append((int(a[i]), int(b[i]), int(st[i]), kind[i]))
    return out, dict(changed=changed, lock=lock)


# ----------------------------------------------------------------------------- results
@dataclass(frozen=True)
class PartialCall:
    """One final call. ``start``/``stop``: forward 0-based half-open; partial calls run to the frame-aligned contig
    edge(s). ``score``: complete -> the engine's score; p5 / p3 / p53 -> the classifier probability (p3: the raw P3
    score when ``use_p3`` is off)."""

    start: int
    stop: int
    strand: int
    kind: str
    score: float

    @property
    def partial(self) -> str:
        """Prodigal-style GFF ``partial`` flag (forward left/right open): 00, 10, 01 or 11."""
        return PARTIAL_FROM_KIND[(self.strand, self.kind)]

    @property
    def is_partial(self) -> bool:
        return self.kind != KIND_COMPLETE

    @property
    def open5(self) -> bool:
        return self.kind in (KIND_P5, KIND_BOTH)

    @property
    def open3(self) -> bool:
        return self.kind in (KIND_P3, KIND_BOTH)

    def frame(self, contig_len: int) -> int:
        """Oriented 5'-end coordinate mod 3 (the ORF finder's frame convention)."""
        return self.start % 3 if self.strand == 1 else (contig_len - self.stop) % 3


def call_scores(calls, det: Dict, C, P3, engine_complete=None) -> List[float]:
    """Score per call (see :class:`PartialCall`). Complete calls take the score carried by ``engine_complete``
    entries ``(lo, hi, strand, score)`` when given (re-ranked contigs), else the raw C-row score (float32)."""
    C, P3 = as_rows(C), as_rows(P3)
    cs = {(int(r[0]), int(r[1]), int(r[2])): float(np.float32(r[3])) for r in C}
    if engine_complete is not None:
        for x in engine_complete:
            if len(x) > 3:
                cs[(int(x[0]), int(x[1]), int(x[2]))] = float(x[3])
    g5 = {(g[0], g[4] if g[0] == 1 else g[3]): float(p) for g, p in zip(det["groups"], det["p5"])}
    use_raw = not det.get("use_p3", True)
    p3 = {
        (int(r[0]), int(r[1]), int(r[2])): (float(np.float32(r[3])) if use_raw else float(p))
        for r, p in zip(P3, det["p3"])
    }
    pf = {tuple(f): float(p) for f, p in zip(det["full"], det["pfull"])}
    out = []
    for lo, hi, st, k in calls:
        if k == KIND_COMPLETE:
            out.append(cs[(lo, hi, st)])
        elif k == KIND_P5:
            out.append(g5[(st, hi if st == 1 else lo)])
        elif k == KIND_P3:
            out.append(p3[(lo, hi, st)])
        else:
            out.append(pf[(lo, hi, st)])
    return out


@dataclass
class ContigFeatures:
    """Parameter-free partial-gene state of one contig: groups, full frames, feature matrices and the prepared rows."""

    n: int
    groups: list
    full: list
    X5: np.ndarray
    X3: np.ndarray
    XF: np.ndarray
    prepared: "Prepared"


def contig_features(
    seq: str,
    C,
    P3,
    hex_table,
    table: int = 11,
    thr_bins: Sequence[float] = (),
    length_edges: Sequence[int] = DEFAULT_LENGTH_EDGES,
    keep0=None,
    with_open_flags: bool = False,
) -> ContigFeatures:
    """Everything the partial-gene step computes for a contig before the classifiers (groups, frames, features)."""
    ctg = Contig(seq, hex_table, table)
    C, P3 = as_rows(C), as_rows(P3)
    G = open_groups(ctg)
    X5 = feats5(ctg, G, C, P3)
    X3 = feats3(ctg, P3)
    full, XF = full_frames(ctg, P3)
    of = open5_flags(ctg, C) if with_open_flags else None
    q = Prepared(ctg.n, C, P3, thr_bins, keep0=keep0, open_flags=of, length_edges=length_edges)
    return ContigFeatures(ctg.n, G, full, X5, X3, XF, q)


class PartialGeneCaller:
    """Runs the partial-gene step on contigs with a loaded :class:`~.assets.PartialGeneBundle`.

    >>> caller = PartialGeneCaller(PartialGeneBundle.load("lean_cl1_edge.partial/v3_bundle.json"))
    >>> calls, detail = caller.call_contig(seq, C, P3, table=11)
    >>> results = caller.call_many([dict(seq=s, C=c, P3=p, table=11) for s, (c, p) in zip(seqs, rows)])

    :meth:`call_many` batches the classifier inference over contigs (rows are independent, so probabilities are
    bit-identical to the per-contig path) -- use it for many short contigs.
    """

    def __init__(self, bundle, params: Optional[Dict] = None):
        self.bundle = bundle
        self.params = dict(bundle.params if params is None else params)

    def supports_table(self, table: int) -> bool:
        return self.bundle.supports_table(table)

    def features(self, seq: str, C, P3, table: int = 11, keep0=None, prm: Optional[Dict] = None) -> ContigFeatures:
        prm = self.params if prm is None else prm
        B = self.bundle
        return contig_features(
            seq, C, P3, B.hex, table, B.thr_bins, B.length_edges, keep0=keep0, with_open_flags=prm["dc"] != 0
        )

    def _decide(self, cf: ContigFeatures, p5, p3, pf, prm, engine_complete, reranked):
        calls, info = decide_calls(
            cf.prepared, cf.groups, p5, p3, cf.full, pf, prm, engine_complete=engine_complete, reranked=reranked
        )
        return calls, dict(
            groups=cf.groups,
            X5=cf.X5,
            p5=p5,
            X3=cf.X3,
            p3=p3,
            full=cf.full,
            XF=cf.XF,
            pfull=pf,
            use_p3=bool(prm.get("use_p3", True)),
            **info,
        )

    def run_contig(
        self,
        seq: str,
        C,
        P3,
        table: int = 11,
        keep0=None,
        prm: Optional[Dict] = None,
        engine_complete=None,
        reranked: bool = False,
    ):
        """The full partial-gene step on one contig from raw rows -> ``(calls [(lo, hi, strand, kind)], detail)`` (detail carries the
        groups, feature matrices, probabilities, full frames, ``lock`` and ``changed``)."""
        B = self.bundle
        prm = self.params if prm is None else prm
        cf = self.features(seq, C, P3, table, keep0, prm)
        p5 = B.f5.proba(cf.X5) if len(cf.groups) else np.zeros(0)
        p3 = B.f3.proba(cf.X3) if len(cf.X3) else np.zeros(0)
        pf = B.ff.proba(cf.XF) if len(cf.full) else np.zeros(0)
        return self._decide(cf, p5, p3, pf, prm, engine_complete, reranked)

    def _disabled(self, seq, C, P3, keep0, engine_complete):
        q = Prepared(len(seq), C, P3, self.bundle.thr_bins, keep0=keep0, length_edges=self.bundle.length_edges)
        if engine_complete is None:
            v0 = q.v0_mask()
            engine_complete = [(int(r[0]), int(r[1]), int(r[2]), float(np.float32(r[3]))) for r, m in zip(C, v0) if m]
        calls = [(int(x[0]), int(x[1]), int(x[2]), KIND_COMPLETE) for x in engine_complete]
        det = dict(
            groups=[],
            p5=np.zeros(0),
            p3=np.zeros(0),
            full=[],
            pfull=np.zeros(0),
            lock=True,
            changed=False,
            disabled=True,
        )
        scores = call_scores(calls, det, C, P3, engine_complete)
        return [PartialCall(*c, s) for c, s in zip(calls, scores)], det

    def call_contig(
        self, seq: str, C, P3, table: int = 11, keep0=None, engine_complete=None, reranked: bool = False
    ) -> Tuple[List[PartialCall], Dict]:
        """Partial-gene calls as :class:`PartialCall` objects (with scores and partial flags). For a genetic code the bundle
        does not support, the step is disabled: the engine's complete calls (or v0 from the raw rows) are returned."""
        C, P3 = as_rows(C), as_rows(P3)
        if not self.supports_table(table):
            return self._disabled(seq, C, P3, keep0, engine_complete)
        calls, det = self.run_contig(
            seq, C, P3, table=table, keep0=keep0, engine_complete=engine_complete, reranked=reranked
        )
        scores = call_scores(calls, det, C, P3, engine_complete)
        return [PartialCall(*c, s) for c, s in zip(calls, scores)], det

    def call_many(self, contigs: Sequence[Dict]) -> List[Tuple[List[PartialCall], Dict]]:
        """Batched :meth:`call_contig`. Each item: ``dict(seq, C, P3[, table=11, keep0, engine_complete,
        reranked])``. Returns one ``(calls, detail)`` per item, in input order."""
        B, prm = self.bundle, self.params
        out: List = [None] * len(contigs)
        feats = []
        for j, it in enumerate(contigs):
            C, P3 = as_rows(it["C"]), as_rows(it["P3"])
            table = int(it.get("table", 11))
            if not self.supports_table(table):
                out[j] = self._disabled(it["seq"], C, P3, it.get("keep0"), it.get("engine_complete"))
                continue
            feats.append((j, C, P3, self.features(it["seq"], C, P3, table, it.get("keep0"), prm)))

        def batched(forest, mats):
            sizes = [len(m) for m in mats]
            if not sum(sizes):
                return [np.zeros(0) for _ in mats]
            p = forest.proba(np.concatenate([m for m in mats if len(m)]))
            return np.split(p, np.cumsum(sizes)[:-1])

        P5 = batched(B.f5, [cf.X5 for _, _, _, cf in feats])
        P3s = batched(B.f3, [cf.X3 for _, _, _, cf in feats])
        PF = batched(B.ff, [cf.XF for _, _, _, cf in feats])
        for (j, C, P3, cf), p5, p3, pf in zip(feats, P5, P3s, PF):
            it = contigs[j]
            eng = it.get("engine_complete")
            calls, det = self._decide(cf, p5, p3, pf, prm, eng, bool(it.get("reranked", False)))
            scores = call_scores(calls, det, C, P3, eng)
            out[j] = ([PartialCall(*c, s) for c, s in zip(calls, scores)], det)
        return out
