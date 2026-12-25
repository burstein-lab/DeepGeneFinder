"""Scoring gene callers on contigs / genome fragments: protocols P0, P1, P2.

Definitions: wiki/Reproduce.md#scoring-calls-on-contigs-p0-p1-p2.

A call is ``(start, stop, strand, kind)`` in fragment-local forward 0-based half-open coordinates; ``kind`` in
{``'c'`` complete, ``'p5'`` 5'-partial (start unknown, runs to the 5' edge), ``'p3'`` 3'-partial (stop unknown, runs
to the 3' edge), ``'p53'`` both}. For partial calls only the inside boundary is used. Partial calls are read from a
GFF ``partial=XY`` attribute (Prodigal convention, forward left/right open) by :func:`read_calls`.

Gene classes w.r.t. a fragment ``[0, L)``:
  contained : start and stop inside                       -> the exact-match ground truth
  cut5      : stop inside, start outside (5'-cut)
  cut3      : start inside, stop outside (3'-cut)
  spanning  : both outside

Protocols
  P0  strict: every call scored exactly (start, stop, strand) against contained genes; only a complete call can be a
      TP (a partial call is always FP).
  P1  equal footing: partial calls (any kind != 'c') are dropped; a complete call whose strand+stop matches a cut5
      gene is neutral (neither TP nor FP); everything else exact vs contained genes.
  P2  partial-aware: GT = contained (exact match) + cut5 with >= 90 bp inside (matched on strand+stop by a 'c' or
      'p5' call) + cut3 with >= 90 bp inside (matched on strand+start by a 'c' or 'p3' call); each GT gene and each
      call match at most once; 'p53' calls are neutral, and so is an unmatched call that matches a cut gene with
      < 90 bp inside by the same rule (not truth, but not an error either).

Real assemblies (e.g. a MEGAHIT assembly): a fragment dict may carry ``ign`` -- genes (local coordinates) that could
not be lifted reliably onto the contig. They are removed from every GT class. Each protocol matches the calls first; a
call it leaves unmatched that overlaps an ignored gene on the same strand by >= 1 bp is then neutral (``neutral_ign``),
so a call that exactly matches a scoreable gene next to an ignored one still counts as a TP.

Stdlib only.
"""

from __future__ import annotations

import bisect
import gzip
import json
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from gene_finder.evaluation.metrics import bio_start_coord, bio_stop_coord, len_bin, prf_from_counts

BIN_NAMES = ["<150", "150-239", "240-359", "360-599", ">=600"]
MIN_INSIDE = 90
OV = 60
PROTOCOLS = ("P0", "P1", "P2")

# GFF partial=XY (X = forward-left open, Y = forward-right open) <-> call kind, by strand
KIND_FROM_PARTIAL = {
    (1, "00"): "c",
    (-1, "00"): "c",
    (1, "10"): "p5",
    (1, "01"): "p3",
    (-1, "01"): "p5",
    (-1, "10"): "p3",
    (1, "11"): "p53",
    (-1, "11"): "p53",
}
PARTIAL_FROM_KIND = {(st, k): p for (st, p), k in KIND_FROM_PARTIAL.items() if k != "c"}
PARTIAL_FROM_KIND[(1, "c")] = PARTIAL_FROM_KIND[(-1, "c")] = "00"

Call = Tuple[int, int, int, str]


stop_of = bio_stop_coord  # (start, stop, strand) -> biological stop coordinate
start_of = bio_start_coord


def kind_from_partial(strand: int, partial: Optional[str]) -> str:
    """Call kind from a GFF ``partial`` attribute (missing -> complete)."""
    return KIND_FROM_PARTIAL[(1 if strand == 1 else -1, partial or "00")]


class GeneIndex:
    """Contig-level genes ``{contig: set((start0, stop, strand))}`` -> fast overlap queries."""

    def __init__(self, genes_by_contig):
        self.idx = {}
        for c, gs in genes_by_contig.items():
            gl = sorted(gs)
            self.idx[c] = ([g[0] for g in gl], gl)

    def overlapping(self, contig, f0, f1, span=60000):
        """Genes overlapping ``[f0, f1)`` of ``contig``, in fragment-local coordinates (genes longer than ``span``
        that start more than ``span`` before ``f0`` are missed -- a fixed look-back window)."""
        if contig not in self.idx:
            return []
        starts, gl = self.idx[contig]
        lo = bisect.bisect_left(starts, f0 - span)
        hi = bisect.bisect_left(starts, f1)
        return [(s - f0, e - f0, st) for (s, e, st) in gl[lo:hi] if e > f0]


def gene_classes(ovl, L):
    """Split overlapping genes (local coordinates) into contained / cut5 / cut3 / spanning (cut genes carry their
    inside length as a 4th element)."""
    out = defaultdict(list)
    for s, e, st in ovl:
        start_in = (s >= 0) if st == 1 else (e <= L)
        stop_in = (e <= L) if st == 1 else (s >= 0)
        inside = min(e, L) - max(s, 0)
        if start_in and stop_in:
            out["contained"].append((s, e, st))
        elif stop_in:
            out["cut5"].append((s, e, st, inside))
        elif start_in:
            out["cut3"].append((s, e, st, inside))
        else:
            out["spanning"].append((s, e, st, inside))
    return out


def fp_class(call, gc):
    """Error class of a false-positive call (diagnostics only)."""
    s, e, st, kind = call
    if kind != "c":
        return "partial_call"
    k = stop_of(s, e, st)
    if any(g[2] == st and stop_of(*g[:3]) == k for g in gc["contained"]):
        return "b_start_error"
    if any(g[2] == st and stop_of(*g[:3]) == k for g in gc["cut5"]):
        return "a_cut_gene_same_stop"
    allg = [g[:3] for g in gc["contained"]] + [g[:3] for c in ("cut5", "cut3", "spanning") for g in gc[c]]
    edge = [g[:3] for c in ("cut5", "cut3", "spanning") for g in gc[c]]

    def ov(g):
        return min(e, g[1]) - max(s, g[0])

    if any(g[2] == st and stop_of(*g) % 3 == k % 3 and ov(g) >= OV for g in allg):
        return "e_same_frame_other_stop"
    if any(ov(g) >= OV for g in edge):
        return "c_shadow_of_cut_gene"
    if any(ov(g) >= OV for g in gc["contained"]):
        return "c2_shadow_of_contained_gene"
    return "d_unrelated"


def _dedup_calls(cl):
    """One call per ``(start, stop, strand)``, in first-seen order; among calls on the same coordinates the complete
    ('c') call is kept, else the smallest kind, so the choice does not depend on the order of the calls."""
    best = {}
    for c in cl:
        k = (c[0], c[1], c[2])
        if k not in best or (c[3] != "c", c[3]) < (best[k][3] != "c", best[k][3]):
            best[k] = c
    return list(best.values())


def score(frags, calls, gindex):
    """frags: list of dicts (gname, contig, f0, f1[, ign]); calls: list (per fragment) of call tuples;
    gindex: ``{gname: GeneIndex}``. Returns ``{'P0': ..., 'P1': ..., 'P2': ..., 'recall_by_gene_len': ...,
    'P2_recall_cut_by_inside_len': ...}``."""
    acc = {p: Counter() for p in PROTOCOLS}
    cls = {p: Counter() for p in ("P0", "P1")}
    rbin = {p: Counter() for p in ("P0", "P2")}
    for f, cl in zip(frags, calls):
        L = f["f1"] - f["f0"]
        gc = gene_classes(gindex[f["gname"]].overlapping(f["contig"], f["f0"], f["f1"]), L)
        ign = f.get("ign") or ()
        if ign:
            igs = set(tuple(g[:3]) for g in ign)
            for k in gc:
                gc[k] = [g for g in gc[k] if tuple(g[:3]) not in igs]

        def on_ign(c):
            """An unmatched call is neutral (not FP) when it overlaps an ignored gene on its strand."""
            return any(c[2] == g[2] and min(c[1], g[1]) > max(c[0], g[0]) for g in ign)

        gt = set(gc["contained"])
        cut5_stop = {(g[2], stop_of(*g[:3])) for g in gc["cut5"]}
        # ---- P0 (calls de-duplicated on coordinates, a 'c' call winning a tie so the result does not depend on the
        # call order; only a complete call can match exactly)
        cl = _dedup_calls(cl)
        hit = {(c[0], c[1], c[2]) for c in cl if c[3] == "c"} & gt
        for c in cl:
            if c[3] == "c" and (c[0], c[1], c[2]) in gt:
                acc["P0"]["tp"] += 1
            elif on_ign(c):
                acc["P0"]["neutral_ign"] += 1
            else:
                acc["P0"]["fp"] += 1
                cls["P0"][fp_class(c, gc)] += 1
        acc["P0"]["fn"] += len(gt - hit)
        for g in gt:
            b = len_bin(g[1] - g[0])
            rbin["P0"][("n", b)] += 1
            rbin["P0"][("hit", b)] += g in hit
        # ---- P1
        comp = [c for c in cl if c[3] == "c"]
        hit1 = set()
        for c in comp:
            k3 = (c[0], c[1], c[2])
            if k3 in gt and k3 not in hit1:
                acc["P1"]["tp"] += 1
                hit1.add(k3)
            elif (c[2], stop_of(*c[:3])) in cut5_stop:
                acc["P1"]["neutral"] += 1
            elif on_ign(c):
                acc["P1"]["neutral_ign"] += 1
            else:
                acc["P1"]["fp"] += 1
                cls["P1"][fp_class(c, gc)] += 1
        acc["P1"]["dropped_partial"] += len(cl) - len(comp)
        acc["P1"]["fn"] += len(gt - hit1)
        # ---- P2 (cut genes with < MIN_INSIDE bp inside are not truth; a call matching one on its inside boundary,
        # by the same rule as the >= MIN_INSIDE genes, is neutral)
        g5 = {(g[2], stop_of(*g[:3])): g for g in gc["cut5"] if g[3] >= MIN_INSIDE}
        g3 = {(g[2], start_of(*g[:3])): g for g in gc["cut3"] if g[3] >= MIN_INSIDE}
        s5 = {(g[2], stop_of(*g[:3])) for g in gc["cut5"] if g[3] < MIN_INSIDE}
        s3 = {(g[2], start_of(*g[:3])) for g in gc["cut3"] if g[3] < MIN_INSIDE}
        m_c, m5, m3 = set(), set(), set()
        for s, e, st, kind in cl:
            if kind == "p53":
                acc["P2"]["neutral"] += 1
                continue
            k3, ks, kb = (s, e, st), (st, stop_of(s, e, st)), (st, start_of(s, e, st))
            if kind == "c" and k3 in gt and k3 not in m_c:
                m_c.add(k3)
                acc["P2"]["tp_complete"] += 1
            elif kind in ("c", "p5") and ks in g5 and ks not in m5:
                m5.add(ks)
                acc["P2"]["tp_cut5"] += 1
            elif kind in ("c", "p3") and kb in g3 and kb not in m3:
                m3.add(kb)
                acc["P2"]["tp_cut3"] += 1
            elif (kind in ("c", "p5") and ks in s5) or (kind in ("c", "p3") and kb in s3):
                acc["P2"]["neutral"] += 1
                acc["P2"]["neutral_short_cut"] += 1
            elif on_ign((s, e, st)):
                acc["P2"]["neutral_ign"] += 1
            else:
                acc["P2"]["fp"] += 1
                acc["P2"]["fp_" + kind] += 1
        acc["P2"]["n_complete"] += len(gt)
        acc["P2"]["n_cut5"] += len(g5)
        acc["P2"]["n_cut3"] += len(g3)
        for k, g in g5.items():
            b = len_bin(g[3])
            rbin["P2"][("n5", b)] += 1
            rbin["P2"][("hit5", b)] += k in m5
        for k, g in g3.items():
            b = len_bin(g[3])
            rbin["P2"][("n3", b)] += 1
            rbin["P2"][("hit3", b)] += k in m3
    out = {}
    for p in ("P0", "P1"):
        a = acc[p]
        P, R, F = prf_from_counts(a["tp"], a["fp"], a["fn"])
        out[p] = dict(
            P=P, R=R, F1=F, tp=a["tp"], fp=a["fp"], fn=a["fn"], neutral_ign=a["neutral_ign"], fp_classes=dict(cls[p])
        )
        if p == "P1":
            out[p].update(neutral=a["neutral"], dropped_partial=a["dropped_partial"])
    a = acc["P2"]
    tp = a["tp_complete"] + a["tp_cut5"] + a["tp_cut3"]
    n = a["n_complete"] + a["n_cut5"] + a["n_cut3"]
    P, R, F = prf_from_counts(tp, a["fp"], n - tp)
    out["P2"] = dict(
        P=P,
        R=R,
        F1=F,
        tp=tp,
        fp=a["fp"],
        fn=n - tp,
        neutral=a["neutral"],
        neutral_short_cut=a["neutral_short_cut"],
        neutral_ign=a["neutral_ign"],
        **{
            k: a[k]
            for k in ("tp_complete", "tp_cut5", "tp_cut3", "n_complete", "n_cut5", "n_cut3", "fp_c", "fp_p5", "fp_p3")
        },
        recall_complete=a["tp_complete"] / max(1, a["n_complete"]),
        recall_cut5=a["tp_cut5"] / max(1, a["n_cut5"]),
        recall_cut3=a["tp_cut3"] / max(1, a["n_cut3"]),
    )
    rb = rbin["P0"]
    out["recall_by_gene_len"] = {
        BIN_NAMES[b]: dict(n=rb[("n", b)], recall=rb[("hit", b)] / max(1, rb[("n", b)])) for b in range(5)
    }
    rb = rbin["P2"]
    out["P2_recall_cut_by_inside_len"] = {
        BIN_NAMES[b]: dict(
            n5=rb[("n5", b)],
            recall5=rb[("hit5", b)] / max(1, rb[("n5", b)]),
            n3=rb[("n3", b)],
            recall3=rb[("hit3", b)] / max(1, rb[("n3", b)]),
        )
        for b in range(5)
    }
    return out


def score_one(f, cl, gindex):
    """Raw counts for one fragment: ``{'P0': (tp, fp, fn), 'P1': ..., 'P2': ...}`` (for bootstraps)."""
    r = score([f], [cl], gindex)
    return {p: (r[p]["tp"], r[p]["fp"], r[p]["fn"]) for p in PROTOCOLS}


def score_contigs(
    contig_lengths: Dict[str, int],
    calls_by_contig: Dict[str, Sequence[Call]],
    genes_by_contig: Dict[str, Iterable[Tuple[int, int, int]]],
    ignored_by_contig: Optional[Dict[str, Sequence[Tuple[int, int, int]]]] = None,
):
    """Score whole contigs (each contig is one fragment ``[0, len)``; genes in contig coordinates, which may extend
    past the ends for cut genes). Contigs absent from ``calls_by_contig`` count as having no calls."""
    gi = GeneIndex({c: set(map(tuple, g)) for c, g in genes_by_contig.items()})
    frags, calls = [], []
    for c, n in contig_lengths.items():
        f = dict(gname="_", contig=c, f0=0, f1=int(n))
        if ignored_by_contig and ignored_by_contig.get(c):
            f["ign"] = [tuple(g) for g in ignored_by_contig[c]]
        frags.append(f)
        calls.append([tuple(x[:4]) for x in calls_by_contig.get(c, ())])
    return score(frags, calls, {"_": gi})


# ----------------------------------------------------------------------------- call readers
def _open(path, mode="rt"):
    return gzip.open(path, mode) if str(path).endswith(".gz") else open(path, mode)


def read_calls(path: str, fmt: Optional[str] = None, half_open: Optional[bool] = None) -> Dict[str, List[Call]]:
    """``{contig: [(lo, hi, strand, kind)]}`` from

    * a GFF3 (``CDS`` lines only, ``gene`` lines ignored; kind from the ``partial=XY`` attribute, missing = complete);
    * a TSV/CSV with a header containing ``sequence_id, start, stop, strand`` and optionally ``partial``. The start
      convention must be given: ``half_open=True`` for 0-based ``[start, stop)`` (the library writers'
      ``write_tsv`` / ``write_csv`` default, ``predict --coords half-open``), ``half_open=False`` for 1-based closed
      (``predict`` / ``dgf_infer`` CLI default ``--coords closed``); omitting it raises ``ValueError``;
    * a partial-gene parity dump (``.jsonl[.gz]``, the final ``calls`` of each record).
    """
    p = str(path)
    fmt = fmt or ("dump" if ".jsonl" in p else "gff" if p.removesuffix(".gz").endswith(("gff", "gff3")) else "tsv")
    out: Dict[str, List[Call]] = {}
    if fmt == "dump":
        with _open(p) as fh:
            hdr = json.loads(fh.readline())
            if hdr.get("format") != "dgf-v3-dump":
                raise ValueError(f"{p}: not a dgf-v3-dump")
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    out[r["id"]] = [(int(c[0]), int(c[1]), int(c[2]), str(c[3])) for c in r["calls"]]
        return out
    if fmt == "gff":
        # CDS lines only (a gene + CDS GFF's ``gene`` line carries no partial= and made a partial CDS score as
        # complete); the shared reader of every GFF call consumer.
        from gene_finder.data.ground_truth import read_gff_cds

        for sid, a, b, st, part in read_gff_cds(p, with_partial=True):
            out.setdefault(sid, []).append((a, b, st, kind_from_partial(st, part)))
        return out
    with _open(p) as fh:
        if half_open is None:
            raise ValueError(
                f"{p}: pass half_open=True (0-based [start, stop), write_tsv/write_csv default) or "
                "half_open=False (1-based closed, predict --coords closed) for a TSV/CSV"
            )
        hdr = None
        for line in fh:
            if not line.strip():
                continue
            sep = "\t" if "\t" in line else ","
            f = line.rstrip("\n").split(sep)
            if hdr is None:
                hdr = {k: i for i, k in enumerate(f)}
                continue
            st = -1 if f[hdr["strand"]] in ("-", "-1") else 1
            part = f[hdr["partial"]] if "partial" in hdr else "00"
            a = int(f[hdr["start"]]) - (0 if half_open else 1)
            out.setdefault(f[hdr["sequence_id"]], []).append((a, int(f[hdr["stop"]]), st, kind_from_partial(st, part)))
    return out
