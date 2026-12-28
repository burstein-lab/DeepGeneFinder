"""Codon-table classifier for prokaryotes (NCBI tables 11, 4, 25).

The three relevant prokaryotic translation tables differ in TGA only:

    Table 11  Bacterial / Archaeal:               TGA = stop
    Table 4   Mycoplasma / Spiroplasma:           TGA = Trp   (sense)
    Table 25  Gracilibacteria / Candidate SR1:    TGA = Gly   (sense)

If TGA is a stop, real CDSs avoid in-frame TGAs (else they'd terminate).
If TGA is sense, in-frame TGAs occur freely inside CDSs.

Two scanning paths are exposed:

* :func:`classify_genome` / :func:`classify_fasta` - single-pass 6-frame
  walk that maintains two parallel state machines per frame
  (set A = ``{TAA, TAG, TGA}``, set B = ``{TAA, TAG}``). Used by
  ``identify-table`` and by inference for multi-contig or N-containing
  input (the C++ engine's ``classify_scan`` computes the same statistics).

* :func:`classify_from_set_b_orfs` - drives the same decision rule off a
  list of ORFs already produced by ``gene_finder.preprocess.orf_api.ORFFinder``
  with the set-B stop set. Every set-A ORF is a contiguous codon-aligned
  substring of some set-B ORF, so we recover set-A counts in a cheap
  O(total_codons) post-pass instead of re-scanning the genome. Inference uses
  it only for a single N-free contig.

The decision is shared by both paths and has two stages:

1. :func:`_decide` -- a decision tree over long-ORF statistics (long_ratio, in-frame TGA rate, longest set-A ORF).
2. :func:`readthrough_test` -- runs only when stage 1 picks table 4/25 (or picks 11 solely through its long-ORF
   override while the TGA statistics point to 4/25): per internal TGA of a long set-B ORF, do both flanks read as
   the same gene in the same frame? A binomial likelihood ratio over all TGAs keeps 4/25 (sense evidence), calls
   11 (stop evidence), or, when inconclusive, keeps stage 1's pick if it rests on >= 2 long ORFs. This fixes
   compact table-11 genomes (phages) that stage 1 alone called 4/25. See the section comment above
   ``READTHROUGH_WINDOW_CODONS``.

:func:`classify_contigs` gives a table per contig (``genetic_code="contig"``): the file's decision above, except for
contigs whose own read-through test is strong evidence against it, for TGA or for TAG (table 15, some phages; section
comment above ``CONTIG_MIN_LONG_CODONS``).

The C++ port (``gene_finder_cpp/src/codon_classifier.cpp``) is bit-identical, including stage 2.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from gene_finder.preprocess.fasta import iter_fasta, revcomp

_logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PROKARYOTIC_TABLES: dict[int, dict] = {
    11: {
        "stops": frozenset({"TAA", "TAG", "TGA"}),
        "starts": frozenset({"ATG", "GTG", "TTG"}),
        "name": "Bacterial / Archaeal / Plastid",
    },
    4: {
        "stops": frozenset({"TAA", "TAG"}),
        "starts": frozenset({"ATG", "GTG", "TTG", "ATT", "ATC", "ATA"}),
        "name": "Mycoplasma / Spiroplasma (TGA = Trp)",
    },
    15: {
        "stops": frozenset({"TAA", "TGA"}),
        "starts": frozenset({"ATG", "GTG", "TTG"}),
        "name": "Recoded phages (TAG = Gln)",
    },
    25: {
        "stops": frozenset({"TAA", "TAG"}),
        "starts": frozenset({"ATG", "GTG", "TTG"}),
        "name": "Candidate SR1 / Gracilibacteria (TGA = Gly)",
    },
}

T11_STOPS: frozenset[str] = PROKARYOTIC_TABLES[11]["stops"]
T4_STOPS: frozenset[str] = PROKARYOTIC_TABLES[4]["stops"]
# Use the start codons common to all three prokaryotic tables for ORF
# detection. The table-4-only starts ATT/ATC/ATA add random-frame ORFs and
# dilute the discrimination signal without helping (real T4 CDSs nearly
# always start with ATG/GTG/TTG too).
COMMON_STARTS: frozenset[str] = frozenset({"ATG", "GTG", "TTG"})

# Long enough that random-frame ORFs are rare, short enough that many real
# CDSs qualify.
LONG_ORF_CODONS_DEFAULT = 300


def stop_set_for(table_id: int) -> Tuple[str, ...]:
    """Stop codons for the given NCBI translation table."""
    return tuple(sorted(PROKARYOTIC_TABLES[table_id]["stops"]))


def start_set_for(table_id: int) -> Tuple[str, ...]:
    """Start codons used for ORF detection under the given table.

    We restrict to the three starts common to all prokaryotic tables -
    see ``COMMON_STARTS`` for why expanding to ATT/ATC/ATA hurts.
    """
    return tuple(sorted(COMMON_STARTS))


# ---------------------------------------------------------------------------
# Streaming FASTA reader (no dependencies)
# ---------------------------------------------------------------------------


def stream_fasta(path: str) -> Iterator[Tuple[str, str]]:
    """Yield (record id, sequence) per contig, case kept. One contig in memory at a time."""
    return iter_fasta(path)


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


@dataclass
class StopSetStats:
    """Start-to-stop ORF statistics under one stop set."""

    n_orfs: int = 0
    n_long: int = 0
    sum_codons: int = 0
    long_total_codons: int = 0
    max_codons: int = 0
    in_frame_tga_count_in_long: int = 0  # internal TGA within long ORFs (set B only)
    terminal_stop_counts: Counter = field(default_factory=Counter)


@dataclass
class ClassifierResult:
    best_table: int
    confidence: float
    long_ratio: float
    n_long_t11_set: int
    n_long_t4_25_set: int
    in_frame_tga_rate: float
    nt_scanned: int
    long_threshold_codons: int
    t11_stats: StopSetStats
    t4_25_stats: StopSetStats
    notes: list[str] = field(default_factory=list)
    # How ``best_table`` was decided: "rule" (the long-ORF decision tree alone) or "readthrough" (the
    # TGA read-through test confirmed or overrode the rule's 4/25 call; see :func:`readthrough_test`).
    method: str = "rule"
    # The decision tree's own pick (equals best_table when method == "rule").
    rule_table: int = 0
    # Read-through test evidence (0 when the test did not run): internal TGAs examined, TGAs whose both
    # flanks read as the same gene in the same frame, and the log-likelihood ratio sense-vs-stop.
    readthrough_sites: int = 0
    readthrough_continued: int = 0
    readthrough_llr: float = 0.0

    def explain(self) -> str:
        info = PROKARYOTIC_TABLES[self.best_table]
        lines = [
            f"Predicted NCBI table : {self.best_table}  ({info['name']})",
            f"Confidence           : {self.confidence:.3f}",
            f"Bases scanned        : {self.nt_scanned:,}",
            f"long-ORF threshold   : {self.long_threshold_codons} codons",
            "",
            f"long ORFs (start->stop) under stops {{TAA,TAG,TGA}} : " f"{self.n_long_t11_set:,}",
            f"long ORFs (start->stop) under stops {{TAA,TAG}}     : " f"{self.n_long_t4_25_set:,}",
            f"long_ratio (T11_set / T4_25_set)                    : " f"{self.long_ratio:.3f}",
            f"in-frame TGA fraction inside long T4/25 ORFs        : " f"{self.in_frame_tga_rate:.4f}",
            f"decision                                            : {self.method}"
            + (f" (rule picked {self.rule_table})" if self.rule_table and self.rule_table != self.best_table else ""),
        ]
        if self.method == "readthrough":
            frac = self.readthrough_continued / self.readthrough_sites if self.readthrough_sites else 0.0
            lines.append(
                f"TGA read-through: {self.readthrough_continued:,}/{self.readthrough_sites:,} internal TGAs "
                f"continue the gene ({frac:.3f}); LLR sense-vs-stop = {self.readthrough_llr:.2f}"
            )
        if self.notes:
            lines.append("")
            lines.extend(f"note: {n}" for n in self.notes)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Path A: 6-frame genome scan (identify-table; inference on multi-contig / N-containing input)
# ---------------------------------------------------------------------------


def _scan_strand(
    seq: str,
    t11: StopSetStats,
    t425: StopSetStats,
    long_threshold: int,
    sampler: Optional[_LongOrfSampler] = None,
    contig: int = 0,
    strand: int = 1,
) -> None:
    """Single 3-frame walk. For each frame, track an open ORF under
    each stop set. An ORF opens at the first start codon after the
    previous stop and closes at the next stop in the same stop set.

    Updates t11 and t425 in place. No allocation in the hot loop. With a
    ``sampler``, every long set-B ORF is offered to it (oriented sequence +
    forward-strand start) for the TGA read-through test.
    """
    n = len(seq)
    for frame in range(3):
        a_start = -1
        b_start = -1
        b_tga = 0

        i = frame
        while i + 3 <= n:
            codon = seq[i : i + 3]

            # ---- stop-set A (TAA, TAG, TGA): TGA is a stop ----
            if codon in T11_STOPS:
                if a_start >= 0:
                    L = (i - a_start) // 3
                    t11.n_orfs += 1
                    t11.sum_codons += L
                    if L > t11.max_codons:
                        t11.max_codons = L
                    if L >= long_threshold:
                        t11.n_long += 1
                        t11.long_total_codons += L
                        t11.terminal_stop_counts[codon] += 1
                a_start = -1
            elif a_start < 0 and codon in COMMON_STARTS:
                a_start = i

            # ---- stop-set B (TAA, TAG): TGA is sense ----
            if codon in T4_STOPS:
                if b_start >= 0:
                    L = (i - b_start) // 3
                    t425.n_orfs += 1
                    t425.sum_codons += L
                    if L > t425.max_codons:
                        t425.max_codons = L
                    if L >= long_threshold:
                        t425.n_long += 1
                        t425.long_total_codons += L
                        t425.terminal_stop_counts[codon] += 1
                        t425.in_frame_tga_count_in_long += b_tga
                        if sampler is not None:
                            fwd_start = b_start if strand == 1 else n - (i + 3)
                            sampler.add(contig, fwd_start, strand, seq, b_start, i + 3)
                b_start = -1
                b_tga = 0
            else:
                if b_start < 0:
                    if codon in COMMON_STARTS:
                        b_start = i
                        b_tga = 0
                else:
                    if codon == "TGA":
                        b_tga += 1

            i += 3


def classify_genome(
    records: Iterable[Tuple[str, str]],
    long_threshold: int = LONG_ORF_CODONS_DEFAULT,
    evidence: Optional[List["ContigEvidence"]] = None,
) -> ClassifierResult:
    """Classify a genome from an iterable of (header, sequence) tuples.

    Single-pass scanner. Memory: only one contig (and its reverse
    complement) is held at a time. ``nt_scanned`` reports the input length
    once (both strands are scanned); :func:`classify_from_set_b_orfs`
    defaults it to twice the input length. It is reported only and does not
    enter the decision. ``evidence`` (a list) receives one :class:`ContigEvidence` per record.
    """
    t11 = StopSetStats()
    t425 = StopSetStats()
    nt_scanned = 0
    # Long set-B ORFs are hash-sampled while scanning (bounded memory) for the read-through test, which
    # runs when _readthrough_gate says so.
    sampler = _LongOrfSampler()

    for contig, (_, seq) in enumerate(records):
        seq = seq.upper()
        nt_scanned += len(seq)
        own = _ContigSampler(sampler) if evidence is not None else None
        _scan_strand(seq, t11, t425, long_threshold, own or sampler, contig, 1)
        _scan_strand(revcomp(seq), t11, t425, long_threshold, own or sampler, contig, -1)
        if own is not None:
            evidence.append(_contig_evidence(seq, own.long_codons, own.own.sequences(), long_threshold))

    result = _decide(t11, t425, nt_scanned, long_threshold)
    if _readthrough_gate(result):
        _apply_readthrough(result, sampler.sequences())
    return result


def classify_fasta(
    path: str,
    long_threshold: int = LONG_ORF_CODONS_DEFAULT,
) -> ClassifierResult:
    return classify_genome(stream_fasta(path), long_threshold=long_threshold)


# ---------------------------------------------------------------------------
# Path B: drive classifier off ORFs already found by the unified ORFFinder
# ---------------------------------------------------------------------------


def _walk_set_b_orf(
    orf_seq: str,
    long_threshold: int,
    t11: StopSetStats,
    t425: StopSetStats,
) -> List[Tuple[int, int]]:
    """Walk one set-B ORF (codon-aligned, includes its set-B stop).

    Updates ``t11`` and ``t425`` in place with set-A and set-B
    statistics, exactly mirroring ``_scan_strand``'s state machine but
    operating on a single ORF. Returns the set-A sub-ORF spans as
    ``(rel_start, rel_stop)`` half-open offsets within ``orf_seq`` -
    used to derive set-A coordinates when ``best_table == 11``.

    The set-B ORF's terminal codon (TAA or TAG) is counted as the
    set-B stop. Any internal TGAs split the ORF into set-A sub-ORFs;
    each sub-ORF must re-anchor on the next ATG/GTG/TTG codon after
    the splitting TGA, matching the start-anchored definition used by
    the genome-scan path.
    """
    n = len(orf_seq)
    if n < 6:
        return []

    set_a_spans: List[Tuple[int, int]] = []
    a_start = 0  # set-B ORFs start with a start codon by construction
    b_tga = 0
    terminal = orf_seq[n - 3 : n]

    # Count the set-B ORF itself
    L_b = (n - 3) // 3
    t425.n_orfs += 1
    t425.sum_codons += L_b
    if L_b > t425.max_codons:
        t425.max_codons = L_b
    if L_b >= long_threshold:
        t425.n_long += 1
        t425.long_total_codons += L_b
        t425.terminal_stop_counts[terminal] += 1

    # Walk codons up to the set-B stop, splitting at internal TGAs
    i = 3  # skip the start codon
    while i + 3 <= n - 3:  # stop before the terminal stop codon
        codon = orf_seq[i : i + 3]
        if codon == "TGA":
            # Close the current set-A ORF and update its stats.
            if a_start >= 0:
                L = (i - a_start) // 3
                t11.n_orfs += 1
                t11.sum_codons += L
                if L > t11.max_codons:
                    t11.max_codons = L
                if L >= long_threshold:
                    t11.n_long += 1
                    t11.long_total_codons += L
                    t11.terminal_stop_counts["TGA"] += 1
                set_a_spans.append((a_start, i + 3))
            a_start = -1
            b_tga += 1
        elif a_start < 0 and codon in COMMON_STARTS:
            a_start = i
        i += 3

    # The terminal set-B stop also closes the active set-A ORF.
    if a_start >= 0:
        L = (i - a_start) // 3
        t11.n_orfs += 1
        t11.sum_codons += L
        if L > t11.max_codons:
            t11.max_codons = L
        if L >= long_threshold:
            t11.n_long += 1
            t11.long_total_codons += L
            t11.terminal_stop_counts[terminal] += 1
        set_a_spans.append((a_start, n))

    if L_b >= long_threshold:
        t425.in_frame_tga_count_in_long += b_tga

    return set_a_spans


def classify_from_set_b_orfs(
    sequences: Sequence[str],
    orfs: Sequence[Tuple[int, int, int, int]],
    long_threshold: int = LONG_ORF_CODONS_DEFAULT,
    nt_scanned: int | None = None,
    return_set_a: bool = True,
) -> Tuple[ClassifierResult, Optional[List[Tuple[int, int, int, int]]]]:
    """Classify from set-B ORFs (stops={TAA,TAG}) produced by ORFFinder.

    Args:
        sequences: list of contig sequences (forward strand) - same list
            passed to ``ORFFinder``.
        orfs: list of (seq_idx, start, stop, strand) tuples. ``start``
            and ``stop`` are codon-aligned half-open coordinates on the
            *forward* strand of ``sequences[seq_idx]``. ``strand`` is +1
            or -1 (reverse-strand ORFs are decoded as the reverse
            complement of the forward span).
        long_threshold: codon-length cutoff for "long" ORFs (default 300).
        nt_scanned: total bases scanned, for reporting only. If None,
            twice the summed ``sequences`` lengths (both strands; the C++
            engine does the same, while :func:`classify_genome` counts
            the input once).
        return_set_a: build ``set_a_orfs`` (default). ``False`` returns
            ``None`` in its place and keeps no per-ORF objects - the
            classification is identical. Inference passes ``False``: it
            re-extracts under set A anyway.

    Returns:
        ``(result, set_a_orfs)`` where ``result`` is the standard
        :class:`ClassifierResult` and ``set_a_orfs`` is the post-split
        ORF list keyed by stop set ``{TAA, TAG, TGA}`` (``None`` with
        ``return_set_a=False``). It is NOT the full
        table-11 candidate set: a TGA-terminated ORF whose set-B ORF would
        close past the contig end is missing (and its statistics too, so
        inference classifies multi-contig input with :func:`classify_genome`
        and re-extracts under set A: ``GenePredictionPipeline.score_candidates``,
        as the C++ engine does).
    """
    t11 = StopSetStats()
    t425 = StopSetStats()
    set_a_orfs: Optional[List[Tuple[int, int, int, int]]] = [] if return_set_a else None
    # ORFFinder lists every in-frame start per stop. The scan path (classify_genome, and the C++ engine's
    # classify_scan) counts one set-B ORF per stop -- the longest (first start after the previous TAA/TAG) -- so
    # only those feed the statistics; nested starts would inflate n_long / the TGA count and make this path
    # disagree with the scan.
    primary = _longest_per_stop_mask(orfs)
    scratch11, scratch425 = StopSetStats(), StopSetStats()

    for k, (seq_idx, start, stop, strand) in enumerate(orfs):
        if not primary[k] and set_a_orfs is None:
            continue
        seq = sequences[seq_idx]
        forward_span = seq[start:stop].upper()
        orf_seq = forward_span if strand == 1 else revcomp(forward_span)
        if primary[k]:
            sub_spans = _walk_set_b_orf(orf_seq, long_threshold, t11, t425)
        else:
            sub_spans = _walk_set_b_orf(orf_seq, long_threshold, scratch11, scratch425)
        if set_a_orfs is None:
            continue
        # Map sub-spans back to forward-strand coordinates of `seq`
        L = stop - start
        for rs, re in sub_spans:
            if strand == 1:
                a_start, a_stop = start + rs, start + re
            else:
                # Reverse-complement: rs/re are offsets within the
                # reverse-complemented span; map back via L - re, L - rs.
                a_start, a_stop = start + (L - re), start + (L - rs)
            set_a_orfs.append((seq_idx, a_start, a_stop, strand))

    if nt_scanned is None:
        # Forward + reverse passes both scan the genome
        nt_scanned = 2 * sum(len(s) for s in sequences)

    result = _decide(t11, t425, nt_scanned, long_threshold)
    if _readthrough_gate(result):
        _apply_readthrough(result, _sample_long_set_b_orfs(sequences, orfs, long_threshold))
    return result, set_a_orfs


def _longest_per_stop_mask(orfs) -> np.ndarray:
    """Boolean mask over ``orfs`` rows (seq_idx, start, stop, strand): True for the longest ORF of each
    (contig, strand, stop codon) -- the stop is at ``stop`` on the + strand and at ``start`` on the - strand."""
    arr = np.asarray(orfs, dtype=np.int64).reshape(-1, 4)
    mask = np.zeros(len(arr), dtype=bool)
    if len(arr) == 0:
        return mask
    stop_coord = np.where(arr[:, 3] == 1, arr[:, 2], arr[:, 1])
    order = np.lexsort((-(arr[:, 2] - arr[:, 1]), stop_coord, arr[:, 3], arr[:, 0]))
    a, sc = arr[order], stop_coord[order]
    first = np.ones(len(a), dtype=bool)
    first[1:] = (np.diff(a[:, 0]) != 0) | (np.diff(a[:, 3]) != 0) | (np.diff(sc) != 0)
    mask[order[first]] = True
    return mask


def split_set_b_to_set_a(
    sequences: Sequence[str],
    orfs: Sequence[Tuple[int, int, int, int]],
) -> List[Tuple[int, int, int, int]]:
    """Split set-B ORFs at internal TGAs (no classification).

    A test / analysis helper: inference does not call it (with table 11,
    pinned or auto-detected, it re-extracts ORFs under set A instead).
    """
    out: List[Tuple[int, int, int, int]] = []
    t11 = StopSetStats()
    t425 = StopSetStats()
    for seq_idx, start, stop, strand in orfs:
        seq = sequences[seq_idx]
        forward_span = seq[start:stop].upper()
        orf_seq = forward_span if strand == 1 else revcomp(forward_span)
        sub_spans = _walk_set_b_orf(orf_seq, LONG_ORF_CODONS_DEFAULT, t11, t425)
        L = stop - start
        for rs, re in sub_spans:
            if strand == 1:
                a_start, a_stop = start + rs, start + re
            else:
                a_start, a_stop = start + (L - re), start + (L - rs)
            out.append((seq_idx, a_start, a_stop, strand))
    return out


# ---------------------------------------------------------------------------
# Decision (shared by both paths)
# ---------------------------------------------------------------------------


# Discrimination rules (applied top-to-bottom; first match wins):
#   1. a_max >= 5 * long_threshold      ->  T11, UNLESS the genome also shows a
#      clear table-4 signature (rule 1a below). A TGA-free in-frame stretch that
#      long usually means TGA is a stop, and this override rescues high-GC T11
#      organisms whose tga_rate drifts above 0.012 (more CDSs naturally end in
#      TGA) from being misclassified as T25/T4. But a table-4 Mollicute can
#      contain one long TGA-free ORF (e.g. a gene coding Trp only as TGG), so an
#      unconditional override would call such genomes T11.
#   1a. table-4 signature = long_ratio < RATIO_T4_SIG_MAX AND tga_rate <
#      TGA_RATE_T4_SIG_MAX. When present, rule 1 is suppressed and the genome
#      falls through to the tga_rate/long_ratio rules (-> T4).
#   2. tga_rate >= 0.012                ->  T25 (TGA = Gly, freely used).
#   3. tga_rate <  0.003                ->  T11 (TGA only at background level).
#   4. long_ratio < 0.55                ->  T4. Set-B walks (which span TGAs)
#      produce a healthy crop of long ORFs while set-A walks chop most of
#      them up - diagnostic of internal sense TGAs.
#   5. fall through                     ->  T11 (most likely prior).
#
# These fixed cutoffs need many long ORFs; stage 2 (the TGA read-through test, below) re-checks every 4/25 call
# (and every 11 that came only from rule 1 while rules 2-4 would say 4/25).
RATIO_T11_HI = 0.55
TGA_RATE_T11_MAX = 0.003  # below this, TGA in long ORFs is just background
TGA_RATE_GLY_THRESHOLD = 0.012  # at or above, TGA-as-Gly (table 25)
LONG_CDS_MULT = 5  # a_max >= 5 * long_threshold => T11 override (unless T4 signature)
RATIO_T4_SIG_MAX = 0.43  # long_ratio at/above this is not a table-4 signature
TGA_RATE_T4_SIG_MAX = 0.0103  # tga_rate at/above this is high-GC T11, not table 4


def _decide(
    t11_stats: StopSetStats,
    t425_stats: StopSetStats,
    nt_scanned: int,
    long_threshold: int,
) -> ClassifierResult:
    n_a = t11_stats.n_long
    n_b = t425_stats.n_long
    long_ratio = n_a / n_b if n_b > 0 else (1.0 if n_a == 0 else math.inf)

    tga_rate = (
        t425_stats.in_frame_tga_count_in_long / t425_stats.long_total_codons
        if t425_stats.long_total_codons > 0
        else 0.0
    )

    a_max = t11_stats.max_codons
    long_cds_codons = LONG_CDS_MULT * long_threshold

    # Notes are diagnostic only (ClassifierResult.explain()); built only at DEBUG level.
    debug = _logger.isEnabledFor(logging.DEBUG)
    notes: list[str] = []

    # Decision tree: the rules listed above the constants.
    t4_signature = long_ratio < RATIO_T4_SIG_MAX and tga_rate < TGA_RATE_T4_SIG_MAX
    if a_max >= long_cds_codons and not t4_signature:
        best = 11
        confidence = min(1.0, a_max / (2.0 * long_cds_codons))
        if debug:
            notes.append(
                f"longest set-A ORF is {a_max} codons (>= {long_cds_codons} = "
                f"{LONG_CDS_MULT}x long-threshold). A TGA-free stretch this "
                "long is incompatible with TGA-as-sense (table 11)."
            )
    elif tga_rate >= TGA_RATE_GLY_THRESHOLD:
        best = 25
        confidence = min(1.0, 1.0 - long_ratio)
        if debug:
            notes.append(
                f"in-frame TGA rate {tga_rate:.3f} inside long CDSs is high "
                "and consistent with TGA = Gly (table 25)."
            )
    elif tga_rate < TGA_RATE_T11_MAX:
        best = 11
        confidence = min(1.0, long_ratio)
        if debug:
            notes.append(
                f"in-frame TGA rate {tga_rate:.3f} is at the level of background "
                "noise - TGA acts as a stop (table 11)."
            )
    elif long_ratio < RATIO_T11_HI:
        best = 4
        confidence = min(1.0, 1.0 - long_ratio)
        if debug:
            notes.append(
                f"in-frame TGA rate {tga_rate:.3f} is moderate and long_ratio "
                f"{long_ratio:.3f} is below the table-11 cutoff - TGA = Trp "
                "(table 4)."
            )
    else:
        best = 11
        confidence = min(1.0, long_ratio)
        if debug:
            notes.append(
                f"long_ratio {long_ratio:.3f} is high - set-B walks extend "
                "CDSs ending in TGA but do not split them, consistent with "
                "TGA = stop (table 11)."
            )

    return ClassifierResult(
        best_table=best,
        confidence=confidence,
        long_ratio=long_ratio,
        n_long_t11_set=n_a,
        n_long_t4_25_set=n_b,
        in_frame_tga_rate=tga_rate,
        nt_scanned=nt_scanned,
        long_threshold_codons=long_threshold,
        t11_stats=t11_stats,
        t4_25_stats=t425_stats,
        notes=notes,
        rule_table=best,
    )


# ---------------------------------------------------------------------------
# TGA read-through test (second stage; see _readthrough_gate)
# ---------------------------------------------------------------------------
#
# The decision tree above needs many long ORFs; on compact genomes (chiefly phages) it can wrongly pick 4/25.
# The read-through test asks per internal TGA of a long set-B ORF whether both flanks
# (W codons each, inside the ORF) read as the same gene in the same frame: the frame-0 model, one of six frame
# models plus a noncoding model learned from the genome's own long set-B ORFs, must score strictly best. Under 4/25
# the TGA sits inside a gene; under 11 one flank is intergenic / another frame / the other strand.
#
# A binomial LLR (READTHROUGH_P_SENSE vs READTHROUGH_P_STOP) decides in three zones: >= READTHROUGH_MIN_LLR keeps
# 4/25, <= READTHROUGH_STOP_LLR calls 11, in between the rule's pick stands only when it rests on at least
# READTHROUGH_MIN_RULE_LONG_ORFS long set-B ORFs. Log-probabilities are quantized to integers (x256), so sums are
# exact and the C++ port (codon_classifier.cpp) is bit-identical. About READTHROUGH_MAX_ORFS ORFs are examined: with
# more, an order-independent hash of (contig index, forward start, strand) keeps those with hash % stride == 0
# (stride = smallest power of two with N <= max * stride), so every backend samples the same ORFs.

READTHROUGH_WINDOW_CODONS = 80
READTHROUGH_MAX_ORFS = 512
READTHROUGH_P_SENSE = 0.7
READTHROUGH_P_STOP = 0.2
READTHROUGH_MIN_LLR = math.log(1000.0)  # >= 1000:1 in favor of TGA = sense to keep table 4/25
READTHROUGH_STOP_LLR = -math.log(5.0)  # >= 5:1 in favor of TGA = stop to call table 11
READTHROUGH_MIN_RULE_LONG_ORFS = 2  # an inconclusive test keeps the rule's pick only if it rests on >= 2 long ORFs
_RT_SCALE = 256.0
_MASK64 = (1 << 64) - 1

_NT_LUT = np.full(256, 4, dtype=np.uint8)
for _ch, _v in zip(b"ACGTacgt", (0, 1, 2, 3, 0, 1, 2, 3)):
    _NT_LUT[_ch] = _v
_CODON_TAA, _CODON_TAG, _CODON_TGA = 48, 50, 56  # 16*b0 + 4*b1 + b2 with A,C,G,T = 0..3
_RT_STOPS = (_CODON_TAA, _CODON_TAG, _CODON_TGA)
_RC_CODON = [(3 - c % 4) * 16 + (3 - (c // 4) % 4) * 4 + (3 - c // 16) for c in range(64)]


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return x ^ (x >> 31)


def _orf_hash(contig: int, fwd_start: int, strand: int) -> int:
    """Sampling hash of one long set-B ORF (same key/mixer as the C++ ``readthrough_orf_hash``)."""
    return _splitmix64(((contig << 40) ^ (fwd_start << 1) ^ (1 if strand < 0 else 0)) & _MASK64)


def _orf_hash_np(contig: np.ndarray, fwd_start: np.ndarray, strand: np.ndarray) -> np.ndarray:
    x = (contig.astype(np.uint64) << np.uint64(40)) ^ (fwd_start.astype(np.uint64) << np.uint64(1))
    x ^= (strand < 0).astype(np.uint64)
    x = x + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def readthrough_stride(n_long: int, max_orfs: int = READTHROUGH_MAX_ORFS) -> int:
    """Smallest power of two ``s`` with ``n_long <= max_orfs * s`` (1 when the genome has few long ORFs)."""
    s = 1
    while n_long > max_orfs * s:
        s *= 2
    return s


class _LongOrfSampler:
    """Streaming hash sample of long set-B ORFs: keeps exactly the ORFs with ``hash % stride == 0`` for the final
    ``readthrough_stride(N)``, holding O(max_orfs) sequences (the stride doubles whenever N outgrows it)."""

    def __init__(self, max_orfs: int = READTHROUGH_MAX_ORFS):
        self.max_orfs = max_orfs
        self.stride = 1
        self.n = 0
        self.kept: List[Tuple[int, str]] = []

    def add(self, contig: int, fwd_start: int, strand: int, seq: str, a: int, b: int) -> None:
        self.n += 1
        h = _orf_hash(contig, fwd_start, strand)
        if h & (self.stride - 1) == 0:
            self.kept.append((h, seq[a:b]))
        while self.n > self.max_orfs * self.stride:
            self.stride *= 2
            self.kept = [kv for kv in self.kept if kv[0] & (self.stride - 1) == 0]

    def sequences(self) -> List[str]:
        return [s for _, s in self.kept]


class _ContigSampler:
    """A :class:`_LongOrfSampler` for one contig that also feeds the file's: the contig is sampled as if it were a
    file of its own (contig index 0), so its evidence does not depend on its place in the file."""

    def __init__(self, file_sampler: _LongOrfSampler):
        self.file_sampler = file_sampler
        self.own = _LongOrfSampler()
        self.long_codons = 0

    def add(self, contig: int, fwd_start: int, strand: int, seq: str, a: int, b: int) -> None:
        self.file_sampler.add(contig, fwd_start, strand, seq, a, b)
        self.own.add(0, fwd_start, strand, seq, a, b)
        self.long_codons += (b - a) // 3 - 1  # without the stop codon


def _sample_long_set_b_orfs(
    sequences: Sequence[str],
    orfs,
    long_threshold: int,
    max_orfs: int = READTHROUGH_MAX_ORFS,
) -> List[str]:
    """Oriented sequences of the (hash-sampled) long set-B ORFs from an ORF list (``classify_from_set_b_orfs``)."""
    arr = np.asarray(orfs, dtype=np.int64).reshape(-1, 4)
    if len(arr) == 0:
        return []
    n_nt = arr[:, 2] - arr[:, 1]
    sel = arr[(n_nt - 3) // 3 >= long_threshold]
    # ORFFinder lists every in-frame start per stop; the scan's set-B ORF is the longest one.
    sel = sel[_longest_per_stop_mask(sel)]
    stride = readthrough_stride(len(sel), max_orfs)
    if stride > 1:
        h = _orf_hash_np(sel[:, 0], sel[:, 1], sel[:, 3])
        sel = sel[(h & np.uint64(stride - 1)) == 0]
    out = []
    for seq_idx, start, stop, strand in sel.tolist():
        s = sequences[seq_idx][start:stop].upper()
        out.append(s if strand == 1 else revcomp(s))
    return out


def _quantized_log_tables(counts: np.ndarray) -> np.ndarray:
    """(7, 65) int64 quantized log-probabilities from (3, 64) offset codon counts.

    Rows 0-2: sense frames (codons at nt offset 0/+1/+2 of the ORF frame); rows 3-5: the antisense frames
    (reverse-complemented codons of rows 0-2); row 6: noncoding (pooled composition of rows 0-5). Stop codons
    and N-containing codons (id 64) score 0 in every row. ``math.log`` (libm, as the C++ ``std::log``) keeps the
    tables identical across backends.
    """
    c = [[int(v) for v in counts[k]] for k in range(3)]
    six = c + [[c[k][_RC_CODON[x]] for x in range(64)] for k in range(3)]
    pooled = [sum(six[k][x] for k in range(6)) for x in range(64)]
    out = np.zeros((7, 65), dtype=np.int64)
    for row, (cnt, pseudo) in enumerate([(s, 1) for s in six] + [(pooled, 6)]):
        tot = sum(cnt[x] for x in range(64) if x not in _RT_STOPS) + pseudo * 61
        for x in range(64):
            if x in _RT_STOPS:
                continue
            out[row, x] = int(round(_RT_SCALE * math.log((cnt[x] + pseudo) / tot)))
    return out


def readthrough_test(
    orf_seqs: Sequence[str], window: int = READTHROUGH_WINDOW_CODONS, codon: int = _CODON_TGA
) -> Tuple[int, int]:
    """TGA read-through counts over oriented long set-B ORF sequences (start codon ... TAA/TAG stop).

    Returns ``(n_sites, n_continued)``: internal in-frame TGAs examined, and those whose left AND right flanks
    (up to ``window`` codons each, inside the ORF) score best in the ORF's own frame. ``codon=_CODON_TAG`` tests TAG
    (table 15) over ORFs that end at TAA/TGA. Vectorised (numpy); the
    only Python-level loop is over ORFs to join them.
    """
    seqs = [s for s in orf_seqs if len(s) >= 9 and len(s) % 3 == 0]
    if not seqs:
        return 0, 0
    lens = np.fromiter((len(s) for s in seqs), dtype=np.int64, count=len(seqs))
    b = _NT_LUT[np.frombuffer("".join(seqs).encode("ascii", "replace"), dtype=np.uint8)].astype(np.int64)
    off = np.concatenate([[0], np.cumsum(lens)[:-1]])
    m = lens // 3  # codons per ORF, incl. start and stop
    cnt = m - 2  # interior codons (index 1 .. m-2)
    first = np.concatenate([[0], np.cumsum(cnt)[:-1]])  # global interior index of codon 1 of each ORF
    orf_of = np.repeat(np.arange(len(seqs)), cnt)
    local = np.arange(int(cnt.sum()), dtype=np.int64) - first[orf_of] + 1
    pos = off[orf_of] + 3 * local

    def codon_at(p: np.ndarray) -> np.ndarray:
        x0, x1, x2 = b[p], b[p + 1], b[p + 2]
        cid = x0 * 16 + x1 * 4 + x2
        cid[(x0 > 3) | (x1 > 3) | (x2 > 3)] = 64
        return cid

    c0 = codon_at(pos)
    counts = np.zeros((3, 64), dtype=np.int64)
    for k, ck in enumerate((c0, codon_at(pos + 1), codon_at(pos + 2))):
        counts[k] = np.bincount(ck[ck < 64], minlength=65)[:64]
    q = _quantized_log_tables(counts)

    site = np.flatnonzero(c0 == codon)
    if len(site) == 0:
        return 0, 0
    r = orf_of[site]
    t = local[site]
    base = first[r] - 1  # global index of local codon i is base + i
    l_lo = base + np.maximum(1, t - window)
    l_hi = base + t
    r_lo = base + t + 1
    r_hi = base + np.minimum(m[r] - 1, t + 1 + window)
    best_other_l = np.full(len(site), np.iinfo(np.int64).min, dtype=np.int64)
    best_other_r = best_other_l.copy()
    s0_l = s0_r = None
    for k in range(7):
        cs = np.zeros(len(c0) + 1, dtype=np.int64)
        np.cumsum(q[k][c0], out=cs[1:])
        sl = cs[l_hi] - cs[l_lo]
        sr = cs[r_hi] - cs[r_lo]
        if k == 0:
            s0_l, s0_r = sl, sr
        else:
            np.maximum(best_other_l, sl, out=best_other_l)
            np.maximum(best_other_r, sr, out=best_other_r)
    ok = (l_hi > l_lo) & (r_hi > r_lo) & (s0_l > best_other_l) & (s0_r > best_other_r)
    return int(len(site)), int(ok.sum())


def readthrough_llr(n_sites: int, n_continued: int) -> float:
    """Binomial log-likelihood ratio, TGA = sense vs TGA = stop (same expression order as the C++ port)."""
    a = math.log(READTHROUGH_P_SENSE / READTHROUGH_P_STOP)
    b = math.log((1.0 - READTHROUGH_P_SENSE) / (1.0 - READTHROUGH_P_STOP))
    return float(n_continued) * a + float(n_sites - n_continued) * b


def _table_without_long_orf_override(result: ClassifierResult) -> int:
    """What the decision tree would pick if the a_max (long TGA-free ORF) override had not fired."""
    if result.in_frame_tga_rate >= TGA_RATE_GLY_THRESHOLD:
        return 25
    if result.in_frame_tga_rate < TGA_RATE_T11_MAX:
        return 11
    return 4 if result.long_ratio < RATIO_T11_HI else 11


def _readthrough_gate(result: ClassifierResult) -> bool:
    """Run the read-through test when the decision tree picked a TGA-as-sense table, or picked 11 only through the
    a_max override while its TGA statistics point to 4/25 (a recoded genome can hold one long TGA-free ORF).
    Genomes called 11 by the TGA-rate / long-ratio branches never run it."""
    if result.best_table in (4, 25):
        return True
    return (
        result.t11_stats.max_codons >= LONG_CDS_MULT * result.long_threshold_codons
        and _table_without_long_orf_override(result) != 11
    )


def readthrough_confidence(llr: float, sense: bool) -> float:
    """Confidence of a read-through decision: the posterior probability of the called hypothesis from the LLR alone
    at even prior odds, ``sigmoid(llr)`` for a 4/25 call and ``sigmoid(-llr)`` for 11 (monotone in the LLR; 0.5 at
    LLR 0). Below 0.5 when an inconclusive test kept a well-supported stage-1 call against it. Evaluated in a form
    that cannot overflow (same expression as the C++ port)."""
    x = llr if sense else -llr
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _apply_readthrough(result: ClassifierResult, orf_seqs: Sequence[str]) -> None:
    """Decide with the read-through test (updates in place; see the section comment above the READTHROUGH_*
    constants): sense evidence (LLR >= READTHROUGH_MIN_LLR) keeps the rule's 4/25 (or, after an a_max override,
    the table its TGA statistics point to); stop evidence (LLR <= READTHROUGH_STOP_LLR) calls 11; in between the
    rule's own pick stands when it rests on at least READTHROUGH_MIN_RULE_LONG_ORFS long set-B ORFs, else 11."""
    n, k = readthrough_test(orf_seqs)
    llr = readthrough_llr(n, k)
    result.method = "readthrough"
    result.readthrough_sites = n
    result.readthrough_continued = k
    result.readthrough_llr = llr
    if llr >= READTHROUGH_MIN_LLR:
        if result.best_table == 11:  # a_max override overruled: TGA reads as sense
            result.best_table = _table_without_long_orf_override(result)
        verdict = f"TGA reads as sense -> table {result.best_table}"
    elif llr <= READTHROUGH_STOP_LLR:
        result.best_table = 11
        verdict = "TGA reads as a stop -> table 11"
    elif result.n_long_t4_25_set >= READTHROUGH_MIN_RULE_LONG_ORFS:
        verdict = f"inconclusive -> rule's table {result.best_table}"
    else:
        result.best_table = 11
        verdict = f"inconclusive, rule rests on {result.n_long_t4_25_set} long ORF(s) -> table 11"
    result.confidence = readthrough_confidence(llr, result.best_table != 11)
    if _logger.isEnabledFor(logging.DEBUG):
        frac = k / n if n else 0.0
        result.notes.append(
            f"TGA read-through test: {k}/{n} internal TGAs continue the gene in frame ({frac:.3f}), LLR {llr:.1f} "
            f"(sense >= {READTHROUGH_MIN_LLR:.1f}, stop <= {READTHROUGH_STOP_LLR:.1f}): {verdict} "
            f"(rule picked {result.rule_table})."
        )


# ---------------------------------------------------------------------------
# One table per contig
# ---------------------------------------------------------------------------
#
# A contig leaves the file's table only on strong evidence of its own: at least CONTIG_MIN_LONG_CODONS codons in long
# set-B ORFs, and 1000:1 odds from the read-through test over that contig alone. The same test runs for TAG =
# sense (table 15; long ORFs under the stops TAA / TGA); the stronger one decides. The switch to a recoded table also
# needs GC <= 1/2: GC-rich non-coding frames are long and stop-free, so they imitate read-through. (GC-rich contigs of a
# recoded genome therefore keep the file's table.) Tuned on 2-50 kb fragments of the training genomes for no false
# switch; short contigs rarely hold enough evidence and keep the file's table. The C++ port is classify_contigs in
# codon_classifier.cpp.

CONTIG_MIN_LONG_CODONS = 1000
CONTIG_MIN_LLR = READTHROUGH_MIN_LLR

# Two-table scoring (InferenceConfig.two_table_scoring): in a table-11 file, a contig that keeps table 11 although its
# read-through test leans the other way (TWO_TABLE_MIN_LLR; GC <= 1/2 and a long set-B ORF) is scored under tables 11
# and 4. It gets table 4 when that raises the summed score x length of its genes by TWO_TABLE_MIN_GAIN (relative; a
# table-11 sum below TWO_TABLE_MIN_SUM counts as that) and by TWO_TABLE_MIN_BASES.
TWO_TABLE_MIN_LLR = 1.0
TWO_TABLE_MIN_GAIN = 0.5
TWO_TABLE_MIN_SUM = 300.0
TWO_TABLE_MIN_BASES = 500.0


@dataclass
class ContigEvidence:
    """What :func:`contig_table` decides on: the codons in long ORFs and the read-through LLR for TGA, and for TAG
    (``tag_*``). An ``llr`` is 0 when the test was skipped (no long ORF; TAG: too few codons or GC > 1/2)."""

    long_codons: int = 0
    low_gc: bool = False
    llr: float = 0.0
    tag_codons: int = 0
    tag_llr: float = 0.0


def _long_tag_orfs(seq: str, long_threshold: int) -> List[Tuple[int, int, int]]:
    """``(start, stop, strand)`` of the long ORFs of ``seq`` under the stops TAA / TGA (table 15), forward coordinates:
    the first start after a stop to the next stop, as :func:`_scan_strand` pairs them."""
    fwd = _NT_LUT[np.frombuffer(seq.encode("ascii", "replace"), dtype=np.uint8)].astype(np.int16)
    n, out = len(fwd), []
    if n < 3 * (long_threshold + 1):
        return out
    for strand in (1, -1):
        b = fwd if strand == 1 else np.where(fwd > 3, 4, 3 - fwd)[::-1]
        cid = b[:-2] * 16 + b[1:-1] * 4 + b[2:]
        cid[(b[:-2] > 3) | (b[1:-1] > 3) | (b[2:] > 3)] = 64
        for frame in range(3):
            c = cid[frame::3]
            stops = np.flatnonzero((c == _CODON_TAA) | (c == _CODON_TGA))
            after = np.concatenate([[-1], stops[:-1]]) if len(stops) else stops
            far = stops - after > long_threshold
            stops, after = stops[far], after[far]
            starts = np.flatnonzero((c == 14) | (c == 46) | (c == 62))  # ATG, GTG, TTG
            k = np.searchsorted(starts, after, side="right")
            ok = k < len(starts)
            first, stops = starts[k[ok]], stops[ok]
            for a, z in zip(first.tolist(), stops.tolist()):
                if z - a >= long_threshold:
                    a, z = frame + 3 * a, frame + 3 * z + 3
                    out.append((a, z, 1) if strand == 1 else (n - z, n - a, -1))
    return out


def _contig_evidence(seq: str, long_codons: int, orf_seqs: Sequence[str], long_threshold: int) -> ContigEvidence:
    seq = seq.upper()
    ev = ContigEvidence(long_codons, 2 * (seq.count("G") + seq.count("C")) <= len(seq))
    if long_codons:
        ev.llr = readthrough_llr(*readthrough_test(orf_seqs))
    if ev.low_gc:
        orfs = _long_tag_orfs(seq, long_threshold)
        ev.tag_codons = sum((z - a) // 3 - 1 for a, z, _ in orfs)  # without the stop codon
        if ev.tag_codons >= CONTIG_MIN_LONG_CODONS:
            sampler = _LongOrfSampler()
            for a, z, strand in orfs:
                sampler.add(0, a, strand, seq[a:z] if strand == 1 else revcomp(seq[a:z]), 0, z - a)
            ev.tag_llr = readthrough_llr(*readthrough_test(sampler.sequences(), codon=_CODON_TAG))
    return ev


def contig_table(file_table: int, ev: ContigEvidence) -> int:
    """One contig's table: ``file_table`` unless its own evidence clears ``CONTIG_MIN_LLR`` the other way."""
    enough = ev.long_codons >= CONTIG_MIN_LONG_CODONS
    tga = enough and ev.llr >= CONTIG_MIN_LLR
    tag = ev.tag_codons >= CONTIG_MIN_LONG_CODONS and ev.tag_llr >= CONTIG_MIN_LLR
    # the stronger of the two tests decides, whatever the file's table
    if ev.low_gc and tag and (not tga or ev.tag_llr > ev.llr):
        return 15
    if file_table != 11:
        return 11 if enough and ev.llr <= -CONTIG_MIN_LLR else file_table
    return 4 if ev.low_gc and tga else 11


def two_table_switch(sum_11: float, sum_4: float) -> bool:
    """Whether a contig gets table 4, from its genes' summed score x length under tables 11 and 4."""
    gain = sum_4 - sum_11
    return gain >= TWO_TABLE_MIN_BASES and gain >= TWO_TABLE_MIN_GAIN * max(sum_11, TWO_TABLE_MIN_SUM)


def classify_contigs(
    sequences: Sequence[str],
    orfs: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    unclear: Optional[List[int]] = None,
) -> Tuple[ClassifierResult, np.ndarray]:
    """``(file result, table per contig)``. With ``orfs`` (the set-B ORF list of a single N-free contig) the scan is
    skipped, as in :func:`classify_from_set_b_orfs`. ``unclear`` (a list) receives the contigs two-table scoring looks
    at (section comment above ``TWO_TABLE_MIN_LLR``)."""
    if orfs is None:
        evidence: List[ContigEvidence] = []
        result = classify_genome((("", s) for s in sequences), evidence=evidence)
    else:
        if len(sequences) != 1:
            raise ValueError("classify_contigs: an ORF list is accepted for a single contig only")
        result, _ = classify_from_set_b_orfs(sequences, orfs, return_set_a=False)
        long_orfs = _sample_long_set_b_orfs(sequences, orfs, result.long_threshold_codons)
        evidence = [
            _contig_evidence(
                sequences[0], result.t4_25_stats.long_total_codons, long_orfs, result.long_threshold_codons
            )
        ]
    tables = np.array([contig_table(result.best_table, ev) for ev in evidence], dtype=np.int64)
    if unclear is not None and result.best_table == 11:
        unclear += [
            i
            for i, (t, ev) in enumerate(zip(tables.tolist(), evidence))
            if t == 11 and ev.low_gc and ev.long_codons and ev.llr >= TWO_TABLE_MIN_LLR
        ]
    return result, tables
