"""Translation-table classifier (NCBI tables 11 / 4 / 25).

Two entry points:

* ``classify_fasta(path)`` / ``classify_genome(records)`` - single-pass
  scan of a genome (identify-table; the C++ engine's ``classify_scan``
  computes the same statistics). The inference pipeline uses it for
  multi-contig or N-containing input.
* ``classify_from_set_b_orfs(sequences, orfs, ...)`` - drive the
  classifier off ORFs produced by the unified ``ORFFinder`` (set-B stop
  set ``{TAA, TAG}``). The inference pipeline uses it only for a single
  N-free contig: the ORF list misses the set-A ORFs inside set-B ORFs that
  run off a contig end, and the N-rich ORFs the ORF finder drops.

``classify_contigs(sequences)`` adds a table per contig (``genetic_code="contig"``).
"""

from .classifier import (
    PROKARYOTIC_TABLES,
    ClassifierResult,
    StopSetStats,
    classify_contigs,
    classify_fasta,
    classify_from_set_b_orfs,
    classify_genome,
    split_set_b_to_set_a,
    start_set_for,
    stop_set_for,
    stream_fasta,
    two_table_switch,
)

__all__ = [
    "PROKARYOTIC_TABLES",
    "ClassifierResult",
    "StopSetStats",
    "classify_contigs",
    "classify_fasta",
    "classify_from_set_b_orfs",
    "classify_genome",
    "two_table_switch",
    "split_set_b_to_set_a",
    "stop_set_for",
    "start_set_for",
    "stream_fasta",
]
