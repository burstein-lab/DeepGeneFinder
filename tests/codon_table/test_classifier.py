"""Unit tests for the codon-table classifier.

Synthetic genomes are generated under a known table; the classifier must
recover that table.  We test 11, 4 and 25 on single-contig genomes and
11 on a multi-contig genome, plus a few low-level invariants.
"""

import unittest

from gene_finder.codon_table import (
    PROKARYOTIC_TABLES,
    classify_genome,
    stream_fasta,
)
from gene_finder.codon_table.classifier import StopSetStats, _decide
from gene_finder.preprocess.fasta import revcomp
from tests.codon_table.synth import (
    synthesize_fasta_records,
)


class TestSynthClassification(unittest.TestCase):
    def test_table_11(self):
        records = synthesize_fasta_records(11, n_contigs=1, n_orfs=400, seed=1)
        result = classify_genome(records)
        self.assertEqual(result.best_table, 11, msg=result.explain())
        self.assertGreater(result.long_ratio, 0.65, msg=result.explain())

    def test_table_4(self):
        records = synthesize_fasta_records(4, n_contigs=1, n_orfs=400, seed=2)
        result = classify_genome(records)
        self.assertEqual(result.best_table, 4, msg=result.explain())
        self.assertLess(result.long_ratio, 0.40, msg=result.explain())
        self.assertLess(result.in_frame_tga_rate, 0.04, msg=result.explain())

    def test_table_25(self):
        records = synthesize_fasta_records(25, n_contigs=1, n_orfs=400, seed=3)
        result = classify_genome(records)
        self.assertEqual(result.best_table, 25, msg=result.explain())
        self.assertGreaterEqual(result.in_frame_tga_rate, 0.04, msg=result.explain())

    def test_multi_contig_table_11(self):
        records = synthesize_fasta_records(11, n_contigs=4, n_orfs=120, seed=10)
        result = classify_genome(records)
        self.assertEqual(result.best_table, 11)


class TestHighGcT11Regression(unittest.TestCase):
    """Regression: high-GC T11 bacteria must NOT be mis-classified as T4/T25.

    Real high-GC T11 bacteria (Agrobacterium, Mycobacterium, Thermus,
    Deinococcus, Brevundimonas, ...) elevate ``in_frame_tga_rate`` above
    0.012 because more of their CDSs naturally end with TGA - when set-B
    walks extend such CDSs past their stop, the internal TGA count grows.
    Without the ``a_max >= 5 * long_threshold`` override, these get
    misclassified as T25 (tga_rate band) or T4 (long_ratio < 0.55).
    """

    def test_high_gc_t11_with_t25_band_tga_rate(self):
        # Agrobacterium fabrum C58 stats (real genome, 59% GC).
        # tga_rate=0.0134 (above 0.012 T25 threshold), long_ratio=0.41,
        # but max set-A ORF is 2831 codons - only possible if TGA is a stop.
        t11 = StopSetStats(n_long=1000, long_total_codons=400_000, max_codons=2831)
        t425 = StopSetStats(
            n_long=2440,
            long_total_codons=970_000,
            max_codons=4500,
            in_frame_tga_count_in_long=13_000,  # tga_rate ~ 0.0134
        )
        result = _decide(t11, t425, nt_scanned=5_000_000, long_threshold=300)
        self.assertEqual(
            result.best_table,
            11,
            msg=(
                f"high-GC T11 mis-classified: tga={result.in_frame_tga_rate:.4f}, "
                f"lr={result.long_ratio:.3f}, a_max={t11.max_codons}"
            ),
        )

    def test_high_gc_t11_with_t4_band_long_ratio(self):
        # M. tuberculosis-style stats (66% GC). tga_rate=0.011 (in T4 band),
        # long_ratio=0.38 (below T4 cutoff 0.55), but max set-A ORF = 4151.
        t11 = StopSetStats(n_long=800, long_total_codons=300_000, max_codons=4151)
        t425 = StopSetStats(
            n_long=2100,
            long_total_codons=900_000,
            max_codons=4500,
            in_frame_tga_count_in_long=9_900,  # tga_rate ~ 0.011
        )
        result = _decide(t11, t425, nt_scanned=4_400_000, long_threshold=300)
        self.assertEqual(
            result.best_table,
            11,
            msg=(
                f"high-GC T11 mis-classified: tga={result.in_frame_tga_rate:.4f}, "
                f"lr={result.long_ratio:.3f}, a_max={t11.max_codons}"
            ),
        )

    def test_t25_still_classified_with_short_max(self):
        # Real T25 has short max set-A ORFs (TGA shatters every CDS), so
        # the a_max override must NOT fire on T25-shaped stats.
        # Gracilibacteria-style: tga_rate~0.018, long_ratio~0.11, a_max small.
        t11 = StopSetStats(n_long=30, long_total_codons=12_000, max_codons=600)
        t425 = StopSetStats(
            n_long=270,
            long_total_codons=110_000,
            max_codons=900,
            in_frame_tga_count_in_long=1_980,  # tga_rate ~ 0.018
        )
        result = _decide(t11, t425, nt_scanned=2_000_000, long_threshold=300)
        self.assertEqual(result.best_table, 25, msg=result.explain())

    def test_t4_still_classified_with_short_max(self):
        # Real T4 (Mycoplasma): low long_ratio, moderate tga_rate, short a_max.
        t11 = StopSetStats(n_long=20, long_total_codons=8_000, max_codons=500)
        t425 = StopSetStats(
            n_long=220,
            long_total_codons=90_000,
            max_codons=1000,
            in_frame_tga_count_in_long=540,  # tga_rate ~ 0.006
        )
        result = _decide(t11, t425, nt_scanned=580_000, long_threshold=300)
        self.assertEqual(result.best_table, 4, msg=result.explain())


class TestLowLevel(unittest.TestCase):
    def test_revcomp_roundtrip(self):
        s = "ACGTNACGTACCGTGTGAATTAA"
        self.assertEqual(revcomp(revcomp(s)), s)

    def test_revcomp_known(self):
        self.assertEqual(revcomp("ATGN"), "NCAT")

    def test_table_codons_are_triplets(self):
        for tid, info in PROKARYOTIC_TABLES.items():
            for s in info["stops"]:
                self.assertEqual(len(s), 3, f"table {tid} stop {s!r}")
            for s in info["starts"]:
                self.assertEqual(len(s), 3, f"table {tid} start {s!r}")

    def test_stream_fasta_handles_multi_contig(self):
        import os
        import tempfile

        fa = ">a\nACGT\nACGT\n>b\nTTTT\n"
        with tempfile.NamedTemporaryFile("w", suffix=".fa", delete=False) as fh:
            fh.write(fa)
            path = fh.name
        try:
            records = list(stream_fasta(path))
        finally:
            os.unlink(path)
        self.assertEqual(records, [("a", "ACGTACGT"), ("b", "TTTT")])


if __name__ == "__main__":
    unittest.main()
