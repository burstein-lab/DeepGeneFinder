"""Tests for ``classify_from_set_b_orfs`` - drives the codon-table
classifier off ORFs already produced by the unified ORFFinder. Verifies
agreement with the standalone genome scanner on synthetic genomes."""

import unittest

from gene_finder.codon_table import (
    classify_from_set_b_orfs,
    classify_genome,
    split_set_b_to_set_a,
    start_set_for,
    stop_set_for,
)
from gene_finder.preprocess.orf_api import ORFFinder
from tests.codon_table.synth import synthesize_fasta_records


def _extract_set_b_orfs(sequences):
    """Run ORFFinder with the set-B stop set and return (seq_idx, start, stop, strand)."""
    finder = ORFFinder(
        start_codons=start_set_for(11),
        stop_codons=stop_set_for(4),  # {TAA, TAG} == set-B
        min_len=60,
    )
    rows = []
    for seq_idx, seq in enumerate(sequences):
        result = finder.find(seq)
        f = result.forward
        for i in range(int(f.starts.size)):
            rows.append((seq_idx, int(f.starts[i]), int(f.stops[i]), 1))
        r = result.reverse
        for i in range(int(r.starts.size)):
            rows.append((seq_idx, int(r.starts[i]), int(r.stops[i]), -1))
    return rows


class TestSetBPathAgreesWithGenomeScan(unittest.TestCase):
    def _check_table(self, table_id, n_orfs=200, seed=10):
        records = synthesize_fasta_records(table_id, n_contigs=1, n_orfs=n_orfs, seed=seed)
        sequences = [seq for _, seq in records]

        # Reference: standalone single-pass scanner.
        ref = classify_genome(records)

        # Tested path: ORFFinder w/ set-B, then classify off the ORFs.
        set_b = _extract_set_b_orfs(sequences)
        result, set_a = classify_from_set_b_orfs(sequences, set_b)

        msg = (
            f"set-B path: table {result.best_table} ratio={result.long_ratio:.3f} "
            f"tga_rate={result.in_frame_tga_rate:.4f}; reference: table {ref.best_table}"
        )
        self.assertEqual(result.best_table, table_id, msg=msg)
        self.assertEqual(result.best_table, ref.best_table, msg=msg)
        # set_a is a list[(seq_idx, start, stop, strand)] - usable as ORF rows.
        for row in set_a:
            self.assertEqual(len(row), 4)
        # return_set_a=False (the inference path): same decision, no per-ORF list
        lean, none = classify_from_set_b_orfs(sequences, set_b, return_set_a=False)
        self.assertIsNone(none)
        self.assertEqual(lean, result)

    def test_table_11(self):
        self._check_table(11)

    def test_table_4(self):
        self._check_table(4)

    def test_table_25(self):
        self._check_table(25)


class TestSplitSetBHelper(unittest.TestCase):
    def test_split_returns_set_a_orfs(self):
        records = synthesize_fasta_records(11, n_contigs=1, n_orfs=100, seed=20)
        sequences = [seq for _, seq in records]
        set_b = _extract_set_b_orfs(sequences)
        set_a = split_set_b_to_set_a(sequences, set_b)
        # Every set-A ORF should be a sub-span of some set-B ORF (codon-aligned).
        self.assertGreater(len(set_a), 0)
        for seq_idx, start, stop, strand in set_a:
            self.assertGreaterEqual(start, 0)
            self.assertLess(start, stop)
            self.assertLessEqual(stop, len(sequences[seq_idx]))
            self.assertEqual((stop - start) % 3, 0)
            self.assertIn(strand, (-1, 1))


if __name__ == "__main__":
    unittest.main()
