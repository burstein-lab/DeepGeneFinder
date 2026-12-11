"""Per-contig ground truth: ``load_ground_truth_by_seqid`` + ``ground_truth_for_record`` edge cases."""

import os
import tempfile
import unittest

from gene_finder.data.ground_truth import ground_truth_for_record, load_ground_truth_by_seqid


class TestGroundTruthBySeqid(unittest.TestCase):
    def _gff(self, rows):
        f = tempfile.NamedTemporaryFile("w", suffix=".gff", delete=False)
        f.write("##gff-version 3\n")
        for seqid, s, e, st in rows:
            f.write(f"{seqid}\tRefSeq\tCDS\t{s}\t{e}\t.\t{st}\t0\tID=x\n")
        f.close()
        self.addCleanup(os.unlink, f.name)
        return f.name

    def test_multi_contig_genes_stay_on_their_contig(self):
        by = load_ground_truth_by_seqid(self._gff([("chr", 1, 300, "+"), ("plasmid", 1, 90, "-")]))
        self.assertEqual(ground_truth_for_record(by, "chr", ["chr", "plasmid", "other"]), {(0, 300, 1)})
        self.assertEqual(ground_truth_for_record(by, "plasmid", ["chr", "plasmid", "other"]), {(0, 90, -1)})
        self.assertEqual(ground_truth_for_record(by, "other", ["chr", "plasmid", "other"]), set())

    def test_single_sequence_file_applies_to_any_record_name(self):
        by = load_ground_truth_by_seqid(self._gff([("NC_000913.3", 1, 300, "+")]))
        self.assertEqual(ground_truth_for_record(by, "ecoli_k12", ["ecoli_k12"]), {(0, 300, 1)})

    def test_single_sequence_gff_not_applied_to_other_contigs(self):
        """A chromosome-only GFF does not hand its genes to the plasmid records of the same FASTA."""
        by = load_ground_truth_by_seqid(self._gff([("NC_1.1", 1, 300, "+")]))
        ids = ["NC_1.1", "NC_2.1"]
        self.assertEqual(ground_truth_for_record(by, "NC_1.1", ids), {(0, 300, 1)})
        self.assertEqual(ground_truth_for_record(by, "NC_2.1", ids), set())
        # ids spelled differently in a multi-record FASTA: nothing can be matched safely
        self.assertEqual(ground_truth_for_record(by, "chr", ["chr", "plasmid"]), set())


if __name__ == "__main__":
    unittest.main()
