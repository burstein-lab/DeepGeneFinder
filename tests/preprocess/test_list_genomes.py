"""``preprocess.fasta.list_genomes`` / the FASTA extension sets: one listing, per-site extensions."""

import glob
import os
import tempfile
import unittest

from gene_finder.inference.run import FASTA_EXTENSIONS
from gene_finder.preprocess.fasta import FASTA_EXTS, GENOME_FASTA_EXTS, list_genomes, with_gz


class ListGenomesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        for name in ("b.fasta", "a.fasta", "c.fna", "d.FASTA", "e.fasta.gz", "f.gff"):
            open(os.path.join(self.tmp.name, name), "w").close()
        os.mkdir(os.path.join(self.tmp.name, "sub"))
        open(os.path.join(self.tmp.name, "sub", "g.fasta"), "w").close()

    def test_matches_sorted_glob(self):
        d = self.tmp.name
        self.assertEqual(list_genomes(d), sorted(glob.glob(os.path.join(d, "*.fasta"))))
        self.assertEqual(list_genomes(d, ".fna"), sorted(glob.glob(os.path.join(d, "*.fna"))))
        both = sorted(glob.glob(os.path.join(d, "*.fasta")) + glob.glob(os.path.join(d, "*.fna")))
        self.assertEqual(list_genomes(d, ".fasta", ".fna"), both)
        self.assertEqual([os.path.basename(p) for p in both], ["a.fasta", "b.fasta", "c.fna"])  # case-sensitive

    def test_extension_sets(self):
        self.assertEqual(GENOME_FASTA_EXTS, (".fasta", ".fa", ".fna"))
        self.assertEqual(FASTA_EXTS, (".fasta", ".fa", ".fna", ".fas", ".fsa", ".seq"))
        self.assertEqual(FASTA_EXTENSIONS, with_gz(FASTA_EXTS))
        self.assertEqual(len(FASTA_EXTENSIONS), 12)
        self.assertTrue(all(e.endswith(".gz") for e in FASTA_EXTENSIONS[6:]))


if __name__ == "__main__":
    unittest.main()
