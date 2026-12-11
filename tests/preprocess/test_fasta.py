"""The shared FASTA reader and string reverse complement (``gene_finder.preprocess.fasta``)."""

import gzip
import os
import tempfile
import unittest

from gene_finder.preprocess.fasta import iter_fasta, read_fasta, revcomp


class ReadFastaTests(unittest.TestCase):
    def _write(self, d, text, name="x.fasta", gz=False):
        p = os.path.join(d, name + (".gz" if gz else ""))
        with gzip.open(p, "wt") if gz else open(p, "w") as fh:
            fh.write(text)
        return p

    def test_upper_by_default_and_raw_on_request(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._write(d, ">a desc\nacgt\nAC\n>b\nGG\n")
            self.assertEqual(read_fasta(p), {"a": "ACGTAC", "b": "GG"})
            self.assertEqual(read_fasta(p, upper=False), {"a": "acgtAC", "b": "GG"})
            self.assertEqual(list(iter_fasta(p)), [("a", "acgtAC"), ("b", "GG")])

    def test_gzip_blank_lines_and_preamble(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._write(d, "junk\n>c1 x y\nAC GT\n\n>c2\n", gz=True)
            self.assertEqual(read_fasta(p), {"c1": "AC GT", "c2": ""})

    def test_repeated_id_keeps_first_position_last_sequence(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._write(d, ">a\nAA\n>b\nCC\n>a\nTT\n")
            self.assertEqual(list(read_fasta(p).items()), [("a", "TT"), ("b", "CC")])

    def test_empty_header(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._write(d, ">\nAC\n")
            self.assertEqual(read_fasta(p), {"": "AC"})


class RevcompTests(unittest.TestCase):
    def test_known(self):
        self.assertEqual(revcomp("ATGC"), "GCAT")
        self.assertEqual(revcomp("ATGN"), "NCAT")
        self.assertEqual(revcomp("ACGTN-"), "-NACGT")
        self.assertEqual(revcomp("acgR"), "Rcgt")  # case kept, IUPAC unchanged
        self.assertEqual(revcomp(""), "")

    def test_roundtrip(self):
        s = "ACGTNRYacgtn-KM"
        self.assertEqual(revcomp(revcomp(s)), s)
        self.assertEqual(len(revcomp(s)), len(s))


if __name__ == "__main__":
    unittest.main()
