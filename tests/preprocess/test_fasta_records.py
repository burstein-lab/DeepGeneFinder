"""predict's FASTA parse (``preprocess.fasta.iter_fasta_records``) keeps Biopython's ``"fasta"`` rules."""

import gzip
import os
import tempfile
import unittest

from gene_finder.inference.fasta_io import load_sequences_from_fasta
from gene_finder.preprocess.fasta import iter_fasta_records

# (file bytes, expected (names, sequences) or the exception it raises)
CASES = {
    "crlf_blank_lines": (
        b">a desc here\r\nACGT\r\nacgt\r\n\r\n>b\nAC GT\nNNNN\n>\nACGT\n>c\n>d x\nTT\n",
        (["a", "b", "", "c", "d"], ["ACGTacgt", "ACGTNNNN", "ACGT", "", "TT"]),
    ),
    "tabs_and_spaced_header": (b">a\tdesc\nAC\tGT\n> spaced id\nGG\n", (["a", "spaced"], ["ACGT", "GG"])),
    "duplicate_ids": (b">a\nACGT\n>a\nTTTT\n", (["a", "a"], ["ACGT", "TTTT"])),
    "no_final_newline": (b">a\nACGT", (["a"], ["ACGT"])),
    "header_only": (b">only\n", (["only"], [""])),
    "empty": (b"", ([], [])),
    "vertical_tab_kept": (b">a\nAC\x0bGT\n", (["a"], ["AC\x0bGT"])),
    "text_before_header": (b"junk before\n>a\nACGT\n", ValueError),
    "blank_line_before_header": (b"\n>a\nACGT\n", ValueError),
    "non_ascii_sequence": (b">a\nAC\xc3\xa9GT\n", ValueError),
}


class FastaRecordsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _check(self, path, expected):
        if isinstance(expected, type):
            with self.assertRaises(expected):
                list(iter_fasta_records(path))
            return
        names, seqs = expected
        self.assertEqual(list(iter_fasta_records(path)), list(zip(names, seqs)))
        self.assertEqual(load_sequences_from_fasta(path), (seqs, names))

    def test_cases_plain_and_gzipped(self):
        for name, (data, expected) in CASES.items():
            with self.subTest(case=name):
                path = os.path.join(self.tmp.name, name + ".fasta")
                with open(path, "wb") as f:
                    f.write(data)
                self._check(path, expected)
                with gzip.open(path + ".gz", "wb") as f:
                    f.write(data)
                self._check(path + ".gz", expected)

    def test_matches_biopython(self):
        try:
            import Bio.SeqIO
        except ImportError:  # optional: the expected values above are Biopython's
            self.skipTest("Biopython not installed")
        for name, (data, expected) in CASES.items():
            if isinstance(expected, type):
                continue
            with self.subTest(case=name):
                path = os.path.join(self.tmp.name, name + ".fa")
                with open(path, "wb") as f:
                    f.write(data)
                with open(path) as h:
                    bio = [(r.id, str(r.seq)) for r in Bio.SeqIO.parse(h, "fasta")]
                self.assertEqual(list(iter_fasta_records(path)), bio)


if __name__ == "__main__":
    unittest.main()
