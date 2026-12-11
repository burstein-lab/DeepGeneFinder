"""
Tests for DNA sequence encoding using BioEnc.
"""

import unittest

import bioenc  # noqa: F401  (a required dependency: missing, it must fail, not skip)
import numpy as np

from gene_finder.preprocess.sequence_encoder import (
    FORWARD_STRAND,
    REVERSE_STRAND,
    encode_sequence,
    reverse_complement,
)


class TestBioEncK1Compatibility(unittest.TestCase):
    """Test that BioEnc k=1 encoding matches expected DeepGeneFinder vocabulary."""

    def test_k1_vocabulary(self):
        vocab = bioenc.get_vocab(k=1)
        self.assertEqual(vocab["<PAD>"], 0)
        self.assertEqual(vocab["N"], 1)
        self.assertEqual(vocab["A"], 2)
        self.assertEqual(vocab["C"], 3)
        self.assertEqual(vocab["G"], 4)
        self.assertEqual(vocab["T"], 5)
        self.assertEqual(bioenc.vocab_size(k=1), 6)

    def test_encode_sequence(self):
        test_cases = [
            ("A", [2]),
            ("C", [3]),
            ("G", [4]),
            ("T", [5]),
            ("N", [1]),
            ("ACGT", [2, 3, 4, 5]),
            ("ACGTN", [2, 3, 4, 5, 1]),
            ("NNN", [1, 1, 1]),
            ("NNACC", [1, 1, 2, 3, 3]),
            ("TGCA", [5, 4, 3, 2]),
            ("", []),
        ]

        for seq_str, expected in test_cases:
            with self.subTest(seq=seq_str):
                result = encode_sequence(seq_str)
                self.assertEqual(list(result), expected)


class SingleSequenceEncodingTests(unittest.TestCase):
    """Tests for single sequence encoding with various parameter combinations."""

    def test_parameter_combinations(self):
        test_sequences = [
            "ATGCGTAAC",
            "AAATTTCCCGGG",
            "NNNACTGGG",
        ]

        parameters = [
            dict(strand=FORWARD_STRAND, start_position=0),
            dict(strand=FORWARD_STRAND, start_position=1),
            dict(strand=REVERSE_STRAND, start_position=0),
            dict(strand=REVERSE_STRAND, start_position=1),
        ]

        for sequence in test_sequences:
            for params in parameters:
                with self.subTest(sequence=sequence[:10], **params):
                    result = encode_sequence(sequence, **params)
                    self.assertIsInstance(result, (list, np.ndarray))
                    self.assertTrue(all(int(x) == x for x in result))

    def test_reverse_complement_consistency(self):
        test_sequences = ["ATGCGT", "GATTACA", "ACGTACGTA"]

        for sequence in test_sequences:
            with self.subTest(seq=sequence[:8]):
                result_rc_param = encode_sequence(sequence, strand=-1)
                rc_sequence = reverse_complement(sequence)
                result_rc_manual = encode_sequence(rc_sequence, strand=1)
                self.assertEqual(list(result_rc_param), list(result_rc_manual))

    def test_edge_cases(self):
        edge_cases = [
            ("", 0),
            ("A", 1),
            ("AT", 2),
            ("ATG", 3),
            ("ATGC", 4),
            ("NNN", 3),
        ]

        for sequence, expected_length in edge_cases:
            for strand in [1, -1]:
                with self.subTest(seq=sequence, strand=strand):
                    result = encode_sequence(sequence, strand=strand)
                    self.assertEqual(len(result), expected_length)

    def test_invalid_strand(self):
        test_sequence = "ATGCGT"
        invalid_strands = ["invalid", "forward", "reverse", "both", ""]
        for strand in invalid_strands:
            with self.subTest(strand=strand):
                with self.assertRaises(ValueError):
                    encode_sequence(test_sequence, strand=strand)


if __name__ == "__main__":
    unittest.main(verbosity=2)
