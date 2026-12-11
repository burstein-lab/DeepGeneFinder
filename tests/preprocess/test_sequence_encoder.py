"""
Tests for gene_finder.preprocess.sequence_encoder - encode_sequence and reverse_complement.

Covers:
- Token mapping: PAD=0, N=1, A=2, C=3, G=4, T=5
- Forward/reverse strand encoding
- Edge cases: empty, single base, N bases, lowercase
- reverse_complement: correctness, double-RC identity, empty
- start_position parameter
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


class TestEncodeSequenceForward(unittest.TestCase):
    def test_known_tokens(self):
        """Each base maps to its expected token index."""
        tokens = encode_sequence("NACGT")
        # N=1, A=2, C=3, G=4, T=5
        self.assertListEqual(tokens.tolist(), [1, 2, 3, 4, 5])

    def test_all_same_base(self):
        tokens = encode_sequence("AAAA")
        self.assertListEqual(tokens.tolist(), [2, 2, 2, 2])

    def test_empty_sequence(self):
        tokens = encode_sequence("")
        self.assertEqual(tokens.size, 0)
        self.assertEqual(tokens.dtype, np.uint8)

    def test_single_base(self):
        for base, expected in [("A", 2), ("C", 3), ("G", 4), ("T", 5), ("N", 1)]:
            with self.subTest(base=base):
                tokens = encode_sequence(base)
                self.assertListEqual(tokens.tolist(), [expected])

    def test_lowercase_treated_as_uppercase(self):
        upper = encode_sequence("ATCG")
        lower = encode_sequence("atcg")
        np.testing.assert_array_equal(upper, lower)

    def test_output_dtype_is_uint8(self):
        tokens = encode_sequence("ATCG")
        self.assertEqual(tokens.dtype, np.uint8)

    def test_long_sequence(self):
        seq = "ACGT" * 1000
        tokens = encode_sequence(seq)
        self.assertEqual(len(tokens), 4000)
        # Pattern should repeat
        np.testing.assert_array_equal(tokens[:4], tokens[4:8])


class TestEncodeSequenceReverse(unittest.TestCase):
    def test_reverse_complement_encoding(self):
        """Encoding with REVERSE_STRAND should give RC tokens."""
        rev_tokens = encode_sequence("ATCG", strand=REVERSE_STRAND)
        # RC of ATCG = CGAT -> tokens: C=3, G=4, A=2, T=5
        self.assertListEqual(rev_tokens.tolist(), [3, 4, 2, 5])

    def test_reverse_matches_manual_rc(self):
        """Encoding RC strand should match encoding the RC string on forward strand."""
        seq = "ATGCCCGGGTTT"
        rev_tokens = encode_sequence(seq, strand=REVERSE_STRAND)
        rc_fwd_tokens = encode_sequence(reverse_complement(seq), strand=FORWARD_STRAND)
        np.testing.assert_array_equal(rev_tokens, rc_fwd_tokens)


class TestEncodeSequenceStartPosition(unittest.TestCase):
    def test_start_position_0_is_default(self):
        tokens_default = encode_sequence("ATCG")
        tokens_explicit = encode_sequence("ATCG", start_position=0)
        np.testing.assert_array_equal(tokens_default, tokens_explicit)

    def test_start_position_1_skips_first(self):
        tokens = encode_sequence("ATCG", start_position=1)
        expected = encode_sequence("ATCG")[1:]
        np.testing.assert_array_equal(tokens, expected)

    def test_start_position_negative_raises(self):
        with self.assertRaises(ValueError):
            encode_sequence("ATCG", start_position=-1)

    def test_invalid_strand_raises(self):
        with self.assertRaises(ValueError):
            encode_sequence("ATCG", strand=0)


class TestReverseComplement(unittest.TestCase):
    def test_simple_rc(self):
        self.assertEqual(reverse_complement("ATCG"), "CGAT")

    def test_all_a(self):
        self.assertEqual(reverse_complement("AAAA"), "TTTT")

    def test_all_t(self):
        self.assertEqual(reverse_complement("TTTT"), "AAAA")

    def test_all_c(self):
        self.assertEqual(reverse_complement("CCCC"), "GGGG")

    def test_all_g(self):
        self.assertEqual(reverse_complement("GGGG"), "CCCC")

    def test_empty(self):
        self.assertEqual(reverse_complement(""), "")

    def test_double_rc_is_identity(self):
        seq = "ATGCCCGGGTTTAAACCC"
        self.assertEqual(reverse_complement(reverse_complement(seq)), seq)

    def test_palindrome(self):
        """Palindromic sequences are their own RC."""
        self.assertEqual(reverse_complement("AATT"), "AATT")
        self.assertEqual(reverse_complement("ACGT"), "ACGT")

    def test_length_preserved(self):
        seq = "ATGCCCGGGTTT"
        self.assertEqual(len(reverse_complement(seq)), len(seq))

    def test_lowercase_handled(self):
        # reverse_complement calls .upper()
        rc = reverse_complement("atcg")
        self.assertEqual(rc, "CGAT")


if __name__ == "__main__":
    unittest.main(verbosity=2)
