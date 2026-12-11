"""
Tests for encoding equivalence between training and inference pipelines.

This module verifies that the encoding approaches used during training
and inference produce identical results, which is critical for model
performance at inference time.

Key insight:
- Training (candidate_windows): encode_sequence(seq, strand)
- Inference (pipeline): bioenc.batch_tokenize_dna_both(), which RCs internally

These MUST produce identical token sequences for the model to work correctly.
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


class TestEncodingEquivalence(unittest.TestCase):
    """Test that training and inference encoding produce identical results."""

    def setUp(self):
        """Sample DNA sequences for testing."""
        self.test_sequences = [
            "ATGCGATCGATCG",  # Short sequence
            "ATGAAACCCGGGTTTATGCCC",  # Longer sequence
            "ATGCATGCATGCATGCATGCATGCATGC",  # Repetitive
            "AAAAAAAAAAA",  # Homopolymer A
            "TTTTTTTTTTT",  # Homopolymer T
            "GCGCGCGCGCGC",  # Alternating GC
            "ATGCGATCGATCGAATTCCGGAATTCCGG" * 10,  # Longer sequence (300 bp)
            "NNNNATGCGATCGNNNN",  # With N bases
            "ATGCGATNNNNCGATCG",  # N bases in middle
        ]

    def test_forward_strand_encoding_equivalence(self):
        """Verify forward strand encoding matches between approaches."""
        for seq in self.test_sequences:
            with self.subTest(seq=seq[:20]):
                # Training approach: direct encoding
                training_tokens = list(encode_sequence(seq, strand=1))

                # Inference approach: batch_tokenize_dna_both forward strand
                seq_bytes = np.frombuffer(seq.upper().encode(), dtype=np.uint8)
                forward_list, _ = bioenc.batch_tokenize_dna_both(
                    seq_bytes, np.array([len(seq)], dtype=np.int64), k=1, stride=1
                )
                inference_tokens = list(forward_list[0])

                self.assertEqual(
                    training_tokens,
                    inference_tokens,
                    f"Forward strand encoding mismatch for '{seq[:20]}...'\n"
                    f"Training: {training_tokens[:10]}...\n"
                    f"Inference: {inference_tokens[:10]}...",
                )

    def test_reverse_strand_encoding_equivalence(self):
        """
        Verify reverse strand encoding matches between approaches.

        Training approach (candidate_windows): encode_sequence(seq, REVERSE_STRAND), which must equal the
        forward encoding of the reverse-complement string.

        Inference approach: the reverse strand array of bioenc.batch_tokenize_dna_both().
        """
        for seq in self.test_sequences:
            with self.subTest(seq=seq[:20]):
                training_tokens = list(encode_sequence(seq, strand=REVERSE_STRAND))
                self.assertEqual(training_tokens, list(encode_sequence(reverse_complement(seq), strand=FORWARD_STRAND)))

                # Inference approach: batch_tokenize_dna_both reverse strand
                seq_bytes = np.frombuffer(seq.upper().encode(), dtype=np.uint8)
                _, reverse_list = bioenc.batch_tokenize_dna_both(
                    seq_bytes, np.array([len(seq)], dtype=np.int64), k=1, stride=1
                )
                inference_tokens = list(reverse_list[0])

                self.assertEqual(
                    training_tokens,
                    inference_tokens,
                    f"Reverse strand encoding mismatch for '{seq[:20]}...'\n"
                    f"Training (encode_sequence, reverse): {training_tokens[:10]}...\n"
                    f"Inference (batch_tokenize RC): {inference_tokens[:10]}...",
                )

    def test_reverse_complement_string_correctness(self):
        """Verify reverse_complement function works correctly."""
        # Basic test cases
        self.assertEqual(reverse_complement("ATGC"), "GCAT")
        self.assertEqual(reverse_complement("AAAA"), "TTTT")
        self.assertEqual(reverse_complement("CCCC"), "GGGG")
        self.assertEqual(reverse_complement("TTTT"), "AAAA")
        self.assertEqual(reverse_complement("GGGG"), "CCCC")
        self.assertEqual(reverse_complement("ATCG"), "CGAT")
        self.assertEqual(reverse_complement("GATTACA"), "TGTAATC")
        self.assertEqual(reverse_complement("AN"), "NT")

        # Edge cases
        self.assertEqual(reverse_complement(""), "")
        self.assertEqual(reverse_complement("A"), "T")
        self.assertEqual(reverse_complement("AT"), "AT")  # Palindrome
        self.assertEqual(reverse_complement("GCGC"), "GCGC")  # Palindrome

        # With N bases
        self.assertEqual(reverse_complement("ATGN"), "NCAT")
        self.assertEqual(reverse_complement("NNN"), "NNN")

        # Lowercase input (should be normalized to uppercase)
        self.assertEqual(reverse_complement("atcg"), "CGAT")

        # Unknown characters mapped to N
        self.assertEqual(reverse_complement("AX"), "NT")
        self.assertEqual(reverse_complement("NX"), "NN")

    def test_encoding_token_values(self):
        """Verify token values match expected mapping: PAD=0, N=1, A=2, C=3, G=4, T=5."""
        seq = "NACGT"
        tokens = list(encode_sequence(seq))
        expected = [1, 2, 3, 4, 5]  # N=1, A=2, C=3, G=4, T=5
        self.assertEqual(tokens, expected, f"Token mapping incorrect: {tokens} vs expected {expected}")

    def test_bioenc_tokenize_dna_both_equivalence(self):
        """
        Directly verify batch_tokenize_dna_both forward strand
        matches tokenize_dna with strand='forward'.
        """
        seq = "ATGCGATCGATCGATCGATCGATCG"
        seq_bytes = np.frombuffer(seq.upper().encode(), dtype=np.uint8)

        # Method 1: tokenize_dna with strand='forward'
        tokens_single = bioenc.tokenize_dna(seq_bytes, k=1, stride=1, strand="forward")

        # Method 2: batch_tokenize_dna_both forward
        forward_list, _ = bioenc.batch_tokenize_dna_both(seq_bytes, np.array([len(seq)], dtype=np.int64), k=1, stride=1)

        self.assertEqual(list(tokens_single), list(forward_list[0]))

    def test_bioenc_tokenize_dna_both_rc_equivalence(self):
        """
        Verify batch_tokenize_dna_both reverse strand
        matches tokenize_dna with strand='revcomp'.
        """
        seq = "ATGCGATCGATCGATCGATCGATCG"
        seq_bytes = np.frombuffer(seq.upper().encode(), dtype=np.uint8)

        # Method 1: tokenize_dna with strand='revcomp'
        tokens_single = bioenc.tokenize_dna(seq_bytes, k=1, stride=1, strand="revcomp")

        # Method 2: batch_tokenize_dna_both reverse
        _, reverse_list = bioenc.batch_tokenize_dna_both(seq_bytes, np.array([len(seq)], dtype=np.int64), k=1, stride=1)

        self.assertEqual(list(tokens_single), list(reverse_list[0]))


if __name__ == "__main__":
    unittest.main()
