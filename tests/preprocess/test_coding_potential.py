"""Strand symmetry of the re-ranker's coding-potential feature (``preprocess.coding_potential``).

A reverse-strand ORF must be scored over the same coding interior as the identical gene on the forward
strand of the reverse complement: ``[start, stop-3)`` on its own strand (symmetric window).
"""

import unittest

import numpy as np
import torch

from gene_finder.preprocess import coding_potential as CP
from gene_finder.preprocess.fasta import revcomp


def _mirror(cands, n):
    """(start, stop, strand) on seq -> the same ORF on revcomp(seq)."""
    c = np.asarray(cands, np.int64)
    return np.column_stack([n - c[:, 1], n - c[:, 0], -c[:, 2]])


class TestCodingPotentialStrandSymmetry(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.seq = "".join(rng.choice(list("ACGT"), 30_000))
        self.n = len(self.seq)
        self.rc = revcomp(self.seq)
        # ORF-shaped intervals (length a multiple of 3), both strands, including >= MIN_CODING_LEN ones
        starts = rng.integers(0, self.n - 3000, 400)
        lens = 3 * rng.integers(30, 900, 400)
        strands = rng.choice([1, -1], 400)
        self.cands = np.column_stack([starts, starts + lens, strands]).astype(np.int64)
        self.dev = torch.device("cpu")

    def test_gene_and_reverse_complement_score_identically(self):
        lr = torch.from_numpy(np.random.default_rng(1).normal(size=CP.VOCAB).astype(np.float32))
        a = CP.score_candidates(lr, self.seq, self.cands, self.dev)
        b = CP.score_candidates(lr, self.rc, _mirror(self.cands, self.n), self.dev)
        np.testing.assert_array_equal(a, b)
        self.assertTrue(np.any(a != 0))

    def test_single_reverse_gene_matches_its_forward_mirror(self):
        lr = torch.from_numpy(np.random.default_rng(2).normal(size=CP.VOCAB).astype(np.float32))
        a, b = 3000, 3000 + 3 * 400
        fwd = CP.score_candidates(lr, self.seq, [[a, b, 1]], self.dev)
        rev = CP.score_candidates(lr, self.rc, [[self.n - b, self.n - a, -1]], self.dev)
        self.assertEqual(fwd[0], rev[0])

    def test_self_trained_table_is_strand_symmetric(self):
        t1 = CP.adaptive_logratio(self.seq, self.cands, self.dev)
        t2 = CP.adaptive_logratio(self.rc, _mirror(self.cands, self.n), self.dev)
        self.assertTrue(bool(torch.any(t1 != 0)))
        torch.testing.assert_close(t1, t2, rtol=0, atol=0)

    def test_adaptive_scores_symmetric(self):
        a = CP.score_candidates_adaptive(self.seq, self.cands, device=self.dev)
        b = CP.score_candidates_adaptive(self.rc, _mirror(self.cands, self.n), device=self.dev)
        np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
