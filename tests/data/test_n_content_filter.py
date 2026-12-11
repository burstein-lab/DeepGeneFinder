"""Tests for N-content filtering of ORFs from assembly gaps (the ORF finder's ``max_n_fraction``)."""

import unittest

import bioenc  # noqa: F401  (a required dependency: missing, it must fail, not skip)

from gene_finder.preprocess.find_orf_cpu import ORFFinder  # noqa: E402


def _orf(n_before: int, body: str) -> str:
    """ATG + body + TAA after n_before A's (forward ORF [n_before, n_before + len)), padded with A's."""
    return "A" * n_before + "ATG" + body + "TAA" + "A" * 30


class TestNFractionFilter(unittest.TestCase):
    """ORFFinder drops ORFs whose N count exceeds ``max_n_fraction * length`` (N/n only)."""

    def _fwd(self, seq, max_n_fraction):
        res = ORFFinder(min_len=30, max_n_fraction=max_n_fraction).find(seq)
        return set(zip(res.forward.starts.tolist(), res.forward.stops.tolist()))

    def test_boundary_threshold(self):
        # 120 bp ORF [3, 123): ATG + 114 body + TAA. 12 N (exactly 10%) passes at 0.1; 15 N is dropped.
        ok = _orf(3, "GCA" * 34 + "N" * 12)
        self.assertIn((3, 123), self._fwd(ok, 0.1))
        bad = _orf(3, "GCA" * 33 + "N" * 15)
        self.assertNotIn((3, 123), self._fwd(bad, 0.1))
        self.assertIn((3, 123), self._fwd(bad, 1.0))  # 1.0 disables the filter

    def test_lowercase_n_counts(self):
        self.assertNotIn((3, 123), self._fwd(_orf(3, "GCA" * 33 + "n" * 15), 0.1))

    def test_clean_orf_passes_zero_threshold(self):
        self.assertIn((3, 99), self._fwd(_orf(3, "GCA" * 30), 0.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
