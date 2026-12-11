"""apply_length_conditional_threshold: bin selection at the edges, the catch-all, the inclusive score
comparison, and input validation."""

import unittest

import numpy as np

from gene_finder.inference.post_processing.length_threshold import apply_length_conditional_threshold as apply

BINS = [(150, 0.8), (300, 0.5), (None, 0.2)]


class LengthThresholdTests(unittest.TestCase):
    def test_bin_edges_are_exclusive_upper_bounds(self):
        # length < 150 -> 0.8; 150 <= length < 300 -> 0.5; >= 300 -> 0.2
        lengths = np.array([149, 150, 299, 300, 10**7])
        scores = np.full(5, 0.6)
        np.testing.assert_array_equal(apply(scores, lengths, BINS), [False, True, True, True, True])
        scores = np.full(5, 0.3)
        np.testing.assert_array_equal(apply(scores, lengths, BINS), [False, False, False, True, True])

    def test_threshold_is_inclusive(self):
        np.testing.assert_array_equal(apply(np.array([0.5, 0.4999]), np.array([200, 200]), BINS), [True, False])

    def test_single_catch_all_bin(self):
        keep = apply(np.array([0.1, 0.9]), np.array([90, 5000]), [(None, 0.5)])
        np.testing.assert_array_equal(keep, [False, True])

    def test_numeric_sentinel_acts_as_catch_all(self):
        keep = apply(np.array([0.6, 0.6]), np.array([100, 10**6]), [(150, 0.7), (10**9, 0.5)])
        np.testing.assert_array_equal(keep, [False, True])

    def test_finite_last_bin_catches_longer_orfs(self):
        # a finite last bin (e.g. --length-bins '[[150,0.8],[300,0.6]]') also gates longer ORFs, as in C++
        keep = apply(np.array([0.9, 0.7, 0.5]), np.array([100, 500, 10**6]), [(150, 0.8), (300, 0.6)])
        np.testing.assert_array_equal(keep, [True, True, False])

    def test_empty_input(self):
        self.assertEqual(apply(np.zeros(0), np.zeros(0, np.int64), BINS).shape, (0,))

    def test_validation(self):
        s, n = np.ones(2), np.array([1, 2])
        with self.assertRaises(ValueError):
            apply(s, np.array([1]), BINS)  # shape mismatch
        with self.assertRaises(ValueError):
            apply(s, n, [])
        with self.assertRaises(ValueError):
            apply(s, n, [(None, 0.5), (300, 0.2)])  # None only on the last bin
        with self.assertRaises(ValueError):
            apply(s, n, [(300, 0.5), (300, 0.2)])  # strictly increasing
        with self.assertRaises(ValueError):
            apply(s, n, [(300, 0.5), (150, 0.2)])


if __name__ == "__main__":
    unittest.main()
