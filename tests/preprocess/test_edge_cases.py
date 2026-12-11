"""
Edge case tests for DeepGeneFinder.
"""

import unittest

import bioenc  # noqa: F401  (a required dependency: missing, it must fail, not skip)
import numpy as np

from gene_finder.preprocess.orf_api import ORFFinder
from gene_finder.preprocess.sequence_encoder import encode_sequence


class EmptyInputTests(unittest.TestCase):
    """Test handling of empty inputs."""

    def test_empty_sequence_encoding(self):
        result = encode_sequence("")
        self.assertEqual(len(result), 0)
        self.assertIsInstance(result, (list, np.ndarray))

    def test_orf_finder_with_empty_sequence(self):
        finder = ORFFinder()
        result = finder.find("")

        self.assertEqual(result.forward.starts.size, 0)
        self.assertEqual(result.forward.stops.size, 0)
        self.assertEqual(result.reverse.starts.size, 0)
        self.assertEqual(result.reverse.stops.size, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
