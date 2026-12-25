"""gene_finder.__version__ is pyproject.toml's version."""

import re
import unittest
from pathlib import Path

import gene_finder


class VersionTest(unittest.TestCase):
    def test_same_as_pyproject(self):
        pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
        self.assertEqual(gene_finder.__version__, re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.M)[1])


if __name__ == "__main__":
    unittest.main()
