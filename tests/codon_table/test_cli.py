"""Tests for ``gene-finder identify-table`` (codon_table/cli.py)."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from gene_finder.codon_table import cli
from gene_finder.codon_table.classifier import StopSetStats, _decide
from tests.codon_table.synth import synthesize_fasta_records


def _strict_loads(text):
    def _reject(token):
        raise ValueError(f"non-standard JSON token {token}")

    return json.loads(text, parse_constant=_reject)


class TestIdentifyTableCli(unittest.TestCase):
    def setUp(self):
        fd, self.fasta = tempfile.mkstemp(suffix=".fna")
        with os.fdopen(fd, "w") as f:
            for name, seq in synthesize_fasta_records(4, n_contigs=1, n_orfs=300, seed=2):
                f.write(f">{name}\n{seq}\n")
        self.addCleanup(os.unlink, self.fasta)

    def _run(self, argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(argv)
        self.assertEqual(rc, 0)
        return buf.getvalue()

    def test_json_output(self):
        payload = _strict_loads(self._run([self.fasta, "--json"]))
        self.assertEqual(payload["best_table"], 4)
        self.assertEqual(payload["fasta"], self.fasta)
        self.assertEqual(payload["long_threshold_codons"], cli.LONG_ORF_CODONS_DEFAULT)
        for key in ("confidence", "long_ratio", "in_frame_tga_rate", "method", "rule_table", "readthrough_llr"):
            self.assertIn(key, payload)

    def test_text_output(self):
        out = self._run([self.fasta, "--long-threshold", "200"])
        self.assertIn("Predicted table: 4", out)
        self.assertIn("Long ORFs:", out)

    def test_no_sequence_is_an_error(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt") as f:
            f.write("not a FASTA file\n")
            f.flush()
            with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as e:
                cli.main([f.name])
        self.assertEqual(e.exception.code, 2)
        self.assertIn("no sequence in", err.getvalue())

    def test_json_infinite_long_ratio_is_null(self):
        """long_ratio is inf when no set-B ORF is long; --json must not print the invalid JSON token Infinity."""
        res = _decide(StopSetStats(n_long=3, max_codons=300), StopSetStats(n_long=0), 1000, 250)
        self.assertEqual(res.long_ratio, float("inf"))
        with patch.object(cli, "classify_fasta", return_value=res):
            payload = _strict_loads(self._run([self.fasta, "--json"]))
        self.assertIsNone(payload["long_ratio"])
        self.assertEqual(payload["best_table"], res.best_table)


if __name__ == "__main__":
    unittest.main()
