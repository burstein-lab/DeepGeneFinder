"""Tests for gene_finder.inference.report - HTML inference report generation."""

import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from gene_finder.inference.report import generate_inference_report


def _make_df(n: int = 200) -> pd.DataFrame:
    rng = np.random.RandomState(42)
    return pd.DataFrame(
        {
            "sequence_id": pd.array([f"contig_{i % 10}" for i in range(n)], dtype="string"),
            "start": rng.randint(0, 100_000, size=n).astype(np.int32),
            "stop": rng.randint(100, 200_000, size=n).astype(np.int32),
            "strand": pd.array(rng.choice(["+", "-"], size=n), dtype="string"),
            "frame": rng.randint(0, 3, size=n).astype(np.int8),
            "score": rng.rand(n).astype(np.float32),
            "length": rng.randint(90, 10_000, size=n).astype(np.int32),
        }
    )


class TestInferenceReport(unittest.TestCase):
    def test_report_generates_html(self):
        df = _make_df(100)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "report.html")
            generate_inference_report(df, path, fasta_path="test.fasta", threshold=0.5)

            self.assertTrue(os.path.exists(path))
            content = open(path, encoding="utf-8").read()
            self.assertIn("<!DOCTYPE html>", content)
            self.assertIn("DeepGeneFinder", content)
            self.assertIn("Confidence Score Distribution", content)

    def test_report_with_config(self):
        df = _make_df(50)
        config = {"model": "test.pt", "batch_size": 1024}
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "report.html")
            generate_inference_report(df, path, config=config)

            content = open(path, encoding="utf-8").read()
            self.assertIn("Inference Configuration", content)
            self.assertIn("test.pt", content)

    def test_report_empty_df(self):
        df = _make_df(0)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "report.html")
            generate_inference_report(df, path)

            self.assertTrue(os.path.exists(path))
            content = open(path, encoding="utf-8").read()
            self.assertIn("Total Calls", content)

    def test_scores_below_threshold_still_counted(self):
        """Every row is an emitted call: the scalar threshold is shown for reference only, not re-applied."""
        df = _make_df(50)
        df["score"] = 0.1  # all below the scalar threshold
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "report.html")
            generate_inference_report(df, path, threshold=0.9)

            content = open(path, encoding="utf-8").read()
            self.assertRegex(content, r'Predicted Genes</div><div class="value"[^>]*>50</div>')


class TestInferenceReportPartialGenes(unittest.TestCase):
    """`predict --partial-genes` output (a trailing `partial` column) is reported, not silently dropped."""

    def test_partial_column_and_count_shown(self):
        df = _make_df(20)
        df["score"] = np.float32(0.9)
        df["partial"] = ["10", "01", "11"] + ["00"] * 17
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "report.html")
            generate_inference_report(df, path, threshold=0.5)
            content = open(path, encoding="utf-8").read()
        self.assertIn("<th>partial</th>", content)
        self.assertIn("<td>11</td>", content)
        self.assertIn('Partial Genes</div><div class="value">3</div>', content)

    def test_low_scoring_calls_are_reported(self):
        """The frame holds only emitted calls: partial calls (classifier probability, often < 0.5) and complete calls
        of low length bins are genes too, so none is hidden behind the scalar threshold."""
        df = _make_df(20)
        df["score"] = np.float32(0.9)
        df.loc[:2, "score"] = np.float32(0.3)
        df["partial"] = ["10", "01", "11"] + ["00"] * 17
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "report.html")
            generate_inference_report(df, path, threshold=0.5)
            content = open(path, encoding="utf-8").read()
        self.assertIn('Predicted Genes</div><div class="value" style="color:#029e73">20</div>', content)
        self.assertIn("<td>0.3000</td>", content)
        self.assertIn("<td>11</td>", content)
        self.assertEqual(content.count("<tr><td>"), 20)
        # every row is a call (not a scored ORF), so no "Total ORFs" / always-100% "Positive Rate" tile
        self.assertIn('Total Calls</div><div class="value">20</div>', content)
        self.assertNotIn("Total ORFs", content)
        self.assertNotIn("Positive Rate", content)

    def test_no_partial_column_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "report.html")
            generate_inference_report(_make_df(20), path, threshold=0.5)
            content = open(path, encoding="utf-8").read()
        self.assertNotIn("Partial Genes", content)
        self.assertNotIn("<th>partial</th>", content)


if __name__ == "__main__":
    unittest.main()
