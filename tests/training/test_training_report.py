"""
Unit tests for gene_finder.training.reporting.html_report.

Covers:
- format_param_count: K/M suffix formatting
- generate_training_report: HTML report generation
"""

import os
import tempfile
import unittest

import numpy as np

from gene_finder.training.reporting.html_report import format_param_count, generate_training_report

# ---------------------------------------------------------------------------
# format_param_count
# ---------------------------------------------------------------------------


class TestFormatParamCount(unittest.TestCase):
    def test_millions(self):
        self.assertEqual(format_param_count(1_500_000), "1.5M")

    def test_exactly_one_million(self):
        self.assertEqual(format_param_count(1_000_000), "1.0M")

    def test_thousands(self):
        self.assertEqual(format_param_count(50_000), "50.0K")

    def test_exactly_one_thousand(self):
        self.assertEqual(format_param_count(1_000), "1.0K")

    def test_below_thousand(self):
        self.assertEqual(format_param_count(999), "999")

    def test_zero(self):
        self.assertEqual(format_param_count(0), "0")

    def test_small_number(self):
        self.assertEqual(format_param_count(42), "42")

    def test_large_millions(self):
        self.assertEqual(format_param_count(123_456_789), "123.5M")


# ---------------------------------------------------------------------------
# generate_training_report
# ---------------------------------------------------------------------------


def _make_test_epoch_metrics(n_epochs=3):
    """Build synthetic epoch_metrics for testing."""
    return [
        {
            "epoch": i,
            "train_loss": 0.5 - i * 0.1,
            "eval_loss": 0.6 - i * 0.08,
            "roc_auc": 0.7 + i * 0.05,
            "pr_auc": 0.65 + i * 0.05,
            "f1_optimal": 0.6 + i * 0.1,
            "precision_optimal": 0.7 + i * 0.05,
            "recall_optimal": 0.65 + i * 0.05,
            "balanced_accuracy_optimal": 0.75 + i * 0.05,
            "optimal_threshold": 0.45 + i * 0.02,
        }
        for i in range(n_epochs)
    ]


def _make_test_curve_data():
    """Build synthetic curve_data for testing."""
    bins = np.linspace(0.01, 0.99, 50)
    return {
        "fpr": np.array([0.0, 0.2, 0.5, 1.0]),
        "tpr": np.array([0.0, 0.6, 0.85, 1.0]),
        "roc_auc": 0.85,
        "precision": np.array([1.0, 0.9, 0.7, 0.5]),
        "recall": np.array([0.0, 0.4, 0.7, 1.0]),
        "pr_auc": 0.78,
        "optimal_threshold": 0.49,
        "precision_optimal": 0.8,
        "recall_optimal": 0.75,
        "f1_optimal": 0.77,
        "thresholds": np.linspace(0.01, 0.99, 50),
        "f1_scores": np.random.RandomState(42).rand(50),
        "score_histogram_bins": bins,
        "score_histogram_positive_counts": np.array([max(1, int(40 - i / 2)) for i in range(50)]),
        "score_histogram_negative_counts": np.array([max(1, int(8 + i / 3)) for i in range(50)]),
    }


class TestGenerateTrainingReport(unittest.TestCase):
    def test_creates_html_file(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "training_report.html")
            generate_training_report(
                epoch_metrics=_make_test_epoch_metrics(),
                best_epoch=2,
                best_curve_data=_make_test_curve_data(),
                save_path=path,
            )
            self.assertTrue(os.path.exists(path))
            content = open(path).read()
            self.assertIn("<!DOCTYPE html>", content)

    def test_report_contains_expected_sections(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "report.html")
            generate_training_report(
                epoch_metrics=_make_test_epoch_metrics(),
                best_epoch=2,
                best_curve_data=_make_test_curve_data(),
                save_path=path,
            )
            content = open(path).read()
            self.assertIn("Training Report", content)
            self.assertIn("Training Progress", content)
            self.assertIn("Best Model", content)
            self.assertIn("Per-Epoch Metrics", content)
            self.assertIn("Score Distribution", content)
            # Should contain Plotly interactive charts
            self.assertIn("plotly", content.lower())

    def test_epoch_table_has_all_rows(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "report.html")
            metrics = _make_test_epoch_metrics(5)
            generate_training_report(
                epoch_metrics=metrics,
                best_epoch=3,
                best_curve_data=_make_test_curve_data(),
                save_path=path,
            )
            content = open(path).read()
            # 5 data rows + 1 header
            self.assertEqual(content.count("<tr"), 6)

    def test_best_epoch_highlighted(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "report.html")
            generate_training_report(
                epoch_metrics=_make_test_epoch_metrics(),
                best_epoch=1,
                best_curve_data=_make_test_curve_data(),
                save_path=path,
            )
            content = open(path).read()
            self.assertIn('class="best-row"', content)

    def test_no_curve_data(self):
        """Report generates without error when no curve data is available."""
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "report.html")
            generate_training_report(
                epoch_metrics=_make_test_epoch_metrics(),
                best_epoch=None,
                best_curve_data={},
                save_path=path,
            )
            self.assertTrue(os.path.exists(path))
            content = open(path).read()
            # Should still have loss chart and table
            self.assertIn("Training Progress", content)
            self.assertIn("Per-Epoch Metrics", content)
            # No ROC/PR sections
            self.assertNotIn("Classification Curves", content)

    def test_histogram_payload_does_not_depend_on_raw_scores(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "report.html")
            curve_data = _make_test_curve_data()
            curve_data["probabilities"] = np.linspace(0.0, 1.0, 5000)
            curve_data["labels"] = np.tile([0, 1], 2500)
            generate_training_report(
                epoch_metrics=_make_test_epoch_metrics(),
                best_epoch=2,
                best_curve_data=curve_data,
                save_path=path,
            )
            content = open(path).read()
            self.assertIn("Score Distribution", content)
            self.assertNotIn('"probabilities"', content)
            self.assertNotIn('"labels"', content)

    def test_single_epoch(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "report.html")
            generate_training_report(
                epoch_metrics=_make_test_epoch_metrics(1),
                best_epoch=0,
                best_curve_data=_make_test_curve_data(),
                save_path=path,
            )
            self.assertTrue(os.path.exists(path))

    def test_overwrites_existing(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "report.html")
            generate_training_report(
                epoch_metrics=_make_test_epoch_metrics(1),
                best_epoch=0,
                best_curve_data={},
                save_path=path,
            )
            size1 = os.path.getsize(path)
            generate_training_report(
                epoch_metrics=_make_test_epoch_metrics(5),
                best_epoch=4,
                best_curve_data=_make_test_curve_data(),
                save_path=path,
            )
            size2 = os.path.getsize(path)
            self.assertGreater(size2, size1)

    def test_creates_parent_directories(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "a", "b", "report.html")
            generate_training_report(
                epoch_metrics=_make_test_epoch_metrics(),
                best_epoch=1,
                best_curve_data=_make_test_curve_data(),
                save_path=path,
            )
            self.assertTrue(os.path.exists(path))


class TestDatasetConfigHtml(unittest.TestCase):
    def test_recipe_data_locations_are_labelled_by_role(self):
        from gene_finder.training.reporting.html_report import _dataset_config_html

        out = _dataset_config_html(
            {"data": {"detection_cache": "/c/det.npz", "tune_dir": "/g/train", "final_eval_dir": "/g/eval"}}
        )
        self.assertIn("Detection cache (phase 1)", out)
        self.assertIn("Tune genomes", out)
        self.assertIn("Final eval genomes", out)
        self.assertNotIn("Train Dataset", out)

    def test_train_eval_dirs_keep_their_labels(self):
        from gene_finder.training.reporting.html_report import _dataset_config_html

        out = _dataset_config_html({"data": {"train_dir": "/a/train", "eval_dir": "/a/eval"}})
        self.assertIn("Train Dataset", out)
        self.assertIn("Eval Dataset", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
