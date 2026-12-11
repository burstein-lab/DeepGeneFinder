"""
Tests for gene_finder.training.reporting.metrics - classification and comprehensive metrics.

Covers:
- compute_comprehensive_metrics: perfect AUC, random AUC, single-class edge, optimal threshold, curve data
"""

import unittest

import torch

from gene_finder.training.reporting.metrics import (
    compute_comprehensive_metrics,
)


class TestComputeComprehensiveMetrics(unittest.TestCase):
    def test_perfect_separation_auc_1(self):
        # Perfectly separable: positive class has prob 1.0, negative has 0.0
        probs = torch.tensor([0.0, 0.0, 1.0, 1.0])
        labels = torch.tensor([0, 0, 1, 1])
        m = compute_comprehensive_metrics(probs, labels)
        self.assertAlmostEqual(m["roc_auc"], 1.0)

    def test_random_predictions_auc_near_half(self):
        torch.manual_seed(0)
        n = 1000
        probs = torch.rand(n)
        labels = torch.randint(0, 2, (n,))
        m = compute_comprehensive_metrics(probs, labels)
        self.assertGreater(m["roc_auc"], 0.3)
        self.assertLess(m["roc_auc"], 0.7)

    def test_single_class_returns_zero_auc(self):
        probs = torch.tensor([0.1, 0.5, 0.9])
        labels = torch.tensor([0, 0, 0])
        m = compute_comprehensive_metrics(probs, labels)
        self.assertAlmostEqual(m["roc_auc"], 0.0)
        self.assertAlmostEqual(m["pr_auc"], 0.0)

    def test_optimal_threshold_maximizes_f1(self):
        # Construct data where optimal threshold is clearly not 0.5
        probs = torch.tensor([0.1, 0.2, 0.3, 0.8, 0.9])
        labels = torch.tensor([0, 0, 0, 1, 1])
        m = compute_comprehensive_metrics(probs, labels, return_optimal_threshold=True)
        self.assertIn("optimal_threshold", m)
        self.assertGreater(m["f1_optimal"], 0.5)

    def test_return_curve_data_keys(self):
        probs = torch.tensor([0.1, 0.4, 0.6, 0.9])
        labels = torch.tensor([0, 0, 1, 1])
        m = compute_comprehensive_metrics(probs, labels, return_curve_data=True)
        self.assertIn("curve_data", m)
        cd = m["curve_data"]
        self.assertIn("fpr", cd)
        self.assertIn("tpr", cd)
        self.assertIn("precision", cd)
        self.assertIn("recall", cd)

    def test_return_optimal_threshold_flag(self):
        probs = torch.tensor([0.1, 0.9])
        labels = torch.tensor([0, 1])
        m_with = compute_comprehensive_metrics(probs, labels, return_optimal_threshold=True)
        m_without = compute_comprehensive_metrics(probs, labels, return_optimal_threshold=False)
        self.assertIn("optimal_threshold", m_with)
        self.assertNotIn("optimal_threshold", m_without)


if __name__ == "__main__":
    unittest.main(verbosity=2)
