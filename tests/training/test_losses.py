"""
Tests for gene_finder.training.losses.focal_loss.

Covers:
- FocalLoss: gamma=0 equivalence, shapes, label smoothing, validation
"""

import unittest

import torch
import torch.nn as nn

from gene_finder.training.losses.focal_loss import FocalLoss

# ---------------------------------------------------------------------------
# FocalLoss
# ---------------------------------------------------------------------------


class TestFocalLoss(unittest.TestCase):
    def test_gamma_zero_matches_cross_entropy(self):
        """With gamma=0, FocalLoss should match CrossEntropyLoss."""
        torch.manual_seed(0)
        inputs = torch.randn(10, 3)
        targets = torch.randint(0, 3, (10,))

        focal = FocalLoss(gamma=0.0, reduction="none")
        ce = nn.CrossEntropyLoss(reduction="none")

        focal_loss = focal(inputs, targets)
        ce_loss = ce(inputs, targets)

        self.assertTrue(torch.allclose(focal_loss, ce_loss, atol=1e-5))

    def test_multiclass_shape(self):
        inputs = torch.randn(8, 4)
        targets = torch.randint(0, 4, (8,))
        loss_fn = FocalLoss(gamma=2.0, reduction="none")
        loss = loss_fn(inputs, targets)
        self.assertEqual(loss.shape, (8,))

    def test_binary_shape(self):
        inputs = torch.randn(8)
        targets = torch.randint(0, 2, (8,)).float()
        loss_fn = FocalLoss(gamma=2.0, reduction="none")
        loss = loss_fn(inputs, targets)
        self.assertEqual(loss.shape, (8,))

    def test_label_smoothing(self):
        torch.manual_seed(0)
        inputs = torch.randn(16, 2)
        targets = torch.randint(0, 2, (16,))
        loss_smooth = FocalLoss(gamma=2.0, label_smoothing=0.1, reduction="none")
        loss_no_smooth = FocalLoss(gamma=2.0, label_smoothing=0.0, reduction="none")
        # With smoothing, losses should differ
        self.assertFalse(torch.allclose(loss_smooth(inputs, targets), loss_no_smooth(inputs, targets)))

    def test_scalar_alpha_supports_two_logit_binary_outputs(self):
        inputs = torch.randn(12, 2)
        targets = torch.randint(0, 2, (12,))
        loss_fn = FocalLoss(alpha=0.25, gamma=2.0, reduction="none")
        loss = loss_fn(inputs, targets)
        self.assertEqual(loss.shape, (12,))
        self.assertTrue(torch.isfinite(loss).all())

    def test_invalid_gamma_raises(self):
        with self.assertRaises(ValueError):
            FocalLoss(gamma=-1.0)

    def test_invalid_label_smoothing_raises(self):
        with self.assertRaises(ValueError):
            FocalLoss(label_smoothing=1.5)

    def test_reduction_mean(self):
        inputs = torch.randn(10, 3)
        targets = torch.randint(0, 3, (10,))
        loss_fn = FocalLoss(gamma=2.0, reduction="mean")
        loss = loss_fn(inputs, targets)
        self.assertEqual(loss.dim(), 0)  # scalar

    def test_reduction_sum(self):
        inputs = torch.randn(10, 3)
        targets = torch.randint(0, 3, (10,))
        loss_fn = FocalLoss(gamma=2.0, reduction="sum")
        loss = loss_fn(inputs, targets)
        self.assertEqual(loss.dim(), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
