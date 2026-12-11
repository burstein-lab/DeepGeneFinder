"""
Unit tests for the GeneModel architecture (up + start towers).

Tests cover:
- Forward pass shapes (batch and single sample)
- Gradient flow
- Checkpoint saving / loading (from_checkpoint, incompatible checkpoints)
- Output sanity, attention pooling with padding
- Model registry functionality
"""

import tempfile
import unittest
from pathlib import Path

import bioenc
import torch
import torch.nn as nn

from gene_finder.model import GeneModel
from gene_finder.utils.model_utils import MODEL_REGISTRY, get_model_class
from tests.helpers import build_test_model


class GeneModelTests(unittest.TestCase):
    """Test the GeneModel architecture (up + start towers)."""

    @classmethod
    def setUpClass(cls):
        cls.vocab_size = bioenc.vocab_size(k=1)
        cls.num_classes = 2
        cls.batch_size = 4
        cls.up_len = 10
        cls.start_len = 30

    def _create_model(self, **kwargs):
        return build_test_model(
            upstream_bp=self.up_len,
            orf_head_bp=self.start_len,
            dropout=0.1,
            seed=None,
            eval_mode=False,
            **kwargs,
        )

    def _create_sample_batch(self, model, batch_size=None):
        """(x_up, x_start): the up window carries the model's halo on both sides."""
        batch_size = batch_size or self.batch_size
        x_up = torch.randint(0, self.vocab_size, (batch_size, self.up_len + 2 * model.halo))
        x_start = torch.randint(0, self.vocab_size, (batch_size, self.start_len))
        return x_up, x_start

    def test_forward_pass_shape(self):
        model = self._create_model()
        model.eval()

        x_up, x_start = self._create_sample_batch(model)

        with torch.no_grad():
            output = model(x_up, x_start)

        self.assertEqual(output.shape, (self.batch_size, self.num_classes))
        self.assertEqual(output.dtype, torch.float32)

    def test_forward_pass_with_single_sample(self):
        model = self._create_model()
        model.eval()

        x_up, x_start = self._create_sample_batch(model, batch_size=1)

        with torch.no_grad():
            output = model(x_up, x_start)

        self.assertEqual(output.shape, (1, self.num_classes))

    def test_gradient_flow(self):
        model = self._create_model()
        model.train()

        x_up, x_start = self._create_sample_batch(model)
        target = torch.randint(0, self.num_classes, (self.batch_size,))

        output = model(x_up, x_start)
        loss = nn.CrossEntropyLoss()(output, target)
        loss.backward()

        has_grad = False
        for name, param in model.named_parameters():
            if param.grad is not None:
                has_grad = True
                self.assertFalse(torch.isnan(param.grad).any(), f"NaN gradient in {name}")
                self.assertFalse(torch.isinf(param.grad).any(), f"Inf gradient in {name}")

        self.assertTrue(has_grad, "No gradients found in model parameters")

    def test_output_range(self):
        model = self._create_model()
        model.eval()

        x_up, x_start = self._create_sample_batch(model)

        with torch.no_grad():
            output = model(x_up, x_start)

        self.assertTrue(torch.isfinite(output).all(), "Model output contains NaN or Inf")
        self.assertTrue((output.abs() < 100).all(), "Model output has unreasonably large values")

    def test_from_checkpoint_standard_format(self):
        """from_checkpoint works with standard training checkpoint format (config.model.params)."""
        model = self._create_model()

        cfg = {
            "model": {
                "name": "GeneModel",
                "params": {
                    "embedding_dim": 32,
                    "tower_dim": 32,
                    "classifier_hidden_dim": 64,
                    "dropout": 0.1,
                    "upstream_bp": self.up_len,
                    "orf_head_bp": self.start_len,
                    "non_coding_kernel": 3,
                    "n_features": 0,
                },
            }
        }
        ckpt = {"config": cfg, "model_state_dict": model.state_dict()}

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            checkpoint_path = f.name

        try:
            torch.save(ckpt, checkpoint_path)
            loaded = GeneModel.from_checkpoint(checkpoint_path, device="cpu")

            self.assertEqual(list(model.state_dict().keys()), list(loaded.state_dict().keys()))

            # Verify loaded model produces same output
            model.eval()
            loaded.eval()
            x_up, x_start = self._create_sample_batch(model)
            with torch.no_grad():
                out_orig = model(x_up, x_start)
                out_loaded = loaded(x_up, x_start)
            self.assertTrue(torch.allclose(out_orig, out_loaded, atol=1e-6))
        finally:
            Path(checkpoint_path).unlink(missing_ok=True)

    def test_from_checkpoint_incompatible_raises(self):
        """from_checkpoint raises RuntimeError when state dict keys don't match."""
        ckpt = {
            "config": {
                "model": {
                    "name": "GeneModel",
                    "params": {
                        "embedding_dim": 32,
                        "tower_dim": 32,
                        "classifier_hidden_dim": 64,
                        "dropout": 0.1,
                        "upstream_bp": self.up_len,
                        "orf_head_bp": self.start_len,
                        "non_coding_kernel": 3,
                        "n_features": 0,
                    },
                }
            },
            "model_state_dict": {"totally_wrong_key": torch.zeros(1)},
        }

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            checkpoint_path = f.name

        try:
            torch.save(ckpt, checkpoint_path)
            with self.assertRaises(RuntimeError):
                GeneModel.from_checkpoint(checkpoint_path, device="cpu")
        finally:
            Path(checkpoint_path).unlink(missing_ok=True)

    def test_attention_pooling_with_padding(self):
        """Leading padding in the up window (a contig edge) gives finite logits."""
        model = self._create_model()
        model.eval()

        # Create batch with explicit padding (token 0)
        batch_size = 2
        x_up = torch.randint(1, self.vocab_size, (batch_size, self.up_len + 2 * model.halo))
        x_up[:, : model.halo + 3] = 0  # padding before the window (a contig edge)

        x_start = torch.randint(1, self.vocab_size, (batch_size, self.start_len))
        with torch.no_grad():
            output = model(x_up, x_start)

        self.assertEqual(output.shape, (batch_size, self.num_classes))
        self.assertTrue(torch.isfinite(output).all(), "Output should be finite with padding")


class ModelRegistryTests(unittest.TestCase):
    """Test the model registry functionality."""

    def test_registry_contains_genemodel(self):
        """GeneModel is the single registered model."""
        self.assertIn("GeneModel", MODEL_REGISTRY)
        self.assertEqual(get_model_class("GeneModel"), GeneModel)

    def test_get_model_class_unknown_raises_error(self):
        """Test get_model_class raises ValueError for unknown models."""
        with self.assertRaises(ValueError) as context:
            get_model_class("NonExistentModel")
        self.assertIn("Unknown model", str(context.exception))
        self.assertIn("NonExistentModel", str(context.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
