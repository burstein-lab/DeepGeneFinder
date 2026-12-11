"""
Tests for individual model components in gene_finder.model.

Covers:
- BoundaryPositionalEncoding: shape, values, max_len check, learnable params
- AttentionPooling: shape, masking, NaN-safe fallback
- ResidualConvBlock: stride, projection, residual, dilation
- Encoders: local non-coding encoder keeps length, coding encoder stride 3
- Weight initialization: Conv, Embedding (padding_idx row zero, others non-zero)
- _adapt_mask: same-length, downscale, upscale
- filter_model_kwargs: accepted and rejected kwargs
"""

import unittest

import torch
import torch.nn as nn

from gene_finder.model import (
    AttentionPooling,
    BoundaryPositionalEncoding,
    CodingRegionEncoder,
    GeneModel,
    LocalNonCodingEncoder,
    ResidualConvBlock,
)
from gene_finder.utils.model_utils import filter_model_kwargs

# ---------------------------------------------------------------------------
# BoundaryPositionalEncoding
# ---------------------------------------------------------------------------


class TestBoundaryPositionalEncoding(unittest.TestCase):
    def test_output_shape_matches_input(self):
        pe = BoundaryPositionalEncoding(max_len=32, dim=16)
        x = torch.randn(2, 20, 16)
        out = pe(x)
        self.assertEqual(out.shape, x.shape)

    def test_adds_nonzero_values(self):
        pe = BoundaryPositionalEncoding(max_len=32, dim=16)
        x = torch.zeros(1, 10, 16)
        out = pe(x)
        # Output should be non-zero since pos_embed is initialized with normal distribution
        self.assertFalse(torch.allclose(out, torch.zeros_like(out)))

    def test_shorter_input_than_max_len(self):
        pe = BoundaryPositionalEncoding(max_len=64, dim=8)
        x = torch.randn(2, 10, 8)
        out = pe(x)
        self.assertEqual(out.shape, (2, 10, 8))

    def test_longer_input_than_max_len_raises(self):
        pe = BoundaryPositionalEncoding(max_len=8, dim=4)
        x = torch.randn(1, 20, 4)  # L=20 > max_len=8
        with self.assertRaises(ValueError) as ctx:
            pe(x)
        self.assertIn("exceeds positional encoding max_len", str(ctx.exception))

    def test_learnable_parameters(self):
        pe = BoundaryPositionalEncoding(max_len=16, dim=8)
        param_names = [name for name, _ in pe.named_parameters()]
        self.assertIn("pos_embed", param_names)
        self.assertTrue(pe.pos_embed.requires_grad)


# ---------------------------------------------------------------------------
# AttentionPooling
# ---------------------------------------------------------------------------


class TestAttentionPooling(unittest.TestCase):
    def test_output_shape(self):
        pool = AttentionPooling(dim=16)
        x = torch.randn(3, 10, 16)
        out = pool(x)
        self.assertEqual(out.shape, (3, 16))

    def test_no_mask_all_positions_attended(self):
        pool = AttentionPooling(dim=8)
        x = torch.randn(2, 5, 8)
        out = pool(x, mask=None)
        self.assertEqual(out.shape, (2, 8))
        self.assertTrue(torch.isfinite(out).all())

    def test_mask_ignores_padded_positions(self):
        pool = AttentionPooling(dim=8)
        torch.manual_seed(0)
        x = torch.randn(2, 6, 8)

        # All valid
        out_full = pool(x, mask=torch.ones(2, 6, dtype=torch.bool))

        # Last 3 positions masked
        mask = torch.ones(2, 6, dtype=torch.bool)
        mask[:, 3:] = False
        out_masked = pool(x, mask=mask)

        # Results should differ because different positions are attended
        self.assertFalse(torch.allclose(out_full, out_masked))

    def test_all_positions_masked_nan_safe(self):
        """All-False mask should produce finite output (NaN-safe fallback)."""
        pool = AttentionPooling(dim=4)
        x = torch.randn(1, 5, 4)
        mask = torch.zeros(1, 5, dtype=torch.bool)
        out = pool(x, mask=mask)
        self.assertEqual(out.shape, (1, 4))
        self.assertTrue(torch.isfinite(out).all())


# ---------------------------------------------------------------------------
# ResidualConvBlock
# ---------------------------------------------------------------------------


class TestResidualConvBlock(unittest.TestCase):
    def test_stride_1_preserves_length(self):
        block = ResidualConvBlock(16, 16, kernel_size=3, stride=1)
        x = torch.randn(2, 16, 20)
        out = block(x)
        self.assertEqual(out.shape[-1], 20)

    def test_stride_3_reduces_length(self):
        block = ResidualConvBlock(16, 16, kernel_size=3, stride=3, use_residual=False)
        x = torch.randn(2, 16, 30)
        out = block(x)
        expected_len = (30 + 3 - 1) // 3  # ceil(30/3) = 10
        self.assertEqual(out.shape[-1], expected_len)

    def test_channel_mismatch_creates_projection(self):
        block = ResidualConvBlock(8, 16, kernel_size=3, stride=1)
        self.assertIsNotNone(block.projection)
        x = torch.randn(1, 8, 10)
        out = block(x)
        self.assertEqual(out.shape[1], 16)

    def test_no_residual_mode(self):
        block = ResidualConvBlock(16, 16, kernel_size=3, stride=1, use_residual=False)
        self.assertIsNone(block.projection)
        x = torch.randn(1, 16, 10)
        out = block(x)
        self.assertTrue(torch.isfinite(out).all())

    def test_dilation_path(self):
        block = ResidualConvBlock(16, 16, kernel_size=3, stride=1, dilation=4)
        x = torch.randn(1, 16, 32)
        out = block(x)
        self.assertEqual(out.shape[-1], 32)
        self.assertTrue(torch.isfinite(out).all())


# ---------------------------------------------------------------------------
# Encoder Integration (NonCoding + Coding)
# ---------------------------------------------------------------------------


class TestEncoders(unittest.TestCase):
    def test_local_non_coding_encoder_preserves_length(self):
        enc = LocalNonCodingEncoder(32, 64, 0.1, kernel_size=3, dilations=(1, 2, 4))
        x = torch.randn(2, 20, 32)  # (B, L, C)
        out = enc(x)
        self.assertEqual(out.shape, (2, 20, 64))

    def test_coding_encoder_stride_3(self):
        enc = CodingRegionEncoder(in_channels=32, out_channels=64, dropout=0.1, num_layers=2)
        x = torch.randn(2, 30, 32)  # (B, L=30, C)
        out = enc(x)
        self.assertEqual(out.shape[0], 2)
        self.assertEqual(out.shape[2], 64)
        # First layer stride=3 reduces length: ceil(30/3) = 10
        self.assertEqual(out.shape[1], 10)


# ---------------------------------------------------------------------------
# Weight Initialization
# ---------------------------------------------------------------------------


class TestWeightInit(unittest.TestCase):
    def test_conv_init_nonzero(self):
        model = GeneModel(
            embedding_dim=16,
            tower_dim=16,
            classifier_hidden_dim=32,
            dropout=0.1,
            upstream_bp=10,
            orf_head_bp=30,
            non_coding_kernel=3,
            encoder_norm="layernorm",
        )
        # Check that at least one Conv1d has non-zero weights
        for m in model.modules():
            if isinstance(m, nn.Conv1d):
                self.assertFalse(torch.all(m.weight == 0), "Conv1d weights should not be all zeros")
                break

    def test_embedding_padding_idx_zero(self):
        model = GeneModel(
            embedding_dim=16,
            tower_dim=16,
            classifier_hidden_dim=32,
            dropout=0.1,
            upstream_bp=10,
            orf_head_bp=30,
            non_coding_kernel=3,
            encoder_norm="layernorm",
        )
        # padding_idx=0 row should be all zeros
        self.assertTrue(torch.all(model.sequence_embedding.weight[0] == 0))

    def test_embedding_non_padding_nonzero(self):
        model = GeneModel(
            embedding_dim=16,
            tower_dim=16,
            classifier_hidden_dim=32,
            dropout=0.1,
            upstream_bp=10,
            orf_head_bp=30,
            non_coding_kernel=3,
            encoder_norm="layernorm",
        )
        # Non-padding rows should be non-zero
        self.assertFalse(torch.all(model.sequence_embedding.weight[1:] == 0))


# ---------------------------------------------------------------------------
# _adapt_mask
# ---------------------------------------------------------------------------


class TestAdaptMask(unittest.TestCase):
    def test_same_length_no_change(self):
        mask = torch.tensor([[True, True, False, False]])
        result = GeneModel._adapt_mask(mask, target_len=4)
        self.assertTrue(torch.equal(result, mask))

    def test_downscale_mask(self):
        mask = torch.ones(1, 10, dtype=torch.bool)
        mask[:, 8:] = False
        result = GeneModel._adapt_mask(mask, target_len=5)
        self.assertEqual(result.shape, (1, 5))
        self.assertEqual(result.dtype, torch.bool)
        # First 4 should be True (8/10 * 5 = 4), last 1 False
        self.assertTrue(result[0, 0].item())

    def test_upscale_mask(self):
        mask = torch.tensor([[True, False]], dtype=torch.bool)
        result = GeneModel._adapt_mask(mask, target_len=4)
        self.assertEqual(result.shape, (1, 4))
        self.assertEqual(result.dtype, torch.bool)


# ---------------------------------------------------------------------------
# filter_model_kwargs
# ---------------------------------------------------------------------------


class TestFilterModelKwargs(unittest.TestCase):
    def test_accepted_kwargs_pass(self):
        filtered = filter_model_kwargs(
            GeneModel,
            {
                "embedding_dim": 32,
                "tower_dim": 32,
                "classifier_hidden_dim": 64,
                "dropout": 0.1,
            },
        )
        self.assertEqual(filtered["embedding_dim"], 32)
        self.assertEqual(filtered["tower_dim"], 32)

    def test_unknown_kwargs_raise(self):
        with self.assertRaises(ValueError):
            filter_model_kwargs(GeneModel, {"embedding_dim": 32, "unknown_param": 999})

    def test_missing_required_param_raises(self):
        """filter_model_kwargs raises when a genuinely required ctor param is missing.

        (GeneModel has no required positional args, so this exercises the
        contract against a class that does.)"""

        class RequiresArg(nn.Module):
            def __init__(self, mandatory, optional=1):
                super().__init__()

        with self.assertRaises(ValueError) as ctx:
            filter_model_kwargs(RequiresArg, {"optional": 2})
        self.assertIn("Missing required parameters", str(ctx.exception))
        self.assertIn("mandatory", str(ctx.exception))

    def test_empty_kwargs_no_required(self):
        """Model with no required params returns empty dict."""

        class NoRequired(nn.Module):
            def __init__(self, x=1):
                super().__init__()

        filtered = filter_model_kwargs(NoRequired, {})
        self.assertEqual(filtered, {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
