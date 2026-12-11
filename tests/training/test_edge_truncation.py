"""Edge-truncation augmentation (gene_finder.training.augment.edge_truncation) - exactness vs inference.

A training row whose upstream halo window is cut ``d`` bp before the start codon must score exactly like
``score_orfs_single_pass_streamed`` on a contig that really begins ``d`` bp before that start (the per-layer conv
zero padding + pool mask at a contig 5' edge). Runs on CPU in float64 with a small random cl1-shaped model.
"""

import argparse
import contextlib
import io
import unittest

import numpy as np
import torch

from gene_finder.inference.single_pass import extract_halo_window, score_orfs_single_pass_streamed
from gene_finder.preprocess.sequence_encoder import FORWARD_STRAND, encode_sequence
from gene_finder.training.augment.edge_truncation import (
    EdgeTruncation,
    check_supported,
    edge_cut,
    forward_edge,
    leading_pad,
)
from gene_finder.training.recipes import two_phase

UP, HEAD = 90, 60


def _cl1_like(seed=0, **over):
    """Small random model with the cl1 shape knobs (single-pass up+start, no-norm, ReLU, no-SE)."""
    torch.manual_seed(seed)
    shape = dict(
        tower_dim=32,
        coding_layers=1,
        non_coding_dilations=(1, 4, 16),
        use_se=False,
        pool_heads=4,
        embedding_dim=16,
        classifier_hidden_dim=24,
    )
    shape.update(over)
    return two_phase.build_model(UP, HEAD, 4, torch.device("cpu"), **shape).double()


def _add_conv_bias(model, seed=0):
    """Give every upstream-encoder conv a random bias (the stock _LocalConvBlock is bias-free)."""
    g = torch.Generator().manual_seed(seed)
    for block in model.encoders["up"].net:
        old = block.conv
        new = torch.nn.Conv1d(
            old.in_channels, old.out_channels, old.kernel_size, dilation=old.dilation, padding=old.padding, bias=True
        ).double()
        with torch.no_grad():
            new.weight.copy_(old.weight)
            new.bias.copy_(torch.randn(old.out_channels, dtype=torch.float64, generator=g))
        block.conv = new
    return model


def _set_dropout(model, p):
    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = p


class EdgeTruncationExactnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        genome = "".join(rng.choice(list("ACGT"), 4000))
        cls.gt = np.asarray(encode_sequence(genome, FORWARD_STRAND), dtype=np.uint8)
        cls.OFF = 2000  # the "contig" is genome[OFF:]: it truly begins at OFF

    def _edge_parity(self, m):
        """(max |forward_edge - inference|, max |plain forward - inference| near the edge, same beyond the halo)."""
        H, up = m.halo, m.upstream_bp
        gt, OFF = self.gt, self.OFF
        ds = list(range(0, up + H + 12))  # distance of the start codon from the contig 5' edge (incl. > up+halo)
        contig = torch.from_numpy(gt[OFF:].astype(np.int64))
        orfs = [(d, d + 300) for d in ds]  # contig-local coordinates
        fv = torch.randn(len(ds), 4, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
        # training rows come from the whole genome: real bases beyond the simulated edge, as in the cache
        xu = torch.from_numpy(
            np.stack([extract_halo_window(gt, OFF + d - up, OFF + d, H) for d in ds]).astype(np.int64)
        )
        xs = torch.from_numpy(np.stack([gt[OFF + d : OFF + d + HEAD] for d in ds]).astype(np.int64))
        cut = torch.tensor([max(0, H + up - d) for d in ds])
        with torch.no_grad():
            ref = score_orfs_single_pass_streamed(m, contig, orfs, fv=fv)
            ours = forward_edge(m, xu, xs, fv, cut)
            full = m(x_up=xu, x_start=xs, fv=fv)  # untruncated rows (training without augmentation)
            naive_x = xu.clone()
            naive_x[torch.arange(xu.shape[1])[None] < cut[:, None]] = 0
            naive = m(x_up=naive_x, x_start=xs, fv=fv)  # PAD tokens only - not exact
        near = torch.tensor([d < up + H for d in ds])
        err = (ours - ref).abs().max().item()
        full_err = (full - ref).abs().max(1).values
        naive_near = (naive - ref).abs().max(1).values[near].max().item()
        return err, full_err[near].max().item(), naive_near, full_err[~near].max().item()

    def test_truncated_row_equals_inference_at_contig_edge(self):
        err, full_near, naive_near, full_far = self._edge_parity(_cl1_like().eval())
        self.assertLess(err, 1e-9, f"truncated training row != inference at contig edge (max err {err:.2e})")
        # the test is sensitive: near the edge the untruncated / PAD-only rows differ from inference ...
        self.assertGreater(full_near, 1e-6)
        self.assertGreater(naive_near, 1e-6)
        # ... and once the edge is beyond the halo (cut == 0) the plain forward already matches
        self.assertLess(full_far, 1e-9)

    def test_layernorm_encoder_is_exact(self):
        # LayerNorm is per position: a cut position's nonzero output is re-zeroed before the next block
        m = _cl1_like(encoder_norm="layernorm").eval()
        check_supported(m)
        err, full_near, naive_near, _ = self._edge_parity(m)
        self.assertLess(err, 1e-9, f"layernorm encoder: max err {err:.2e}")
        self.assertGreater(naive_near, 1e-6)

    def test_conv_bias_is_exact(self):
        m = _add_conv_bias(_cl1_like()).eval()
        self.assertTrue(all(b.conv.bias is not None for b in m.encoders["up"].net))
        check_supported(m)
        err, full_near, naive_near, _ = self._edge_parity(m)
        self.assertLess(err, 1e-9, f"conv-bias encoder: max err {err:.2e}")
        self.assertGreater(naive_near, 1e-6)

    def test_real_contig_start_rows_take_the_exact_path(self):
        """A cache row whose candidate sits near a REAL contig start begins with PAD; the augmenter raises its cut
        to the leading-PAD count, so it scores exactly like inference even when it is not drawn for a cut."""
        H, up = 64, UP
        contig_np = self.gt[:3000]  # a contig that really begins at 0
        ds = list(range(0, up + H + 8))
        orfs = [(d, d + 300) for d in ds]
        xu = torch.from_numpy(np.stack([extract_halo_window(contig_np, d - up, d, H) for d in ds]).astype(np.int64))
        xs = torch.from_numpy(np.stack([contig_np[d : d + HEAD] for d in ds]).astype(np.int64))
        fv = torch.randn(len(ds), 4, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
        self.assertEqual(leading_pad(xu).tolist(), [max(0, H + up - d) for d in ds])
        m = _cl1_like().train()
        _set_dropout(m, 0.0)
        aug = EdgeTruncation(m, 1e-12, seed=0)  # p > 0 (augmenter on) but no row is drawn for a random cut
        with torch.no_grad():
            ref = score_orfs_single_pass_streamed(m.eval(), torch.from_numpy(contig_np.astype(np.int64)), orfs, fv=fv)
            plain = m(x_up=xu, x_start=xs, fv=fv)  # plain forward on the PAD-filled window (no cut)
            m.train()
            out = aug(x_up=xu, x_start=xs, fv=fv)
        self.assertGreater((plain - ref).abs().max().item(), 1e-6)
        self.assertLess((out - ref).abs().max().item(), 1e-9)

    def test_edge_cut_distribution(self):
        g = torch.Generator().manual_seed(0)
        cut = edge_cut(20000, UP, 64, 0.25, "cpu", generator=g)
        frac = (cut > 0).float().mean().item()
        self.assertAlmostEqual(frac, 0.25, delta=0.02)  # d=up+halo would give cut 0 but d < up+halo always
        self.assertTrue(bool((cut >= 0).all()) and bool((cut <= UP + 64).all()))
        self.assertTrue(bool((edge_cut(100, UP, 64, 0.0, "cpu") == 0).all()))

    def test_augmenter_train_mode_uses_seeded_cut(self):
        m = _cl1_like().train()
        _set_dropout(m, 0.0)  # deterministic train-mode forward
        B, H = 64, m.halo
        g = torch.Generator().manual_seed(5)
        xu = torch.randint(2, 6, (B, UP + 2 * H), generator=g)
        xs = torch.randint(2, 6, (B, HEAD), generator=g)
        fv = torch.randn(B, 4, dtype=torch.float64, generator=g)
        aug = EdgeTruncation(m, 0.5, seed=7)
        out = aug(x_up=xu, x_start=xs, fv=fv)
        cut = edge_cut(B, UP, H, 0.5, xu.device, torch.Generator().manual_seed(7))
        self.assertTrue(bool((cut > 0).any()))
        torch.testing.assert_close(out, forward_edge(m, xu, xs, fv, cut), rtol=0, atol=1e-12)
        self.assertFalse(torch.allclose(out, m(x_up=xu, x_start=xs, fv=fv)))
        # eval mode: the augmenter is exactly the model
        m.eval()
        torch.testing.assert_close(aug(x_up=xu, x_start=xs, fv=fv), m(x_up=xu, x_start=xs, fv=fv), rtol=0, atol=0)


class EdgeTruncationOffTests(unittest.TestCase):
    def test_edge_p_zero_leaves_forward_identical(self):
        m = _cl1_like().train()  # dropout active: identical outputs need identical RNG consumption
        H = m.halo
        g = torch.Generator().manual_seed(3)
        xu = torch.randint(0, 6, (32, UP + 2 * H), generator=g)
        xs = torch.randint(2, 6, (32, HEAD), generator=g)
        fv = torch.randn(32, 4, dtype=torch.float64, generator=g)
        args = argparse.Namespace(edge_p=0.0, edge_seed=None)
        self.assertIs(two_phase._train_forward(m, args), m)  # the recipe uses the bare model when off
        self.assertIs(two_phase._train_forward(m, argparse.Namespace()), m)  # a Namespace without edge_p too
        torch.manual_seed(11)
        a = m(x_up=xu, x_start=xs, fv=fv)
        torch.manual_seed(11)
        b = EdgeTruncation(m, 0.0)(x_up=xu, x_start=xs, fv=fv)
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_two_phase_cli_default_is_off(self):
        captured = {}

        def fake_train(args, dev):
            captured["args"] = args
            raise SystemExit(0)

        orig = two_phase.train
        two_phase.train = fake_train
        try:
            with self.assertRaises(SystemExit):
                two_phase.main(["--device", "cpu"])
            self.assertEqual(captured["args"].edge_p, 0.0)
            self.assertIsNone(captured["args"].edge_seed)
            with self.assertRaises(SystemExit):
                two_phase.main(["--device", "cpu", "--edge-p", "0.15", "--edge-seed", "3"])
            self.assertEqual(captured["args"].edge_p, 0.15)
            self.assertEqual(captured["args"].edge_seed, 3)
        finally:
            two_phase.train = orig

    def test_cli_refuses_inexact_configs(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):  # argparse error: batchnorm (train-mode batch statistics)
                two_phase.main(["--device", "cpu", "--encoder-norm", "batchnorm", "--edge-p", "0.1"])
            with self.assertRaises(SystemExit):  # argparse error: p out of range
                two_phase.main(["--device", "cpu", "--edge-p", "1.5"])


class EdgeTruncationPreconditionTests(unittest.TestCase):
    def test_cl1_shape_is_supported(self):
        self.assertIsNone(check_supported(_cl1_like()))  # no ValueError

    def test_refuses_batchnorm_encoder(self):
        with self.assertRaises(ValueError):
            EdgeTruncation(_cl1_like(encoder_norm="batchnorm"), 0.15)

    def test_accepts_layernorm_encoder(self):
        self.assertEqual(EdgeTruncation(_cl1_like(encoder_norm="layernorm"), 0.15).p, 0.15)

    def test_cli_accepts_layernorm(self):
        captured = {}

        def fake_train(args, dev):
            captured["args"] = args
            raise SystemExit(0)

        orig = two_phase.train
        two_phase.train = fake_train
        try:
            with self.assertRaises(SystemExit):
                two_phase.main(["--device", "cpu", "--encoder-norm", "layernorm", "--edge-p", "0.1"])
            self.assertEqual(captured["args"].edge_p, 0.1)  # reached train(): not an argparse error
        finally:
            two_phase.train = orig

    def test_refuses_start_only_model(self):
        torch.manual_seed(0)
        from gene_finder.model import GeneModel

        params = two_phase._model_params(UP, HEAD, 4, tower_dim=16, use_se=False)
        m = GeneModel(**{**params, "towers": ("start",)})
        with self.assertRaises(ValueError):
            check_supported(m)

    def test_p_zero_skips_checks(self):
        aug = EdgeTruncation(_cl1_like(encoder_norm="batchnorm"), 0.0)  # off: no exactness requirement
        self.assertEqual(aug.p, 0.0)


if __name__ == "__main__":
    unittest.main()
