import copy
import itertools
import unittest
from collections import OrderedDict

import torch
import torch.nn as nn

from gene_finder.inference.export import fuse_bn


def _set_random_running_stats(bn: nn.modules.batchnorm._BatchNorm, seed=123):
    """Give BN non-trivial running stats and affine for a meaningful fuse."""
    g = torch.Generator().manual_seed(seed)
    c = bn.num_features
    # running stats buffers
    with torch.no_grad():
        bn.running_mean.copy_(torch.randn(c, generator=g))
        # ensure strictly positive variance
        bn.running_var.copy_(torch.rand(c, generator=g) * 1.5 + 0.2)
        if getattr(bn, "affine", True):
            if bn.weight is not None:
                bn.weight.copy_(torch.randn(c, generator=g))
            if bn.bias is not None:
                bn.bias.copy_(torch.randn(c, generator=g))


def _make_conv_bn(dim: int, cin: int, cout: int, bias: bool, affine: bool):
    """Return (conv, bn) for given dimensionality with padding=1 to keep shapes."""
    if dim == 1:
        conv = nn.Conv1d(cin, cout, kernel_size=3, padding=1, bias=bias)
        bn = nn.BatchNorm1d(cout, affine=affine, track_running_stats=True)
    elif dim == 2:
        conv = nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=bias)
        bn = nn.BatchNorm2d(cout, affine=affine, track_running_stats=True)
    elif dim == 3:
        conv = nn.Conv3d(cin, cout, kernel_size=3, padding=1, bias=bias)
        bn = nn.BatchNorm3d(cout, affine=affine, track_running_stats=True)
    else:
        raise ValueError("dim must be 1, 2, or 3")
    return conv, bn


def _rand_input(dim: int, cin: int, seed=0):
    g = torch.Generator().manual_seed(seed)
    if dim == 1:
        return torch.randn(2, cin, 16, generator=g)
    elif dim == 2:
        return torch.randn(2, cin, 8, 8, generator=g)
    elif dim == 3:
        return torch.randn(1, cin, 6, 6, 6, generator=g)


class FuseConvBnCoreTests(unittest.TestCase):
    def test_fuse_matches_original_for_various_dims_bias_affine(self):
        torch.manual_seed(0)
        cases = list(itertools.product([1, 2, 3], [False, True], [False, True]))  # (dim, conv_bias, bn_affine)
        for dim, conv_bias, bn_affine in cases:
            with self.subTest(dim=dim, conv_bias=conv_bias, bn_affine=bn_affine):
                cin, cout = 4, 5
                conv, bn = _make_conv_bn(dim, cin, cout, bias=conv_bias, affine=bn_affine)
                _set_random_running_stats(bn, seed=dim * 11 + (1 if conv_bias else 0) + (2 if bn_affine else 0))
                seq = nn.Sequential(OrderedDict([("conv", conv), ("bn", bn)]))
                seq.eval()

                x = _rand_input(dim, cin)
                with torch.no_grad():
                    y_ref = seq(x)

                fused = fuse_bn.fuse_bn_sequential(seq)
                # BN layer should be removed
                self.assertEqual(len(fused), 1)
                self.assertIsInstance(fused[0], fuse_bn.CONV_TYPES)

                fused.eval()
                with torch.no_grad():
                    y_fused = fused(x)

                # numeric equivalence (tight tolerance)
                self.assertTrue(torch.allclose(y_fused, y_ref, rtol=1e-5, atol=1e-6))

                # bias should exist after fusion even if original conv.bias was None
                self.assertIsNotNone(fused[0].bias)

    def test_fuse_bn_sequential_preserves_names(self):
        conv, bn = _make_conv_bn(2, 3, 7, bias=False, affine=True)
        seq = nn.Sequential(OrderedDict([("first", conv), ("norm", bn), ("relu", nn.ReLU())]))
        fused = fuse_bn.fuse_bn_sequential(seq)
        # 'norm' should be dropped; the order and other names preserved
        self.assertListEqual(list(fused._modules.keys()), ["first", "relu"])

    def test_does_not_fuse_when_channel_mismatch(self):
        # BN num_features != conv.out_channels -> keep BN
        conv = nn.Conv2d(3, 6, 3, padding=1, bias=False)
        bn = nn.BatchNorm2d(5)  # mismatch!
        seq = nn.Sequential(conv, bn)
        fused = fuse_bn.fuse_bn_sequential(seq)
        # Nothing fused: still 2 modules, BN intact
        self.assertEqual(len(fused), 2)
        self.assertIsInstance(fused[0], nn.Conv2d)
        self.assertIsInstance(fused[1], nn.BatchNorm2d)

    def test_bn_without_running_stats_is_not_fused_in_sequential(self):
        # track_running_stats=False -> running_mean/var are None; should NOT fuse (and not raise)
        conv = nn.Conv2d(3, 4, 3, padding=1, bias=False)
        bn = nn.BatchNorm2d(4, track_running_stats=False)
        seq = nn.Sequential(conv, bn)
        fused = fuse_bn.fuse_bn_sequential(seq)
        self.assertEqual(len(fused), 2)  # BN kept

    def test_private_fuse_raises_without_stats(self):
        conv = nn.Conv2d(3, 4, 3, padding=1, bias=False)
        bn = nn.BatchNorm2d(4, track_running_stats=False)
        with self.assertRaises(ValueError):
            fuse_bn._fuse_conv_bn_(conv, bn)


class FuseConvBnRecursiveTests(unittest.TestCase):
    def test_recursive_fuse_in_nested_sequentials(self):
        class Toy(nn.Module):
            def __init__(self):
                super().__init__()
                # outer block with conv+bn+relu and an inner tail sequential
                conv1 = nn.Conv2d(3, 8, 3, padding=1, bias=False)
                bn1 = nn.BatchNorm2d(8)
                _set_random_running_stats(bn1, seed=10)

                conv2 = nn.Conv2d(8, 8, 3, padding=1, bias=True)
                bn2 = nn.BatchNorm2d(8, affine=False)  # affine=False path
                _set_random_running_stats(bn2, seed=20)

                self.block = nn.Sequential(
                    OrderedDict(
                        [
                            ("conv1", conv1),
                            ("bn1", bn1),
                            ("relu", nn.ReLU()),
                            (
                                "tail",
                                nn.Sequential(
                                    OrderedDict(
                                        [
                                            ("conv2", conv2),
                                            ("bn2", bn2),
                                            ("relu2", nn.ReLU()),
                                        ]
                                    )
                                ),
                            ),
                        ]
                    )
                )
                # make head output 8 channels to match block so we can add
                self.head = nn.Conv2d(3, 8, 1)

            def forward(self, x):
                x1 = self.block(x)
                x2 = self.head(x)
                return x1 + x2

        torch.manual_seed(42)
        model = Toy().eval()
        x = torch.randn(2, 3, 16, 16)
        with torch.no_grad():
            y_ref = model(x)

        fused_model = copy.deepcopy(model)
        fused_model = fuse_bn.fuse_bn_recursively(fused_model).eval()

        # Check that BN modules inside sequentials are gone
        self.assertTrue(all(not isinstance(mod, fuse_bn.BN_BASE) for mod in fused_model.block.modules()))
        # Still a Sequential with 'conv1', 'relu', 'tail', and inside 'tail' no BN
        self.assertIn("block", dict(fused_model.named_children()))
        self.assertIn("tail", dict(fused_model.block.named_children()))
        self.assertTrue(all(not isinstance(mod, fuse_bn.BN_BASE) for mod in fused_model.block.tail.modules()))

        # Outputs match
        with torch.no_grad():
            y_fused = fused_model(x)
        self.assertTrue(torch.allclose(y_fused, y_ref, rtol=1e-5, atol=1e-6))

    def test_non_sequential_input_is_returned_as_is(self):
        # fuse_bn_sequential should no-op on non-Sequential
        linear = nn.Linear(4, 4)
        out = fuse_bn.fuse_bn_sequential(linear)
        self.assertIs(out, linear)


if __name__ == "__main__":
    unittest.main(verbosity=2)
