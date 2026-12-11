"""Tests for GeneModel: the single-pass up + start towers, the concat head and the codon-GC feature path."""

import unittest

import torch

from gene_finder.model import GeneModel

E, T, H = 64, 128, 96


class TestGeneModel(unittest.TestCase):
    def _fwd(self, m, towers, nf, B=3):
        x_up = torch.randint(2, 6, (B, m.upstream_bp + 2 * m.halo)) if "up" in towers else None
        x_start = torch.randint(2, 6, (B, m.orf_head_bp)) if "start" in towers else None
        fv = torch.rand(B, nf) if nf else None
        out = m(x_up=x_up, x_start=x_start, fv=fv)
        self.assertEqual(tuple(out.shape), (B, 2))
        return out

    def test_default_shape(self):
        m = GeneModel().eval()
        self.assertEqual(m.towers, ["up", "start"])
        self.assertGreater(m.halo, 0)
        self._fwd(m, ("up", "start"), 4)

    def test_single_tower(self):
        for towers in (("up",), ("start",)):
            m = GeneModel(towers, E, T, H, 0.0, n_features=4).eval()
            self.assertEqual(m.classifier[1].in_features, T + 32)
            self._fwd(m, towers, 4)

    def test_classifier_width(self):
        m = GeneModel(("up", "start"), E, T, H, 0.0, n_features=4)
        self.assertEqual(m.classifier[1].in_features, T * 2 + 32)

    def test_no_features_path(self):
        m = GeneModel(("up", "start"), E, T, H, 0.0, n_features=0).eval()
        self.assertIsNone(m.feature_proj)
        self._fwd(m, ("up", "start"), 0)

    def test_rejects_unknown_towers_heads_and_per_orf(self):
        with self.assertRaises(ValueError):
            GeneModel(("end", "down"), E, T, H, 0.0)
        with self.assertRaises(ValueError):
            GeneModel(("up", "start"), E, T, H, 0.0, head_type="interaction")
        with self.assertRaises(ValueError):
            GeneModel(("up", "start"), E, T, H, 0.0, single_pass=False)

    def test_up_window_must_include_halo(self):
        m = GeneModel(("up", "start"), E, T, H, 0.0).eval()
        with self.assertRaisesRegex(ValueError, "halo windows"):
            m(x_up=torch.randint(2, 6, (2, m.upstream_bp)), x_start=torch.randint(2, 6, (2, 60)), fv=torch.rand(2, 4))

    def test_deterministic_eval(self):
        m = GeneModel(("up", "start"), E, T, H, 0.0, n_features=4).eval()
        xu, xs = torch.randint(2, 6, (2, m.upstream_bp + 2 * m.halo)), torch.randint(2, 6, (2, 60))
        fv = torch.rand(2, 4)
        with torch.inference_mode():
            a = m(x_up=xu, x_start=xs, fv=fv)
            b = m(x_up=xu, x_start=xs, fv=fv)
        self.assertTrue(torch.allclose(a, b))


if __name__ == "__main__":
    unittest.main()
