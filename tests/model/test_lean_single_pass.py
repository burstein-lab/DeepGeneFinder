"""Tests for the single-pass GeneModel (up + start towers) and codon-GC features."""

import unittest

import numpy as np
import torch

from gene_finder.inference.single_pass import (
    encode_contig_noncoding,
    encode_range,
    extract_halo_window,
    score_orfs_single_pass,
    score_orfs_single_pass_streamed,
)
from gene_finder.model import GeneModel
from gene_finder.preprocess.codon_features import (
    N_FEATURES,
    orf_features,
    precompute_codon_gc,
)


def _model(seed=0, **kw):
    torch.manual_seed(seed)
    params = dict(embedding_dim=32, tower_dim=48, classifier_hidden_dim=64, pool_heads=4)
    params.update(kw)
    return GeneModel(**params).eval()


class TestForward(unittest.TestCase):
    def test_forward_and_attrs(self):
        m = _model(n_features=4)
        self.assertTrue(m.uses_features)
        self.assertEqual(m.towers, ["up", "start"])
        B = 5
        xu = torch.randint(1, 6, (B, m.upstream_bp + 2 * m.halo))
        xs = torch.randint(1, 6, (B, m.orf_head_bp))
        out = m(x_up=xu, x_start=xs, fv=torch.randn(B, 4))
        self.assertEqual(out.shape, (B, 2))


class TestSinglePassEquivalence(unittest.TestCase):
    def test_single_pass_equals_halo_window_forward(self):
        """Slicing the contig map equals the model's forward on the ORF's own halo window (training's input)."""
        m = _model(n_features=0)
        H, up, head = m.halo, m.upstream_bp, m.orf_head_bp
        L = 4000
        contig = np.random.default_rng(1).integers(2, 6, size=L).astype(np.uint8)
        for start, stop in ((1500, 1800), (3800, 3990)):  # upstream windows clear of the contig 5' end
            x_up = torch.as_tensor(extract_halo_window(contig, start - up, start, H), dtype=torch.long)[None]
            x_st = torch.zeros(1, head, dtype=torch.long)
            seg = contig[start : start + head]
            x_st[0, : len(seg)] = torch.as_tensor(seg, dtype=torch.long)
            with torch.inference_mode():
                per_orf = m(x_up, x_st)
                ct = torch.as_tensor(contig, dtype=torch.long)
                fu = encode_contig_noncoding(m, m.encoder_up, ct)
                sp = score_orfs_single_pass(m, fu, ct, [(start, stop)])
            self.assertTrue(torch.allclose(per_orf, sp, atol=1e-4), f"{start}: {per_orf} vs {sp}")


class TestStreamedSinglePassParity(unittest.TestCase):
    """``score_orfs_single_pass_streamed`` (budget-bounded segments) must equal the whole-contig
    ``score_orfs_single_pass`` - the Python analogue of the C++ 1-segment-vs-multi-segment test."""

    def _run(self, n_features):
        m = _model(n_features=n_features)
        L = 5000
        rng = np.random.default_rng(7)
        ct = torch.as_tensor(rng.integers(2, 6, size=L).astype(np.uint8), dtype=torch.long)
        # ORFs scattered across the contig (interior, > halo from edges), unsorted by start.
        orfs = [
            (s, s + ln)
            for s, ln in [(300, 240), (3500, 300), (1200, 180), (2600, 360), (800, 150), (4400, 210), (1900, 270)]
        ]
        fv = None
        if n_features:
            fv = torch.as_tensor(rng.standard_normal((len(orfs), n_features)), dtype=torch.float32)
        with torch.inference_mode():
            fu = encode_contig_noncoding(m, m.encoder_up, ct)
            ref = score_orfs_single_pass(m, fu, ct, orfs, fv)
            # single segment (huge budget) - matches the whole-contig path up to fp32 rounding
            one = score_orfs_single_pass_streamed(m, ct, orfs, fv=fv, map_budget_bytes=1 << 30)
            # many segments (tiny budget forces a fresh encode per few ORFs)
            many = score_orfs_single_pass_streamed(m, ct, orfs, fv=fv, map_budget_bytes=4096, sub_batch=2)
        self.assertEqual(one.shape, ref.shape)
        self.assertTrue(torch.allclose(ref, one, atol=1e-5), f"single-segment mismatch:\n{ref}\n{one}")
        self.assertTrue(torch.allclose(ref, many, atol=1e-4), f"multi-segment mismatch:\n{ref}\n{many}")

    def test_with_features(self):
        self._run(N_FEATURES)

    def test_no_features(self):
        self._run(0)


class TestVectorizedSlicingIsExact(unittest.TestCase):
    """The batched window gather of ``score_orfs_single_pass`` equals a per-ORF loop
    (``_slice_pad`` / ``_tok_slice_pad`` + ``torch.stack``) bit for bit, edges and segment offsets included."""

    @staticmethod
    def _loop_reference(model, fu_c, ct, orfs, fv, off):
        from gene_finder.inference.single_pass import _slice_pad, _tok_slice_pad

        up, head, dev = model.upstream_bp, model.orf_head_bp, ct.device
        pairs = [_slice_pad(fu_c, a - up - off, a - off, fu_c.shape[1], dev) for a, _ in orfs]
        fu, mu = torch.stack([p[0] for p in pairs]), torch.stack([p[1] for p in pairs])
        xs = torch.stack([_tok_slice_pad(ct, a, a + head, head, dev) for a, _ in orfs])
        fs = model.encoder_start(model.sequence_embedding(xs))
        ms = model._adapt_mask(xs != 0, fs.shape[1])
        return model._pool_towers(fu, fs, mu, ms, fv)

    def test_up_start(self):
        m = _model(seed=1, embedding_dim=16, tower_dim=16, classifier_hidden_dim=16, n_features=N_FEATURES)
        L = 3000
        ct = torch.as_tensor(np.random.default_rng(3).integers(2, 6, size=L), dtype=torch.long)
        # contig-edge ORFs (upstream / head windows run off the ends) + interior ones
        orfs = [(0, 90), (12, 300), (60, 1500), (1400, 1700), (2700, 2997), (2900, 3000), (2950, 3000)]
        fv = torch.randn(len(orfs), N_FEATURES)
        with torch.inference_mode():
            for off, lo, hi in ((0, 0, L), (500, 500, 2800)):  # whole-contig map, and a segment map at an offset
                fu = encode_range(m, m.encoder_up, ct, lo, hi)
                new = score_orfs_single_pass(m, fu, ct, orfs, fv, feat_offset=off)
                ref = self._loop_reference(m, fu, ct, orfs, fv, off)
                self.assertTrue(torch.equal(new, ref), f"offset {off}:\n{new}\n{ref}")


class TestCodonFeatures(unittest.TestCase):
    def test_shape_and_range(self):
        rng = np.random.default_rng(2)
        fwd = [rng.integers(2, 6, size=3000).astype(np.uint8)]
        rev = [fwd[0][::-1].copy()]
        gfw, grv = precompute_codon_gc(fwd, rev)
        fv = orf_features(0, 300, 900, 1, 3000, gfw, grv)
        self.assertEqual(fv.shape, (N_FEATURES,))
        self.assertTrue((fv[:3] >= 0).all() and (fv[:3] <= 1).all())  # GC fractions in [0,1]
        self.assertAlmostEqual(fv[3], np.log(600), places=4)  # log-length


if __name__ == "__main__":
    unittest.main()
