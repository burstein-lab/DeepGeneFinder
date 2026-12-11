"""End-to-end parity for the C++ contig-wide single-pass scorer.

Builds a tiny single-pass GeneModel -> two TensorRT engines (encoder + fusion),
then asserts the C++ ``dgf_cpp.SinglePassScorer`` (encode-once-per-contig + on-device
slice/gather + fusion) reproduces the PyTorch reference
``gene_finder.inference.single_pass.score_orfs_single_pass`` within 2e-3 (fp32 engines) - including
contig-boundary ORFs (where the encoder must clip its halo tiles to the contig,
matching ``encode_contig_noncoding``).

Covers up-only and up+start (the shipped shape), with and without the codon-GC features.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest

import numpy as np

from tests.e2e._helpers import (
    build_tiny_checkpoint,
    build_tiny_singlepass_engines,
    has_dgf_cpp,
    has_gpu,
    has_trt,
)

# Geometry fields the C++ SinglePassGeometry consumes (set from the sidecar).
_GEO_KEYS = (
    "halo",
    "tile",
    "step",
    "upstream_bp",
    "downstream_bp",
    "orf_head_bp",
    "orf_tail_bp",
    "tower_dim",
    "n_features",
    "use_up",
    "use_start",
    "use_end",
    "use_downstream",
)


@unittest.skipUnless(has_gpu() and has_trt() and has_dgf_cpp(), "GPU, TensorRT, and dgf_cpp required")
class TestCppSinglePassParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.tmp = cls._tmpdir.name

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    def _run_parity(self, towers, tag, n_features=4):
        import dgf_cpp
        import torch

        from gene_finder.inference.single_pass import (
            encode_contig_noncoding,
            score_orfs_single_pass,
        )
        from gene_finder.model import GeneModel
        from gene_finder.preprocess.codon_features import codon_gc_loglen

        ckpt = os.path.join(self.tmp, f"sp_{tag}.pt")
        build_tiny_checkpoint(ckpt, towers=tuple(towers), n_features=n_features)
        enc, fus, sidecar = build_tiny_singlepass_engines(
            ckpt, os.path.join(self.tmp, f"sp_{tag}"), tile=256, precision="fp32"
        )

        with open(sidecar) as f:
            geo_d = json.load(f)["geometry"]
        nf = geo_d["n_features"]

        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
        model = GeneModel(**ck["config"]["model"]["params"]).eval()
        model.load_state_dict(ck["model_state_dict"])

        torch.manual_seed(7)
        L = 1200
        toks = torch.randint(1, 6, (L,), dtype=torch.long)
        # Interior + several contig-boundary-touching ORFs.
        orfs = [(120, 240), (300, 450), (60, 180), (20, 110), (900, 1150), (33, 99)]
        # Sequence-derived fv (the canonical codon-GC + log-len), so the reference matches BOTH the
        # host-fv path (gpu_features=0) and the on-device fv kernel (gpu_features=1) below. Shape (n, 0)
        # when the model has no features.
        if nf:
            fv = torch.tensor(
                np.stack([codon_gc_loglen(toks[a:b].numpy(), length=b - a) for a, b in orfs]),
                dtype=torch.float32,
            )
        else:
            fv = torch.zeros(len(orfs), 0)

        fu = encode_contig_noncoding(model, model.encoder_up, toks, tile=8192)
        ref_prob = torch.softmax(score_orfs_single_pass(model, fu, toks, orfs, fv), 1)[:, 1].numpy()

        geo = dgf_cpp.SinglePassGeometry()
        for k in _GEO_KEYS:
            setattr(geo, k, int(geo_d[k]))
        starts = np.array([s for s, _ in orfs], dtype=np.int32)
        stops = np.array([e for _, e in orfs], dtype=np.int32)
        tk, fvn = toks.numpy().astype(np.int64), fv.numpy().astype(np.float32)

        # Whole-contig (1 segment) AND a tiny map budget that forces the contig to be processed in many
        # position-sorted segments must give identical scores. gpu_features toggles the host-fv path
        # (0, uses the passed fvn) vs the on-device codon-GC kernel (1, ignores fvn) - both must match.
        for budget, label in ((1 << 30, "1-segment"), (40_000, "multi-segment")):
            for gf in (0, 1) if nf else (0,):
                geo.gpu_features = gf
                scorer = dgf_cpp.SinglePassScorer(enc, fus, geo, 0, budget)
                cpp = scorer.score_contig(tk, starts, stops, fvn)
                self.assertEqual(len(cpp), len(orfs))
                self.assertFalse(np.isnan(cpp).any(), f"C++ NaN scores ({tag}/{label}/gf{gf})")
                max_d = float(np.abs(cpp - ref_prob).max())
                self.assertLess(max_d, 2e-3, f"C++ single-pass [{tag}/{label}/gf{gf}] vs PyTorch max|d|={max_d:.2e}")

    def test_up_only_1tower(self):
        self._run_parity(("up",), "up")

    def test_up_start_2tower(self):
        self._run_parity(("up", "start"), "up_start")

    def test_up_start_no_features(self):
        # n_features=0: no fv input at all
        self._run_parity(("up", "start"), "up_start_nf0", n_features=0)


if __name__ == "__main__":
    unittest.main()
