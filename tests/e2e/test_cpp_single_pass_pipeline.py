"""End-to-end parity for the C++ single-pass *pipeline* (FASTA -> predictions).

Drives ``dgf_cpp.InferencePipeline`` in single-pass mode (model_path = a
``*.singlepass.json`` sidecar) over a FASTA and asserts every prediction's score
matches a Python single-pass reference that re-scores the exact same
(start, stop, strand) coordinates via ``score_orfs_single_pass``. Exercises the
full backend: ORF finding, (seq, strand) grouping, forward/reverse-complement
token arrays, codon-GC features, encode-once + on-device gather + fusion.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from collections import defaultdict

import numpy as np

from tests.e2e._helpers import (
    build_tiny_checkpoint,
    build_tiny_singlepass_engines,
    has_dgf_cpp,
    has_gpu,
    has_trt,
    make_tiny_fasta,
)


@unittest.skipUnless(has_gpu() and has_trt() and has_dgf_cpp(), "GPU, TensorRT, and dgf_cpp required")
class TestCppSinglePassPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.tmp = cls._tmpdir.name
        cls.ckpt = os.path.join(cls.tmp, "sp_tiny.pt")
        build_tiny_checkpoint(cls.ckpt)
        cls.enc, cls.fus, cls.sidecar = build_tiny_singlepass_engines(
            cls.ckpt, os.path.join(cls.tmp, "sp_tiny"), tile=256, precision="fp32"
        )
        cls.fasta = os.path.join(cls.tmp, "seqs.fasta")
        cls.bodies = make_tiny_fasta(cls.fasta, n_seqs=2, seq_len=6000, seed=0)

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    def test_pipeline_matches_python_single_pass(self):
        import dgf_cpp
        import torch

        from gene_finder.inference.single_pass import (
            encode_contig_noncoding,
            score_orfs_single_pass,
        )
        from gene_finder.model import GeneModel
        from gene_finder.preprocess.codon_features import (
            orf_features,
            precompute_codon_gc,
        )
        from gene_finder.preprocess.sequence_encoder import (
            FORWARD_STRAND,
            REVERSE_STRAND,
            encode_sequence,
        )

        cfg, _ = dgf_cpp.PipelineConfig.from_engine(self.sidecar)
        cfg.min_orf_len = 120
        cfg.max_orf_len = 4096
        cfg.save_all_orfs = True
        cfg.max_score_per_stop_frame = False
        # This test asserts per-ORF score parity over *all* ORFs, so disable the
        # default WIS de-overlap + length-conditional gate, which would
        # otherwise prune the untrained tiny model's predictions to a handful.
        pp = cfg.post_process
        pp.wis_enabled = False
        pp.length_threshold_enabled = False
        cfg.post_process = pp
        pipe = dgf_cpp.InferencePipeline(cfg)
        preds = pipe.predict(self.fasta)
        self.assertGreater(len(preds), 30, "too few single-pass predictions")

        ck = torch.load(self.ckpt, map_location="cpu", weights_only=True)
        model = GeneModel(**ck["config"]["model"]["params"]).eval()
        model.load_state_dict(ck["model_state_dict"])

        groups = defaultdict(list)
        for k, p in enumerate(preds):
            groups[(p.sequence_id, p.strand)].append(k)

        ref = np.zeros(len(preds), np.float32)
        cppv = np.array([p.score for p in preds], np.float32)
        for (sid, strand), ks in groups.items():
            seq = self.bodies[sid]
            fwd = encode_sequence(seq, FORWARD_STRAND)
            rcv = encode_sequence(seq, REVERSE_STRAND)
            L = len(fwd)
            arr = fwd if strand == 1 else rcv
            fwd_t, rev_t = precompute_codon_gc([fwd], [rcv])
            arr_t = torch.from_numpy(arr.astype(np.int64))
            fu = encode_contig_noncoding(model, model.encoder_up, arr_t, tile=8192)
            orfs_se, fv_list = [], []
            for k in ks:
                p = preds[k]
                s, e = (p.start, p.stop) if strand == 1 else (L - p.stop, L - p.start)
                orfs_se.append((s, e))
                fv_list.append(orf_features(0, p.start, p.stop, strand, L, fwd_t, rev_t))
            logits = score_orfs_single_pass(model, fu, arr_t, orfs_se, torch.from_numpy(np.stack(fv_list)))
            prob = torch.softmax(logits, 1)[:, 1].numpy()
            for j, k in enumerate(ks):
                ref[k] = prob[j]

        self.assertFalse(np.isnan(cppv).any(), "C++ produced NaN scores")
        max_d = float(np.abs(cppv - ref).max())
        self.assertLess(max_d, 2e-3, f"C++ single-pass pipeline vs PyTorch max|d|={max_d:.2e}")


if __name__ == "__main__":
    unittest.main()
