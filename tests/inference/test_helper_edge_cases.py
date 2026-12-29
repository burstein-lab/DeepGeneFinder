"""Edge cases of the inference / preprocess helpers, one test each."""

import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np
import torch


class TestConfigValidation(unittest.TestCase):
    def test_bad_bins_fail_at_construction(self):
        from gene_finder.inference.inference_config import InferenceConfig

        for bins in ([(300, 0.5), (200, 0.4), (None, 0.3)], [(None, 0.5), (300, 0.4)], [(300,)]):
            with self.subTest(bins=bins), self.assertRaises(ValueError):
                InferenceConfig(length_threshold_bins=bins)
        with self.assertRaises(ValueError):
            InferenceConfig(length_threshold_bins_gbm=[(300, 0.5), (100, 0.4)])
        InferenceConfig(length_threshold_bins=[[300, 0.5], [600, 0.4]])  # JSON lists are pairs too

    def test_predict_length_bins_from_the_config_are_checked(self):
        """The bins are a config key now; a bad one is still a one-line error, before anything is scored."""
        import json
        import os
        import tempfile

        from gene_finder.inference import run

        with tempfile.TemporaryDirectory() as tmp:
            cfg = os.path.join(tmp, "c.json")
            with open(cfg, "w") as f:
                json.dump({"length_threshold_bins": [[300, 0.5], [100, 0.4]]}, f)
            fasta = os.path.join(tmp, "g.fa")
            with open(fasta, "w") as f:
                f.write(">c\n" + "ATG" * 60 + "\n")
            with self.assertRaises(SystemExit) as cm:
                run.main([fasta, "--ckpt", "/m.pt", "--device", "cpu", "-c", cfg, "-o", tmp])
        self.assertIn("strictly increasing", str(cm.exception.code))

    def test_predict_length_bins_bad_json_is_usage_error(self):
        from gene_finder.inference import run

        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
            run.main(["x.fasta", "--ckpt", "/m.pt", "--length-bins", "[[300, 0.5], oops"])
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("--length-bins", err.getvalue())

    def test_predict_fasta_extensions(self):
        from gene_finder.inference.run import FASTA_EXTENSIONS

        for ext in (".fas", ".fsa", ".seq", ".fsa.gz", ".fasta", ".fna.gz"):
            self.assertIn(ext, FASTA_EXTENSIONS)


class TestModelFeatures(unittest.TestCase):
    def test_missing_fv_is_a_clear_error(self):
        from gene_finder.model import GeneModel

        m = GeneModel(towers=("up", "start"), single_pass=True, embedding_dim=8, tower_dim=8, n_features=4)
        with self.assertRaisesRegex(ValueError, "n_features=4"):
            m._head({"up": torch.zeros(1, 8), "start": torch.zeros(1, 8)}, fv=None)


class TestOrfFinderArgs(unittest.TestCase):
    def test_empty_codon_set_is_an_error(self):
        from gene_finder.preprocess.find_orf_cpu import ORFFinder

        with self.assertRaisesRegex(ValueError, "start_codons is empty"):
            ORFFinder(start_codons=[])
        ORFFinder(start_codons=None)  # the defaults

    def test_uint8_array_input(self):
        from gene_finder.preprocess.find_orf_cpu import ORFFinder

        seq = "ATG" + "GCT" * 40 + "TAA"
        f = ORFFinder(min_len=90)
        a = f._validate_and_convert_seq(seq)
        np.testing.assert_array_equal(f._validate_and_convert_seq(np.frombuffer(seq.encode(), np.uint8)), a)


class TestIdentifyTableCli(unittest.TestCase):
    def test_bad_inputs_are_usage_errors(self):
        from gene_finder.codon_table.cli import main

        for argv in (["/nonexistent.fasta"], ["x.fasta", "--long-threshold", "0"]):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    main(argv)
                self.assertEqual(cm.exception.code, 2)


class TestPipelineConfigIsolation(unittest.TestCase):
    def test_caller_config_not_mutated(self):
        from gene_finder.inference.inference_config import InferenceConfig
        from gene_finder.inference.pipeline import GenePredictionPipeline
        from gene_finder.model import GeneModel

        cfg = InferenceConfig(device="cpu", precision="fp32")
        before = repr(cfg)
        m = GeneModel(towers=("up", "start"), embedding_dim=8, tower_dim=8)
        pipe = GenePredictionPipeline(cfg=cfg, model=m, max_score_per_stop_frame=False)
        self.assertIsNot(pipe.cfg, cfg)
        self.assertFalse(pipe.cfg.max_score_per_stop_frame)
        self.assertEqual(repr(cfg), before)


class TestRerankerGrouping(unittest.TestCase):
    def test_argsort_grouping_equals_mask_grouping(self):
        from gene_finder.inference.pipeline import GenePredictionPipeline

        calls = []

        class _RK:
            def rescore(self, coords, cl1, seq, device, table=11):
                calls.append((seq, coords.copy(), cl1.copy()))
                return cl1 * 0.5

        class _Out:
            pass

        rng = np.random.default_rng(0)
        n = 60
        seqids = rng.integers(0, 4, n)
        starts = np.arange(n) * 300
        out = _Out()
        out.positions = np.stack([starts, starts + 90], 1)
        out.sequence_ids, out.strands = seqids, np.where(rng.random(n) < 0.5, 1, -1)
        p = rng.random(n).astype(np.float32)
        out.probabilities = torch.from_numpy(np.stack([1 - p, p], 1))
        out.logits = torch.zeros(n, 2)
        pipe = GenePredictionPipeline.__new__(GenePredictionPipeline)
        pipe.reranker, pipe.device = _RK(), "cpu"
        pipe.cfg = type("C", (), {"auto_gbm": False, "auto_gbm_min_len": 0, "genetic_code": 11})()
        pipe.predicted_genetic_code = 11
        seqs = ["S%d" % i for i in range(4)]
        with patch.object(GenePredictionPipeline, "_assert_one_row_per_stop"):
            res = pipe._apply_reranker(out, seqs)
        for sid in range(4):  # each contig's call holds exactly the rows a per-contig boolean mask selects, in order
            m = seqids == sid
            got = [c for c in calls if c[0] == seqs[sid]]
            self.assertEqual(len(got), 1)
            np.testing.assert_array_equal(got[0][1][:, 0], out.positions[m, 0])
            np.testing.assert_array_equal(got[0][2], p[m])
        q = torch.sigmoid(res.logits[:, 1]).numpy()
        np.testing.assert_allclose(q, p * 0.5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
