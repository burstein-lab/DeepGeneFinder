"""The re-ranker's coding window and its sidecar records.

The coding feature reads [start, stop-3) on the ORF's own strand (a reverse ORF on the reverse complement), so a
gene and its reverse complement score identically. A thresholds file with GBM bins but no ``gbm_tuning`` record has
no contig rule to check (``load_gbm_tuning_rule`` gives None) and its re-ranker runs like any other.
"""

import json
import os
import pickle
import tempfile
import unittest

import numpy as np
import torch

from gene_finder.evaluation import genome_eval as G
from gene_finder.evaluation import protocol as P
from gene_finder.inference import checkpoint_loader
from gene_finder.inference import reranker as R
from gene_finder.inference import thresholds_sidecar as TS
from gene_finder.preprocess import coding_potential as CP
from gene_finder.preprocess.fasta import revcomp


class _CodingFeatureGBM:
    """Picklable stand-in for the sklearn GBM: P(gene) = the coding feature (column 1), squashed."""

    def predict_proba(self, X):
        p = 1.0 / (1.0 + np.exp(-np.asarray(X, np.float64)[:, 1]))
        return np.column_stack([1 - p, p])


def _reference(logratio, seq, cands):
    """Scalar reference of the coding window: [start, stop-3) on the ORF's own strand (reverse ORFs over
    [n-stop, n-start-3) of the reverse complement)."""
    n = len(seq)
    lr = logratio.numpy().astype(np.float64)
    out = []
    for a, b, s in cands:
        t = seq if s == 1 else revcomp(seq)
        lo, hi = (a, b - 3) if s == 1 else (n - b, n - a - 3)
        vals = []
        for p in range(lo, hi - 5, 3):
            h = t[p : p + 6]
            if len(h) == 6 and set(h) <= set("ACGT"):
                vals.append(lr[int("".join(str("ACGT".index(c)) for c in h), 4)])
        out.append(np.mean(vals) if vals else 0.0)
    return np.asarray(out)


class CodingWindowTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.seq = "".join(rng.choice(list("ACGT"), 20_000))
        starts = rng.integers(0, 17_000, 200)
        lens = 3 * rng.integers(30, 900, 200)
        keep = starts + lens <= len(self.seq)
        self.cands = np.column_stack([starts, starts + lens, rng.choice([1, -1], 200)])[keep].astype(np.int64)
        self.dev = torch.device("cpu")

    def test_window_matches_the_scalar_reference(self):
        lr = torch.from_numpy(np.random.default_rng(1).normal(size=CP.VOCAB).astype(np.float32))
        got = CP.score_candidates(lr, self.seq, self.cands, self.dev)
        np.testing.assert_allclose(got, _reference(lr, self.seq, self.cands), rtol=0, atol=1e-5)
        self.assertTrue((self.cands[:, 2] == -1).any())


class RerankerSidecarTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.thr = {i: 0.5 for i in range(len(TS.LEN_EDGES) - 1)}

    def tearDown(self):
        import shutil

        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_gbm_bins_without_a_record_have_no_rule(self):
        thr = os.path.join(self.tmp, "m.thresholds.json")
        bins = TS.thr_to_length_bins(self.thr)
        with open(thr, "w") as fh:
            json.dump({"len_edges": TS.LEN_EDGES, "length_threshold_bins": bins, "length_threshold_bins_gbm": bins}, fh)
        self.assertIsNone(TS.load_gbm_tuning_rule(thr))
        self.assertTrue(TS.has_gbm_bins(thr))
        plain = os.path.join(self.tmp, "x.thresholds.json")
        TS.save_length_thresholds(plain, self.thr)  # no GBM bins at all: no rule
        self.assertIsNone(TS.load_gbm_tuning_rule(plain))

    def test_save_load_rescore(self):
        rng = np.random.default_rng(3)
        seq = "".join(rng.choice(list("ACGT"), 12_000))
        from gene_finder.preprocess.candidate_windows import genome_candidates

        full, *_ = genome_candidates(seq, 90)
        coords = np.asarray(full, np.int64)[:300]
        cl1 = np.full(len(coords), 0.5, np.float32)
        dev = torch.device("cpu")
        rk = R.Reranker(_CodingFeatureGBM())
        want = R.assemble_features(coords, cl1, seq, dev)
        np.testing.assert_array_equal(
            rk.rescore(coords, cl1, seq, dev), rk.gbm.predict_proba(want)[:, 1].astype(np.float32)
        )
        p = os.path.join(self.tmp, "s.reranker.pkl")
        rk.save_binary = lambda path: None  # the stand-in has no trees to export
        rk.save(p)
        with open(p, "rb") as fh:
            self.assertEqual(set(pickle.load(fh)), {"gbm", "feat_names"})
        np.testing.assert_array_equal(
            R.Reranker.load(p).rescore(coords, cl1, seq, dev), rk.rescore(coords, cl1, seq, dev)
        )
        self.assertTrue((coords[:, 2] == -1).any())


class TuneRerankerOverlapTests(unittest.TestCase):
    def test_gbm_tuning_records_the_training_overlap(self):
        """tune-reranker's GBM / tune genomes (the last 82 of the dir) vs the network's first --n-train-genomes."""
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            for i in range(100):
                open(os.path.join(tmp, f"g{i:03d}.fasta"), "w").close()
            saved = {}

            class _RK:
                def save(self, path):
                    pass

            def save_thr(path, thr, **kw):
                saved.update(kw)

            with (
                mock.patch.object(checkpoint_loader, "load_model", return_value=None),
                mock.patch.object(P, "build_pipeline", return_value=None),
                mock.patch.object(R, "train_gbm", return_value=_RK()),
                mock.patch.object(R, "_dual_survivors", return_value=([], [], [], set())),
                mock.patch.object(G, "tune_length_cond", return_value={}),
                mock.patch.object(TS, "save_length_thresholds", side_effect=save_thr),
            ):
                R.main(["--ckpt", os.path.join(tmp, "m.pt"), "--tune-dir", tmp, "--device", "cpu"])
                self.assertEqual(
                    saved["gbm_tuning"]["overlaps_training"], dict(n_train_genomes=668, n_gbm=50, n_tune=32)
                )
                R.main(["--ckpt", os.path.join(tmp, "m.pt"), "--tune-dir", tmp, "--n-train-genomes", "40"])
                # genomes 0..39 trained: GBM = 18..67 (22 trained), tune = 68..99 (none)
                self.assertEqual(saved["gbm_tuning"]["overlaps_training"], dict(n_train_genomes=40, n_gbm=22, n_tune=0))


if __name__ == "__main__":
    unittest.main()
