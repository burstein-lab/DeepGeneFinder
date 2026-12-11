"""Regression coverage for the genome-level benchmark (`gene_finder.evaluation.genome_eval`).

Pins behavior directly:

* the shared exact-match metric (`evaluation.metrics`),
* the pure logic (`metrics.len_bin`, `tune_length_cond`),
* the keep-one-per-(strand, biological-stop) reduction in `score_contig` (tiny model, fp32/CPU),
* an end-to-end F1 smoke on real genomes (runs only with DGF_REALDATA=1; needs the default checkpoint + genomes) -
  guards against pipeline regressions / score collapse without an exact F1 pin.
"""

import os
import unittest

import numpy as np
import torch

from gene_finder.evaluation import genome_eval as G
from gene_finder.evaluation import protocol as P
from gene_finder.evaluation.metrics import len_bin, prf, prf_from_counts, tp_fp_fn
from gene_finder.inference import thresholds_sidecar as TS
from gene_finder.inference.checkpoint_loader import load_model
from gene_finder.preprocess.candidate_windows import MIN_CONTIG
from gene_finder.utils import default_paths
from tests.helpers import tiny_up_start_model


class TestMetric(unittest.TestCase):
    def test_prf_from_counts(self):
        self.assertEqual(prf_from_counts(0, 0, 0), (0.0, 0.0, 0.0))
        p, r, f = prf_from_counts(2, 1, 1)
        self.assertAlmostEqual(p, 2 / 3)
        self.assertAlmostEqual(r, 2 / 3)
        self.assertAlmostEqual(f, 2 / 3)

    def test_prf_and_counts_from_sets(self):
        pred, gt = {(1, 2, 1), (3, 4, 1)}, {(1, 2, 1)}
        self.assertEqual(tp_fp_fn(pred, gt), (1, 1, 0))
        p, r, f = prf(pred, gt)
        self.assertAlmostEqual(p, 0.5)
        self.assertAlmostEqual(r, 1.0)
        self.assertAlmostEqual(f, 2 / 3)

    def test_perfect_and_empty(self):
        self.assertEqual(prf({(1, 2, 1)}, {(1, 2, 1)}), (1.0, 1.0, 1.0))
        self.assertEqual(prf(set(), set()), (0.0, 0.0, 0.0))


class TestBenchmarkLogic(unittest.TestCase):
    def test_len_bin(self):
        # LEN_EDGES = [0, 150, 240, 360, 600, 1e9]
        self.assertEqual(len_bin(100), 0)
        self.assertEqual(len_bin(150), 1)
        self.assertEqual(len_bin(599), 3)
        self.assertEqual(len_bin(600), 4)
        self.assertEqual(len_bin(10**8), 4)

    def test_tune_length_cond_separates_tp_from_fp(self):
        # bin 0 (len < 150): one true positive @0.9, one false positive @0.3.
        # The tuned threshold must sit in (0.3, 0.9] so it keeps the TP and drops the FP.
        survivors = [
            (0, 10, 100, 1, 90, 0.9),  # in GT
            (0, 200, 290, 1, 90, 0.3),  # not in GT
        ]
        gt = {(0, 10, 100, 1)}
        thr = G.tune_length_cond(survivors, gt)
        self.assertGreater(thr[0], 0.3)
        self.assertLessEqual(thr[0], 0.9)

    def test_tune_length_cond_counts_fixed_calls(self):
        # Fixed calls (contigs gated by another bin set) count in the bin's F1 at every threshold, so they change
        # the optimum. Survivors: a confident TP, a weak TP and two weak FPs; four more GT genes are only found as
        # fixed calls. Ignoring them, the low threshold wins (F1 0.40 vs 0.29); counting them, the high one
        # does (0.91 vs 0.86).
        survivors = [
            (0, 0, 90, 1, 90, 0.9),
            (0, 100, 190, 1, 90, 0.3),
            (0, 200, 290, 1, 90, 0.32),
            (0, 300, 390, 1, 90, 0.32),
        ]
        extra = {(0, 1000 + 100 * i, 1090 + 100 * i, 1) for i in range(4)}
        gt = {(0, 0, 90, 1), (0, 100, 190, 1)} | extra
        self.assertLessEqual(G.tune_length_cond(survivors, gt)[0], 0.3)
        self.assertGreater(G.tune_length_cond(survivors, gt, fixed=extra)[0], 0.32)

    def test_tune_length_cond_empty_bin_uses_fallback(self):
        # Only bin 0 has survivors. Without a fallback the other bins' F1 is flat in the threshold and the
        # search returns the grid floor; with one (the plain bins, when tuning the GBM bins) they keep it.
        survivors = [(0, 10, 100, 1, 90, 0.9), (0, 200, 290, 1, 90, 0.3)]
        gt = {(0, 10, 100, 1), (0, 1000, 1999, 1)}
        floor = G.tune_length_cond(survivors, gt)
        self.assertAlmostEqual(floor[4], 0.05)
        plain = {i: 0.4 + 0.1 * i for i in range(len(TS.LEN_EDGES) - 1)}
        thr = G.tune_length_cond(survivors, gt, fallback=plain)
        self.assertEqual(thr[0], floor[0])  # a bin with survivors is still tuned
        for bi in range(1, len(TS.LEN_EDGES) - 1):
            self.assertEqual(thr[bi], plain[bi])


class TestGbmTuningRule(unittest.TestCase):
    """The thresholds sidecar records which contigs the GBM bins were tuned on."""

    def setUp(self):
        import tempfile

        self.tmp = tempfile.mkdtemp()
        self.thr = {i: 0.5 for i in range(len(TS.LEN_EDGES) - 1)}

    def tearDown(self):
        import shutil

        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_rule_round_trip(self):
        path = os.path.join(self.tmp, "m.thresholds.json")
        rule = TS.gbm_tuning_rule(100_000, n_tune=32)
        TS.save_length_thresholds(path, self.thr, thr_by_bin_gbm=self.thr, gbm_tuning=rule)
        got = TS.load_gbm_tuning_rule(path)
        self.assertEqual(got["auto_gbm_min_len"], 100_000)
        self.assertEqual(got["min_contig"], MIN_CONTIG)
        self.assertEqual(got["n_tune"], 32)
        self.assertEqual(len(TS.load_length_threshold_bins(path, gbm=True)), len(TS.LEN_EDGES) - 1)

    def test_file_without_rule_still_loads(self):
        import json

        path = os.path.join(self.tmp, "old.thresholds.json")
        bins = TS.thr_to_length_bins(self.thr)
        with open(path, "w") as f:
            json.dump({"len_edges": TS.LEN_EDGES, "length_threshold_bins": bins, "length_threshold_bins_gbm": bins}, f)
        self.assertEqual(len(TS.load_length_threshold_bins(path, gbm=True)), len(bins))
        self.assertIsNone(TS.load_gbm_tuning_rule(path))  # no record: the contig rule is not checked

    def test_mismatch(self):
        rule = TS.gbm_tuning_rule(100_000)
        self.assertEqual(TS.gbm_tuning_mismatch(rule, True, 100_000), "")
        self.assertEqual(TS.gbm_tuning_mismatch(None, True, 5), "")  # unknown rule: no check
        self.assertIn("100,000", TS.gbm_tuning_mismatch(rule, True, 50_000))
        self.assertIn("every contig", TS.gbm_tuning_mismatch(rule, False, 100_000))
        self.assertEqual(TS.gbm_tuning_mismatch(TS.gbm_tuning_rule(0), False, 100_000), "")


class TestScoreGenomeReduction(unittest.TestCase):
    """`score_contig` must keep exactly one candidate per (strand, biological-stop)."""

    def setUp(self):
        self.dev = torch.device("cpu")
        self.model = tiny_up_start_model(seed=0)

    def test_one_per_stop_and_valid_scores(self):
        rng = np.random.default_rng(1)
        seq = "".join(rng.choice(list("ACGT"), size=4000))
        pipe = P.build_pipeline(self.model, self.dev, precision="fp32")
        rows = P.score_contig(pipe, seq)
        self.assertTrue(rows, "expected some scored candidates")
        keys = [(r["strand"], r["stop"] if r["strand"] == 1 else r["start"]) for r in rows]
        self.assertEqual(len(keys), len(set(keys)), "duplicate (strand, bio-stop) groups kept")
        for r in rows:
            self.assertGreaterEqual(r["score"], 0.0)
            self.assertLessEqual(r["score"], 1.0)
            self.assertEqual(r["length"], r["stop"] - r["start"])
            self.assertLess(r["start"], r["stop"])


class TestRerankRows(unittest.TestCase):
    """`_rerank_rows` re-scores a contig's rows like predict's auto_gbm rule (short contigs keep the plain score)."""

    class _Pipe:
        device = torch.device("cpu")

    class _Halver:
        def rescore(self, coords, cl1, seq, device=None, table=11):
            self.args = (coords.copy(), table)
            return cl1 / 2

    def _rows(self):
        return [
            {"start": 0, "stop": 300, "strand": 1, "score": 0.8},
            {"start": 10, "stop": 400, "strand": -1, "score": 0.4},
        ]

    def test_long_contig_is_reranked(self):
        rows, gbm = self._rows(), self._Halver()
        self.assertTrue(G._rerank_rows(self._Pipe(), "A" * 500, rows, gbm, gbm_min_len=500))
        np.testing.assert_allclose([r["score"] for r in rows], [0.4, 0.2], rtol=1e-6)
        np.testing.assert_array_equal(gbm.args[0], [[0, 300, 1], [10, 400, -1]])
        self.assertEqual(gbm.args[1], 11)

    def test_short_contig_or_no_reranker_keeps_scores(self):
        for gbm, min_len in ((self._Halver(), 501), (None, 0)):
            rows = self._rows()
            self.assertFalse(G._rerank_rows(self._Pipe(), "A" * 500, rows, gbm, gbm_min_len=min_len))
            self.assertEqual([r["score"] for r in rows], [0.8, 0.4])

    def test_evaluate_rerank_needs_fixed_thresholds(self):
        with self.assertRaises(ValueError):
            G.evaluate(None, torch.device("cpu"), "", "", reranker=self._Halver())


class _FakeModel:
    upstream_bp, orf_head_bp, uses_features = 90, 60, True


class TestMainRerankSidecars(unittest.TestCase):
    """`main --rerank` resolves the thresholds sidecar, its GBM bins and contig rule."""

    def setUp(self):
        import tempfile

        self.tmp = tempfile.TemporaryDirectory()
        self.ckpt = os.path.join(self.tmp.name, "m.pt")
        self.sidecar = os.path.join(self.tmp.name, "m.thresholds.json")
        self.thr = {i: 0.5 for i in range(len(TS.LEN_EDGES) - 1)}
        self.gbm = {i: 0.25 for i in range(len(TS.LEN_EDGES) - 1)}
        self.eval_dir = os.path.join(self.tmp.name, "eval")
        os.makedirs(self.eval_dir)
        for ext, body in ((".fasta", ">c\nACGT\n"), (".gff", "##gff-version 3\n")):
            with open(os.path.join(self.eval_dir, "g" + ext), "w") as f:
                f.write(body)

    def tearDown(self):
        self.tmp.cleanup()

    def _write_no_record(self):
        import json

        with open(self.sidecar, "w") as f:  # GBM bins, no gbm_tuning record
            json.dump(
                {
                    "len_edges": TS.LEN_EDGES,
                    "length_threshold_bins": TS.thr_to_length_bins(self.thr),
                    "length_threshold_bins_gbm": TS.thr_to_length_bins(self.gbm),
                },
                f,
            )

    def _run_main(self, argv):
        from unittest.mock import patch

        from gene_finder.inference import reranker as R

        res = {"micro": (1, 1, 1), "macro": (1, 1, 1), "n_eval": 0, "n_pred": 0, "n_gt": 0, "thresholds": self.thr}
        with (
            patch.object(G, "load_model", return_value=_FakeModel()),
            patch.object(R.Reranker, "load", return_value="RK"),
            patch.object(G, "evaluate", return_value=res) as ev,
        ):
            G.main(["--ckpt", self.ckpt, "--device", "cpu", "--eval-dir", self.eval_dir, *argv])
        return ev.call_args.kwargs

    def test_rerank_with_sidecar_without_record(self):
        from gene_finder.inference.inference_config import InferenceConfig

        self._write_no_record()
        kw = self._run_main(["--rerank"])
        self.assertEqual(kw["reranker"], "RK")
        self.assertEqual(kw["gbm_min_len"], InferenceConfig.auto_gbm_min_len)
        self.assertEqual(kw["thresholds"], self.thr)
        self.assertEqual(kw["thresholds_gbm"], self.gbm)

    def test_rerank_with_rule_uses_recorded_min_len(self):
        from unittest.mock import patch

        from gene_finder.inference import reranker as R

        TS.save_length_thresholds(
            self.sidecar, self.thr, thr_by_bin_gbm=self.gbm, gbm_tuning=TS.gbm_tuning_rule(50_000)
        )
        res = {"micro": (1, 1, 1), "macro": (1, 1, 1), "n_eval": 0, "n_pred": 0, "n_gt": 0, "thresholds": self.thr}
        with (
            patch.object(G, "load_model", return_value=_FakeModel()),
            patch.object(R.Reranker, "load", return_value="RK"),
            patch.object(G, "evaluate", return_value=res) as ev,
        ):
            G.main(["--ckpt", self.ckpt, "--device", "cpu", "--eval-dir", self.eval_dir, "--rerank"])
        self.assertEqual(ev.call_args.kwargs["gbm_min_len"], 50_000)

    def test_save_thresholds_refused_when_it_would_strip_gbm_bins(self):
        import contextlib
        import io

        self._write_no_record()
        before = open(self.sidecar).read()
        out = os.path.join(self.tmp.name, "new.json")
        for argv in (
            ["--rerank", "--save-thresholds", out],
            ["--load-thresholds", self.sidecar, "--save-thresholds", out],
            ["--save-thresholds", self.sidecar],  # a fresh re-tune onto a sidecar with re-ranker bins
        ):
            with self.subTest(argv=argv), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                G.main(["--ckpt", self.ckpt, "--device", "cpu", "--eval-dir", self.eval_dir, *argv])
        self.assertEqual(open(self.sidecar).read(), before)
        self.assertFalse(os.path.exists(out))


class TestEmptyDirsAreErrors(unittest.TestCase):
    """An empty / wrong eval or tune directory is an error, not "F1 0.0000" with rc 0."""

    def setUp(self):
        import tempfile

        self.tmp = tempfile.TemporaryDirectory()
        self.empty = os.path.join(self.tmp.name, "empty")
        os.makedirs(self.empty)
        self.unlabelled = os.path.join(self.tmp.name, "nogff")
        os.makedirs(self.unlabelled)
        with open(os.path.join(self.unlabelled, "g.fasta"), "w") as f:
            f.write(">c\nACGT\n")

    def tearDown(self):
        self.tmp.cleanup()

    def _main_exits(self, argv):
        import contextlib
        import io

        err = io.StringIO()
        with self.assertRaises(SystemExit) as cm, contextlib.redirect_stderr(err):
            G.main(["--ckpt", "x.pt", "--device", "cpu", *argv])
        self.assertEqual(cm.exception.code, 2)
        return err.getvalue()

    def test_empty_eval_dir(self):
        self.assertIn("no evaluation genomes", self._main_exits(["--eval-dir", self.empty]))

    def test_empty_tune_dir(self):
        from unittest.mock import patch

        with patch.object(G, "load_model", return_value=_FakeModel()):
            msg = self._main_exits(["--eval-dir", self.unlabelled, "--tune-dir", self.empty])
        self.assertIn("no threshold-tuning genomes", msg)

    def test_no_gff_in_eval_set(self):
        from unittest.mock import patch

        with (
            patch.object(G, "build_pipeline", return_value=None),
            self.assertLogs(G.logger, level="WARNING"),
            self.assertRaisesRegex(ValueError, "has a ground-truth GFF"),
        ):
            G.evaluate(None, torch.device("cpu"), self.unlabelled, "", thresholds={i: 0.5 for i in range(5)})


class TestPredictSetGbmBins(unittest.TestCase):
    """`_predict_set` gates re-ranked contigs with the GBM bins and the others with the plain bins."""

    def setUp(self):
        import tempfile

        self.tmp = tempfile.TemporaryDirectory()
        rng = np.random.default_rng(0)
        self.fa = os.path.join(self.tmp.name, "g.fasta")
        with open(self.fa, "w") as f:
            f.write(f">long\n{''.join(rng.choice(list('ACGT'), MIN_CONTIG + 1000))}\n")
            f.write(f">short\n{''.join(rng.choice(list('ACGT'), MIN_CONTIG + 10))}\n")
        with open(self.fa.replace(".fasta", ".gff"), "w") as f:
            f.write("##gff-version 3\n")

    def tearDown(self):
        self.tmp.cleanup()

    def test_gbm_bins_only_on_reranked_contigs(self):
        from unittest.mock import patch

        row = {"start": 100, "stop": 400, "strand": 1, "score": 0.5, "length": 300}
        plain = {i: 0.9 for i in range(5)}  # rejects score 0.5
        gbm = {i: 0.1 for i in range(5)}  # accepts score 0.5
        rk = TestRerankRows._Halver()  # halves the score -> 0.25, still >= 0.1
        with patch.object(P, "score_contig", side_effect=lambda *_a: [dict(row)]):
            pred, _gt, _per = G._predict_set(
                TestRerankRows._Pipe(),
                [(0, self.fa)],
                plain,
                60,
                reranker=rk,
                thr_by_bin_gbm=gbm,
                gbm_min_len=MIN_CONTIG + 500,
            )
        self.assertEqual(pred, {((0, "long"), 100, 400, 1)})


class TestGroundTruthPerRecord(unittest.TestCase):
    """A call matches only a gene of its own FASTA record (the GFF is not pooled over seqids)."""

    def setUp(self):
        import tempfile

        self.tmp = tempfile.TemporaryDirectory()
        rng = np.random.default_rng(0)
        self.fa = os.path.join(self.tmp.name, "g.fasta")
        with open(self.fa, "w") as f:
            for rid in ("chr", "plasmid"):
                f.write(f">{rid} desc\n{''.join(rng.choice(list('ACGT'), MIN_CONTIG + 100))}\n")
        self.gff = os.path.join(self.tmp.name, "g.gff")
        with open(self.gff, "w") as f:
            f.write("##gff-version 3\nchr\tRefSeq\tCDS\t101\t400\t.\t+\t0\tID=a\n")

    def tearDown(self):
        self.tmp.cleanup()

    def test_gt_by_record(self):
        gt = P.gt_by_record(self.fa, self.gff)
        self.assertEqual(gt, {"chr": {(100, 400, 1)}, "plasmid": set()})

    def test_call_on_other_contig_is_a_false_positive(self):
        from unittest.mock import patch

        row = {"start": 100, "stop": 400, "strand": 1, "score": 0.9, "length": 300}
        with patch.object(P, "score_contig", side_effect=lambda *_a: [dict(row)]):
            pred, gt, per = G._predict_set(None, [(0, self.fa)], {i: 0.0 for i in range(5)}, 60)
            sv, gt_sv = G.collect_survivors(None, [(0, self.fa)], 60)
        self.assertEqual(len(gt), 1)
        self.assertEqual(len(pred), 2)  # same coordinates on both records: two distinct calls
        self.assertEqual(prf(pred, gt)[:2], (0.5, 1.0))
        self.assertEqual(per[0][:2], (0.5, 1.0))
        self.assertEqual(len(sv), 2)
        self.assertEqual({(s[0], s[1], s[2], s[3]) for s in sv} & gt_sv, {((0, "chr"), 100, 400, 1)})


_CKPT = default_paths.DEFAULT_CKPT
_EVAL_DIR = default_paths.EVAL_DIR
_TUNE_DIR = default_paths.TUNE_DIR


@unittest.skipUnless(
    os.environ.get("DGF_REALDATA") == "1",
    "set DGF_REALDATA=1 (needs models/ + the DGF_EVAL_DIR / DGF_TUNE_DIR genomes)",
)
class TestRealDataF1(unittest.TestCase):
    def test_evaluate_returns_strong_f1(self):
        for path in (_CKPT, _EVAL_DIR, _TUNE_DIR):
            self.assertTrue(os.path.exists(path), f"DGF_REALDATA=1 but {path} is missing")
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = load_model(_CKPT, device=dev)
        # Small genome counts keep this a fast regression smoke, not a full F1 pin.
        res = G.evaluate(
            model, dev, _EVAL_DIR, _TUNE_DIR, n_tune=2, n_eval=2, precision="fp32" if dev.type == "cpu" else "fp16"
        )
        for key in ("micro", "macro"):
            p, r, f = res[key]
            self.assertTrue(0.6 < f <= 1.0, f"{key} F1={f:.3f} outside the regression band")


if __name__ == "__main__":
    unittest.main()
