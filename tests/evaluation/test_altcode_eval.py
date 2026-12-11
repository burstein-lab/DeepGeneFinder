"""Regression coverage for the alternative-genetic-code benchmark (`gene_finder.evaluation.altcode_eval`).

* candidate enumeration uses the table's stop set (an in-frame TGA ends a table-11 ORF, not a table-4/25 one),
* keep-best-per-stop, start/stop statistics, length-bin prediction sets, 2-fold cross tuning,
* the scoring path on a tiny random model (fp32/CPU),
* the keyed ``--rows-cache``.
"""

import json
import os
import tempfile
import unittest
import unittest.mock

import numpy as np
import torch

from gene_finder.evaluation import altcode_eval as A
from gene_finder.evaluation.metrics import keep_best_per_stop
from gene_finder.evaluation.protocol import contig_candidates, score_contig
from gene_finder.inference.thresholds_sidecar import LEN_EDGES
from tests.helpers import tiny_up_start_model


def _orf(codons):
    return "".join(codons)


class TestCandidates(unittest.TestCase):
    def setUp(self):
        # ATG + 40 sense codons + in-frame TGA + 40 sense codons + TAA, padded with a stop-free flank.
        body = ["GCT"] * 40
        self.seq = "CC" + _orf(["ATG"] + body + ["TGA"] + body + ["TAA"]) + "CC"
        self.start = 2
        self.tga_end = self.start + 3 * 42
        self.taa_end = self.start + 3 * 83

    def _fwd(self, table):
        return {(a, b) for a, b, s in contig_candidates(self.seq, table, min_len=90) if s == 1}

    def test_table11_splits_at_tga(self):
        self.assertIn((self.start, self.tga_end), self._fwd(11))
        self.assertNotIn((self.start, self.taa_end), self._fwd(11))

    def test_table4_and_25_read_through_tga(self):
        for table in (4, 25):
            fwd = self._fwd(table)
            self.assertIn((self.start, self.taa_end), fwd, table)
            self.assertNotIn((self.start, self.tga_end), fwd, table)


class TestPureLogic(unittest.TestCase):
    def test_bio_stop(self):
        self.assertEqual(A.bio_stop(10, 100, 1), (1, 100))
        self.assertEqual(A.bio_stop(10, 100, -1), (-1, 10))

    def test_keep_best_per_stop(self):
        positions = [(0, 300), (30, 300), (60, 300), (400, 700)]
        rows = keep_best_per_stop(positions, [1, 1, 1, -1], [0.2, 0.9, 0.5, 0.4])
        got = {(r["start"], r["stop"], r["strand"]): r["score"] for r in rows}
        self.assertEqual(set(got), {(30, 300, 1), (400, 700, -1)})
        self.assertAlmostEqual(got[(30, 300, 1)], 0.9)
        self.assertTrue(all(r["length"] == r["stop"] - r["start"] for r in rows))

    def test_start_stats(self):
        gt = {("c", 0, 300, 1), ("c", 400, 700, -1), ("c", 900, 1200, 1)}
        pred = {
            ("c", (1, 300)): (30, 300, 1),  # stop found, wrong start
            ("c", (-1, 400)): (400, 700, -1),  # exact
        }
        s = A.start_stats(pred, gt)
        self.assertEqual((s["n_gt"], s["stop_found"], s["start_correct"]), (3, 2, 1))
        self.assertAlmostEqual(s["stop_recall"], 2 / 3)
        self.assertAlmostEqual(s["start_acc"], 0.5)
        self.assertEqual(A.start_stats({}, set())["start_acc"], 0.0)

    def test_predset_at_bins(self):
        rows = [
            {"seqid": "c", "start": 0, "stop": 120, "strand": 1, "length": 120, "score": 0.8},
            {"seqid": "c", "start": 0, "stop": 1200, "strand": -1, "length": 1200, "score": 0.3},
        ]
        thr = {0: 0.7, 1: 0.7, 2: 0.7, 3: 0.7, 4: 0.35}
        self.assertEqual(A.predset_at_bins(rows, thr), {("c", 0, 120, 1)})

    def test_load_gt_and_gff_for(self):
        with tempfile.TemporaryDirectory() as d:
            gff = os.path.join(d, "g.gff")
            with open(gff, "w") as f:
                f.write("##gff-version 3\n")
                f.write("ctg1\tRefSeq\tgene\t1\t300\t.\t+\t.\tID=g1\n")
                f.write("ctg1\tRefSeq\tCDS\t1\t300\t.\t+\t0\tID=c1\n")
                f.write("ctg2\tRefSeq\tCDS\t401\t700\t.\t-\t0\tID=c2\n")
            self.assertEqual(A.load_gt(gff), {("ctg1", 0, 300, 1), ("ctg2", 400, 700, -1)})
        self.assertEqual(A.gff_for("/x/GCF_1.1.fna"), "/x/GCF_1.1.gff")
        self.assertEqual(A.gff_for("/x/g.fasta"), "/x/g.gff")

    def _per(self):
        # two genomes, one GT gene each; the TP scores 0.9, a FP of the same length 0.3.
        per = {}
        for acc in ("g0", "g1"):
            per[acc] = {
                "rows": [
                    {"seqid": "c", "start": 0, "stop": 300, "strand": 1, "length": 300, "score": 0.9},
                    {"seqid": "c", "start": 400, "stop": 700, "strand": 1, "length": 300, "score": 0.3},
                ],
                "gt": [("c", 0, 300, 1)],
            }
        return per

    def test_cross_tuned_thresholds_folds(self):
        tuned = A.cross_tuned_thresholds(self._per())
        self.assertEqual(set(tuned), {"g0", "g1"})
        for thr in tuned.values():
            self.assertGreater(thr[2], 0.3)  # bin 2 = [240, 360)
            self.assertLessEqual(thr[2], 0.9)
        # a single genome tunes on itself
        one = {"g0": self._per()["g0"]}
        self.assertEqual(set(A.cross_tuned_thresholds(one)), {"g0"})

    def test_per_contig_tuning_is_opt_in(self):
        """The default keeps genome-keyed tuning (reproduced below as a reference);
        --per-contig-tuning stops a survivor on one contig from matching a gene of another contig."""

        def genome_keyed_cross_tuned(per):  # reference: genome-keyed cross-tuning
            accs = list(per)
            half = len(accs) // 2
            folds = [accs[:half] or accs, accs[half:] or accs]
            tuned = {}
            for tune_accs, eval_accs in ((folds[0], folds[1]), (folds[1], folds[0])):
                survivors, gtset = [], set()
                for gi, acc in enumerate(tune_accs):
                    gtset |= {(gi, x[1], x[2], x[3]) for x in per[acc]["gt"]}
                    survivors += [
                        (gi, r["start"], r["stop"], r["strand"], r["length"], r["score"]) for r in per[acc]["rows"]
                    ]
                thr = A.tune_length_cond(survivors, gtset)
                for acc in eval_accs:
                    tuned[acc] = thr
            return tuned

        rng = np.random.default_rng(5)
        per = {}
        for g in range(4):
            rows, gt = [], []
            for k in range(60):
                sid = "c" if k % 3 else "p"
                a = int(rng.integers(0, 5000)) * 3
                ln = int(rng.choice([150, 300, 600, 1200, 2400]))
                rows.append(
                    {"seqid": sid, "start": a, "stop": a + ln, "strand": 1, "length": ln, "score": float(rng.random())}
                )
                if rng.random() < 0.5:
                    gt.append(("c" if rng.random() < 0.8 else "p", a, a + ln, 1))  # some on the other contig
            per[f"g{g}"] = {"rows": rows, "gt": gt}
        self.assertEqual(A.cross_tuned_thresholds(per), genome_keyed_cross_tuned(per))
        s0 = A.evaluate_rows(per, 4, prodigal=False)
        self.assertNotIn("tuning", s0)
        s1 = A.evaluate_rows(per, 4, prodigal=False, per_contig_tuning=True)
        self.assertEqual(s1["tuning"], "per_contig")
        self.assertEqual(s0["dgf"]["micro_f1_default"], s1["dgf"]["micro_f1_default"])
        # a cross-contig coordinate twin: GT on contig c, a low-scoring survivor at the same place on contig p
        twin = {
            acc: {
                "rows": [
                    {"seqid": "p", "start": 0, "stop": 300, "strand": 1, "length": 300, "score": 0.7},
                    {"seqid": "c", "start": 900, "stop": 1200, "strand": 1, "length": 300, "score": 0.3},
                ],
                "gt": [("c", 0, 300, 1)],
            }
            for acc in ("g0", "g1")
        }
        pooled = A.cross_tuned_thresholds(twin)["g0"][2]
        contig = A.cross_tuned_thresholds(twin, per_contig=True)["g0"][2]
        # genome-keyed: the twin on contig p "finds" contig c's gene, so the bin is tuned to keep it (0.3 < t <= 0.7)
        self.assertTrue(0.3 < pooled <= 0.7, pooled)
        self.assertNotEqual(pooled, contig)  # per contig the twin is a false positive

    def test_evaluate_rows_without_prodigal(self):
        s = A.evaluate_rows(self._per(), 4, prodigal=False)
        self.assertNotIn("prodigal", s)
        self.assertEqual((s["table"], s["n_genomes"]), (4, 2))
        d = s["dgf"]
        self.assertAlmostEqual(d["micro_f1_tuned"], 1.0)
        # default bin [240, 360) = 0.6223: the FP (0.3) is dropped, the TP kept
        self.assertAlmostEqual(d["micro_f1_default"], 1.0)
        self.assertAlmostEqual(d["pooled_start_acc"], 1.0)
        self.assertAlmostEqual(d["pooled_stop_recall"], 1.0)
        self.assertEqual(len(s["per_genome"]), 2)


class TestScoringPath(unittest.TestCase):
    def test_one_row_per_stop_tiny_model(self):
        from gene_finder.evaluation.protocol import build_pipeline

        dev = torch.device("cpu")
        model = tiny_up_start_model(seed=0)
        seq = "".join(np.random.default_rng(1).choice(list("ACGT"), size=4000))
        pipe = build_pipeline(model, dev, precision="fp32")
        rows = score_contig(pipe, seq, 4)
        self.assertTrue(rows)
        keys = [A.bio_stop(r["start"], r["stop"], r["strand"]) for r in rows]
        self.assertEqual(len(keys), len(set(keys)))
        stops = {"TAA", "TAG"}
        comp = str.maketrans("ACGT", "TGCA")
        for r in rows:
            self.assertTrue(0.0 <= r["score"] <= 1.0)
            codon = (
                seq[r["stop"] - 3 : r["stop"]]
                if r["strand"] == 1
                else seq[r["start"] : r["start"] + 3].translate(comp)[::-1]
            )
            self.assertIn(codon, stops, "table-4 candidate must end at TAA/TAG")


class TestDefaultBins(unittest.TestCase):
    """Which length bins the 'default' F1 uses: --load-thresholds > the checkpoint's sidecar > the shipped default."""

    def _sidecar(self, d, n_bins):
        ckpt = os.path.join(d, "m.pt")
        bins = [[150, 0.6], [240, 0.5], [360, 0.4], [600, 0.3], [None, 0.2]][:n_bins]
        with open(os.path.join(d, "m.thresholds.json"), "w") as f:
            json.dump({"len_edges": LEN_EDGES, "length_threshold_bins": bins}, f)
        return ckpt, [tuple(b) for b in bins]

    def test_sidecar_auto_loaded_unless_forced(self):
        with tempfile.TemporaryDirectory() as d:
            ckpt, bins = self._sidecar(d, 5)
            self.assertEqual(A.resolve_default_bins(ckpt, None, False), bins)
            self.assertEqual(A.resolve_default_bins(ckpt, None, True), A.DEFAULT_LENGTH_THRESHOLD_BINS)
            other = os.path.join(d, "x.pt")  # no sidecar -> shipped default
            self.assertEqual(A.resolve_default_bins(other, None, False), A.DEFAULT_LENGTH_THRESHOLD_BINS)
            self.assertEqual(A.resolve_default_bins(other, os.path.join(d, "m.thresholds.json"), False), bins)

    def test_bin_count_validated(self):
        with tempfile.TemporaryDirectory() as d:
            ckpt, _ = self._sidecar(d, 4)
            with self.assertRaises(ValueError):
                A.resolve_default_bins(ckpt, None, False)

    def test_score_genomes_defaults_to_fp16(self):
        import inspect

        self.assertEqual(inspect.signature(A.score_genomes).parameters["precision"].default, "fp16")

    def test_cli_flags(self):
        with self.assertRaises(SystemExit):  # --load-thresholds and --default-bins are exclusive
            with open(os.devnull, "w") as dn, unittest.mock.patch("sys.stderr", dn):
                A.main(["--dir", ".", "--table", "4", "--out", "x", "--load-thresholds", "y", "--default-bins"])


class TestRowsCache(unittest.TestCase):
    """--rows-cache is keyed: rows scored at another precision / checkpoint / genome set are rescored, not reused."""

    def _main(self, d, precision, ckpt="m.pt"):
        seen = []

        def fake_score(ckpt_, fastas, table, device, prec, log=None):
            seen.append(prec)
            return {"g": {"rows": [prec], "gt": []}}

        def fake_eval(per, *a, **k):
            seen.append(per["g"]["rows"][0])
            raise SystemExit(0)  # stop before the summary print

        argv = ["--dir", d, "--table", "4", "--ckpt", os.path.join(d, ckpt), "--out", os.path.join(d, "o.json")]
        argv += ["--rows-cache", os.path.join(d, "rows.pkl"), "--precision", precision, "--device", "cpu"]
        with (
            unittest.mock.patch.object(A, "score_genomes", fake_score),
            unittest.mock.patch.object(A, "evaluate_rows", fake_eval),
            open(os.devnull, "w") as dn,
            unittest.mock.patch("sys.stderr", dn),
        ):
            with self.assertRaises(SystemExit):
                A.main(argv)
        return seen

    def test_keyed_reuse_and_rescore(self):
        with tempfile.TemporaryDirectory() as d:
            for name, data in (
                ("g.fna", b">c\nACGT\n"),
                ("g.gff", b"##gff-version 3\n"),
                ("m.pt", b"weights-1"),
                ("n.pt", b"weights-2"),
            ):
                with open(os.path.join(d, name), "wb") as f:
                    f.write(data)
            self.assertEqual(self._main(d, "fp16"), ["fp16", "fp16"])  # scored, cache written
            self.assertEqual(self._main(d, "fp16"), ["fp16"])  # same key: reused
            self.assertEqual(self._main(d, "bf16"), ["bf16", "bf16"])  # other precision: rescored
            self.assertEqual(self._main(d, "bf16", ckpt="n.pt"), ["bf16", "bf16"])  # other checkpoint: rescored
            self.assertEqual(self._main(d, "bf16", ckpt="n.pt"), ["bf16"])  # reused again
            for const, val in (("MINLEN", 60), ("MIN_CONTIG_ALT", 500), ("DEFAULT_WIS_OVERLAP_BUDGET", 30)):
                with unittest.mock.patch.object(A, const, val):  # a protocol constant changed: rescored
                    self.assertEqual(self._main(d, "bf16", ckpt="n.pt"), ["bf16", "bf16"], const)
                self.assertEqual(self._main(d, "bf16", ckpt="n.pt"), ["bf16", "bf16"], const)  # and back
            import pickle

            with open(os.path.join(d, "rows.pkl"), "wb") as f:  # not a keyed rows cache: rescored
                pickle.dump({"g": {"rows": ["unkeyed"], "gt": []}}, f)
            self.assertEqual(self._main(d, "fp16"), ["fp16", "fp16"])


if __name__ == "__main__":
    unittest.main()
