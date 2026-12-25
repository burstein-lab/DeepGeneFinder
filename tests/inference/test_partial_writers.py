"""Partial genes in the Python outputs: writers byte-identical to the C++ engine, and the predict wiring.

``data/partial_genes/`` is a C++ golden: the first 30 contigs of a synthetic-fragment corpus run through
``dgf_infer --partial-genes`` (the lean_cl1_edge engine): its calls (``calls.jsonl``, C++ scores) and the C++ GFF3 /
TSV / CSV / BED / .faa / .ffn. The Python writers must reproduce those files byte for byte from the same calls.
"""

import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from gene_finder.inference.output_writers import write_bed, write_csv, write_gff3, write_tsv
from gene_finder.inference.post_processing.partial_genes import core as V
from gene_finder.inference.post_processing.partial_genes.predict import (
    PartialGenesOutput,
    best_open3_rows,
    check_config,
    resolve_bundle_path,
)
from gene_finder.inference.protein import translate_predictions, write_faa, write_ffn

DATA = os.path.join(os.path.dirname(__file__), "data", "partial_genes")


def _read(p):
    with open(p) as fh:
        return fh.read()


def _golden_df():
    S, IX, A, B, ST, FR, SC, PA, K = [], [], [], [], [], [], [], [], []
    with open(os.path.join(DATA, "calls.jsonl")) as fh:
        for i, line in enumerate(fh):
            r = json.loads(line)
            for lo, hi, st, kind, score in r["calls"]:
                c = V.PartialCall(lo, hi, st, kind, score)
                S.append(r["id"])
                IX.append(i)
                A.append(lo)
                B.append(hi)
                ST.append(st)
                FR.append(c.frame(r["len"]))
                SC.append(score)
                PA.append(c.partial)
                K.append(kind)
    return PartialGenesOutput(S, IX, A, B, ST, FR, SC, PA, K).to_dataframe()


def _df(rows):
    """rows: (seq, start, stop, strand, frame, score, partial)."""
    return pd.DataFrame(
        {
            "sequence_id": [r[0] for r in rows],
            "start": np.array([r[1] for r in rows], np.int32),
            "stop": np.array([r[2] for r in rows], np.int32),
            "strand": ["+" if r[3] == 1 else "-" for r in rows],
            "frame": np.array([r[4] for r in rows], np.int8),
            "score": np.array([r[5] for r in rows], np.float32),
            "length": np.array([r[2] - r[1] for r in rows], np.int32),
            "partial": [r[6] for r in rows],
        }
    )


class GoldenCppTests(unittest.TestCase):
    """Byte identity with the C++ engine's partial-gene outputs for identical calls."""

    @classmethod
    def setUpClass(cls):
        cls.df = _golden_df()
        cls.fasta = os.path.join(DATA, "contigs.fa")

    def _check(self, ext, writer):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, f"py.{ext}")
            writer(p)
            with open(p, "rb") as a, open(os.path.join(DATA, f"cpp.{ext}"), "rb") as b:
                self.assertEqual(a.read(), b.read(), ext)

    def test_golden_has_every_kind(self):
        self.assertEqual(set(self.df["partial"]), {"00", "10", "01", "11"})

    def test_gff3(self):
        self._check("gff3", lambda p: write_gff3(self.df, p))

    def test_tsv_csv(self):
        self._check("tsv", lambda p: write_tsv(self.df, p, coords="closed"))
        self._check("csv", lambda p: write_csv(self.df, p, coords="closed"))

    def test_bed(self):
        self._check("bed", lambda p: write_bed(self.df, p))

    def test_faa_ffn(self):
        self._check("faa", lambda p: write_faa(self.df, p, sequences=self.fasta, genetic_code=11))
        self._check("ffn", lambda p: write_ffn(self.df, p, sequences=self.fasta))


class WriterUnitTests(unittest.TestCase):
    ROWS = [
        ("c1", 10, 310, 1, 1, 0.9, "00"),
        ("c1", 0, 300, 1, 0, 0.75, "10"),  # + 5'-open
        ("c1", 700, 999, 1, 1, 0.5, "01"),  # + 3'-open
        ("c2", 0, 999, -1, 0, 0.4, "11"),  # both open
        ("c2", 600, 999, -1, 0, 0.6, "01"),  # - 5'-open
    ]

    def test_gff3_partial_attributes(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "x.gff3")
            write_gff3(_df(self.ROWS), p)
            lines = _read(p).splitlines()
        self.assertEqual(lines[1].split("\t")[8], "ID=gene_1;score=0.900000;frame=1")
        self.assertTrue(lines[2].endswith(";partial=10;start_type=Edge"))
        self.assertTrue(lines[3].endswith(";frame=1;partial=01"))
        self.assertTrue(lines[4].endswith(";partial=11;start_type=Edge"))
        self.assertTrue(lines[5].endswith(";partial=01;start_type=Edge"))

    def test_without_partial_column_unchanged(self):
        df = _df(self.ROWS[:1])
        with tempfile.TemporaryDirectory() as td:
            a, b = os.path.join(td, "a.gff3"), os.path.join(td, "b.gff3")
            write_gff3(df, a)
            write_gff3(df.drop(columns=["partial"]), b)
            self.assertEqual(_read(a), _read(b))  # complete calls: same bytes either way
            write_tsv(df.drop(columns=["partial"]), a)
            self.assertEqual(_read(a).split("\n")[0].split("\t")[-1], "length")
            write_tsv(df, b)
            self.assertEqual(_read(b).split("\n")[0].split("\t")[-1], "partial")
            write_bed(df.drop(columns=["partial"]), a)
            self.assertEqual(len(_read(a).split("\n")[0].split("\t")), 6)
            write_bed(df, b)
            self.assertEqual(_read(b).split("\n")[0].split("\t")[6], "00")

    def test_translation_no_forced_met_on_5prime_open(self):
        contig = "GTG" + "AAA" * 30 + "TAA" + "CCC" * 10
        df = _df([("c", 0, 96, 1, 0, 0.9, "00"), ("c", 0, 96, 1, 0, 0.9, "10")])
        aa = translate_predictions(df, {"c": contig}, 11)
        self.assertEqual(aa[0], "M" + "K" * 30)
        self.assertEqual(aa[1], "V" + "K" * 30)
        # 3'-open: no terminal stop to drop
        df = _df([("c", 96, 126, 1, 0, 0.9, "01")])
        self.assertEqual(translate_predictions(df, {"c": contig}, 11), ["M" + "P" * 9])

    def test_fasta_headers(self):
        contig = "GTG" + "AAA" * 30 + "TAA"
        df = _df([("c", 0, 96, 1, 0, 0.9, "10"), ("c", 0, 96, 1, 0, 0.8, "00")])
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "x.faa")
            write_faa(df, p, sequences={"c": contig})
            heads = [ln for ln in _read(p).splitlines() if ln.startswith(">")]
        self.assertIn("score=0.900000 partial=10 aa_len=31 table=11", heads[0])
        self.assertIn("score=0.800000 aa_len=31 table=11", heads[1])

    def test_parquet_partial_column(self):
        from gene_finder.inference.parquet_schema import have_pyarrow, load_predictions, save_predictions

        if not have_pyarrow():
            self.skipTest("pyarrow not installed (the optional [parquet] extra)")

        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "x.parquet")
            save_predictions(_df(self.ROWS), p)
            back = load_predictions(p)
        self.assertEqual(back["partial"].tolist(), [r[6] for r in self.ROWS])


class GlueTests(unittest.TestCase):
    def test_best_open3_rows_tie_and_order(self):
        rows = np.array([[0, 30, 153, 1], [0, 3, 153, 1], [0, 0, 120, -1], [0, 0, 150, -1], [1, 9, 99, 1]])
        scores = np.array([0.5, 0.5, 0.2, 0.7, np.nan])
        per = best_open3_rows(rows, scores, 2)
        self.assertEqual(per[0].tolist(), [[30, 153, 1, 0.5], [0, 150, -1, 0.7]])  # tie -> first (nearest the edge)
        self.assertEqual(per[1].shape, (0, 4))  # unscored candidate dropped

    def test_resolve_bundle_path(self):
        with tempfile.TemporaryDirectory() as td:
            ck = os.path.join(td, "m.pt")
            os.makedirs(os.path.join(td, "m.partial"))
            bp = os.path.join(td, "m.partial", "v3_bundle.json")
            with open(bp, "w"):
                pass
            self.assertEqual(resolve_bundle_path(None, ck), bp)
            self.assertEqual(resolve_bundle_path(os.path.join(td, "m.partial"), None), bp)
            self.assertEqual(resolve_bundle_path(bp, None), bp)
            with self.assertRaises(FileNotFoundError):
                resolve_bundle_path(None, os.path.join(td, "other.pt"))

    def test_check_config(self):
        from gene_finder.inference.inference_config import InferenceConfig

        class _B:
            thr_bins = [0.7415, 0.6938, 0.6462, 0.5746, 0.4792]
            length_edges = [0, 150, 240, 360, 600]
            constants = {"WIS_BUDGET": 60, "MINLEN": 90}
            base_model = "cl1_edge"

            def check_length_thresholds(self, bins):
                return [float(b[1]) for b in bins] == self.thr_bins

        bins = [(150, 0.7415), (240, 0.6938), (360, 0.6462), (600, 0.5746), (None, 0.4792)]
        cfg = InferenceConfig(device="cpu", length_threshold_bins=bins)
        check_config(cfg, _B())
        check_config(InferenceConfig(device="cpu", length_threshold_bins=bins, orf_valid_length=(90, 300_000)), _B())
        for bad in (
            dict(length_threshold_bins=[(150, 0.5)] * 4 + [(None, 0.5)]),
            dict(top_k_per_stop_frame=2),
            dict(wis_overlap_budget=120),
            dict(orf_valid_length=(60, 100_000)),  # min != the bundle's MINLEN
            dict(orf_valid_length=(90, 50_000)),  # max below the default
            dict(orf_valid_length=(120, 300_000)),  # larger max, but min != MINLEN
            dict(orf_valid_length=None),
        ):
            with self.assertRaises(ValueError):
                check_config(InferenceConfig(device="cpu", **dict(dict(length_threshold_bins=bins), **bad)), _B())

    def test_config_default_off(self):
        from gene_finder.inference.inference_config import InferenceConfig

        cfg = InferenceConfig(device="cpu")
        self.assertFalse(cfg.partial_genes)
        self.assertIsNone(cfg.partial_genes_bundle)


class PipelinePartialTests(unittest.TestCase):
    """End to end on CPU: a tiny random single-pass GeneModel + a tiny bundle; partial mode must keep the complete
    calls of a long (locked) contig."""

    @classmethod
    def setUpClass(cls):
        from gene_finder.model import GeneModel
        from tests.inference.test_partial_genes import _tiny_bundle_dir

        torch.manual_seed(0)
        cls.model = GeneModel(
            towers=("up", "start"),
            embedding_dim=16,
            tower_dim=16,
            classifier_hidden_dim=32,
            pool_heads=4,
            n_features=4,
        ).eval()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.bundle = _tiny_bundle_dir(cls.tmp.name)
        rng = np.random.default_rng(3)
        seqs = ["".join(rng.choice(list("ACGT"), n)) for n in (25000, 1200, 900, 60)]
        cls.fasta = os.path.join(cls.tmp.name, "x.fa")
        with open(cls.fasta, "w") as fh:
            for i, s in enumerate(seqs):
                fh.write(f">ctg{i}\n{s}\n")
        cls.seqs = seqs

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _pipe(self, partial):
        from gene_finder.inference.inference_config import InferenceConfig
        from gene_finder.inference.pipeline import GenePredictionPipeline

        bins = [(150, 0.7415), (240, 0.6938), (360, 0.6462), (600, 0.5746), (None, 0.4792)]
        cfg = InferenceConfig(
            device="cpu",
            precision="fp32",
            use_tensor_cores=False,
            tqdm_bar=False,
            genetic_code=11,
            length_threshold_bins=bins,
            partial_genes=partial,
            partial_genes_bundle=self.bundle if partial else None,
        )
        return GenePredictionPipeline(cfg=cfg, model=self.model)

    def test_partial_predict(self):
        off = self._pipe(False).predict(self.fasta).to_dataframe()
        pipe = self._pipe(True)
        on = pipe.predict(self.fasta)
        df = on.to_dataframe()
        self.assertIn("partial", df.columns)
        self.assertEqual(list(df.columns[:7]), ["sequence_id", "start", "stop", "strand", "frame", "score", "length"])
        # lock: complete calls of the 25 kb contig are exactly the engine's (no partial mode)
        key = ["start", "stop", "strand"]
        a = off[off["sequence_id"] == "ctg0"][key].sort_values(key).values.tolist()
        b = df[(df["sequence_id"] == "ctg0") & (df["partial"] == "00")][key].sort_values(key).values.tolist()
        self.assertEqual(a, b)
        # output grouped by contig in input order; partial calls run to the frame-aligned edge
        order = [int(s[3:]) for s in df["sequence_id"]]
        self.assertEqual(order, sorted(order))
        for r in df.itertuples():
            n = len(self.seqs[int(r.sequence_id[3:])])
            self.assertEqual((r.stop - r.start) % 3, 0)
            if r.partial != "00":
                left, right = r.partial[0] == "1", r.partial[1] == "1"
                if left:
                    self.assertLess(r.start, 3)
                if right:
                    self.assertGreater(r.stop, n - 3)
        self.assertNotIn("ctg3", set(df["sequence_id"]))  # < 90 bp: nothing
        with tempfile.TemporaryDirectory() as td:
            write_gff3(df, os.path.join(td, "x.gff3"))
            write_faa(df, os.path.join(td, "x.faa"), sequences=self.fasta)

    def test_empty_fasta_keeps_partial_schema(self):
        empty = os.path.join(self.tmp.name, "empty.fa")
        with open(empty, "w"):
            pass
        on = self._pipe(True).predict(empty).to_dataframe()
        ref = self._pipe(True).predict(self.fasta).to_dataframe()
        self.assertEqual(len(on), 0)
        self.assertEqual(list(on.columns), list(ref.columns))
        self.assertEqual(list(on.dtypes), list(ref.dtypes))
        self.assertNotIn("partial", self._pipe(False).predict(empty).to_dataframe().columns)

    def test_open3_scoring_leaves_config_alone(self):
        pipe = self._pipe(True)
        seen, orig = [], pipe._score_single_pass

        def spy(*a, **kw):
            seen.append((pipe.cfg.orf_valid_length, kw.get("valid_len", "cfg")))
            return orig(*a, **kw)

        pipe._score_single_pass = spy
        pipe.predict(self.fasta)
        # complete candidates: the configured window; 3'-open candidates: no cap, passed explicitly
        self.assertEqual(seen, [((90, 100_000), "cfg"), ((90, 100_000), None)])

    def test_tokenize_batches_do_not_change_scores(self):
        import gene_finder.inference.pipeline as P

        ref = self._pipe(False).predict(self.fasta).to_dataframe()
        saved = P._TOKENIZE_BATCH_BP
        try:
            P._TOKENIZE_BATCH_BP = 1000  # 1000 bp batches: several bioenc calls instead of one
            got = self._pipe(False).predict(self.fasta).to_dataframe()
        finally:
            P._TOKENIZE_BATCH_BP = saved
        pd.testing.assert_frame_equal(ref, got)

    def test_incompatible_config_refused(self):
        from gene_finder.inference.inference_config import InferenceConfig
        from gene_finder.inference.pipeline import GenePredictionPipeline

        cfg = InferenceConfig(
            device="cpu",
            tqdm_bar=False,
            partial_genes=True,
            partial_genes_bundle=self.bundle,
        )  # default (other model's) bins
        with self.assertRaises(ValueError):
            GenePredictionPipeline(cfg=cfg, model=self.model)


if __name__ == "__main__":
    unittest.main()
