"""Per-gene FASTA ids (.faa/.ffn) per FASTA record: repeated contig names and pooled multi-file runs.

The id is ``{contig}_{rank}``; genes are ranked per (input file, FASTA record). A repeated contig name gets
``{contig}#{k}_{rank}`` (k = occurrence index, first occurrence unchanged) and a directory of several inputs
pooled into one output prefixes the file stem: ``{stem}|{contig}_{rank}``. A single input with unique names
writes plain ``{contig}_{rank}`` ids. C++ mirrors this (src/protein.cpp contig_labels; gtest ContigLabels.* and the
parity class in gene_finder_cpp/tests/test_cpp_python_comparison.py).
"""

import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from gene_finder.inference.protein import contig_labels, contig_ranks, write_faa, write_ffn

# One forward CDS at [10, 25) per contig; the middle codon differs, so a protein shows which record it came from.
_CODON_AA = {"AAA": "K", "GGG": "G", "CCC": "P", "TTT": "F", "GAA": "E"}


def _contig(codon):
    return "N" * 10 + "ATG" + codon * 3 + "TAA" + "N" * 10


def _df(rows):
    return pd.DataFrame(
        {
            "sequence_id": pd.array([r[0] for r in rows], dtype="string"),
            "start": np.array([r[1] for r in rows], dtype=np.int32),
            "stop": np.array([r[2] for r in rows], dtype=np.int32),
            "strand": pd.array(["+"] * len(rows), dtype="string"),
            "frame": np.zeros(len(rows), dtype=np.int8),
            "score": np.full(len(rows), 0.9, dtype=np.float32),
            "length": np.array([r[2] - r[1] for r in rows], dtype=np.int32),
        }
    )


class TestContigLabels(unittest.TestCase):
    def test_unique_names_unchanged(self):
        self.assertEqual(contig_labels(["a", "b", "c"]), (["a", "b", "c"], 0))

    def test_repeated_names_get_occurrence_index(self):
        self.assertEqual(
            contig_labels(["k141_1", "k141_2", "k141_1", "k141_1"]),
            (["k141_1", "k141_2", "k141_1#1", "k141_1#2"], 2),
        )

    def test_generated_label_that_is_taken_is_skipped(self):
        self.assertEqual(contig_labels(["x", "x#1", "x"]), (["x", "x#1", "x#2"], 1))

    def test_pooled_files_prefix_stem(self):
        # Same name in two files: the stems keep them apart; a stem shared by two inputs still collides -> #k.
        self.assertEqual(
            contig_labels(["c", "c", "c", "c"], ["a", "a", "b", "a"]),
            (["a|c", "a|c#1", "b|c", "a|c#2"], 2),
        )


class TestRanksPerLabel(unittest.TestCase):
    def test_same_name_records_rank_separately(self):
        df = _df([("c1", 10, 25), ("c1", 50, 65), ("c1", 10, 25)])
        self.assertEqual(contig_ranks(df).tolist(), [1, 3, 2])  # no labels: one pooled ranking per name
        self.assertEqual(contig_ranks(df, ["c1", "c1", "c1#1"]).tolist(), [1, 2, 1])

    def test_write_faa_labels(self):
        df = _df([("c1", 10, 25), ("c1", 10, 25)])
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "x.faa")
            write_faa(df, path, proteins=["MKKK", "MGGG"], labels=["c1", "c1#1"])
            ids = [ln.split()[0] for ln in open(path) if ln.startswith(">")]
        self.assertEqual(ids, [">c1_1", ">c1#1_1"])

    def test_no_labels_matches_record_name_labels(self):
        df = _df([("c1", 10, 25), ("c2", 10, 25)])
        seqs = {"c1": _contig("AAA"), "c2": _contig("GGG")}
        with tempfile.TemporaryDirectory() as td:
            a, b = os.path.join(td, "a.ffn"), os.path.join(td, "b.ffn")
            write_ffn(df, a, sequences=seqs)
            write_ffn(df, b, sequences=seqs, labels=["c1", "c2"])
            self.assertEqual(open(a).read(), open(b).read())

    def test_label_count_must_match(self):
        with tempfile.TemporaryDirectory() as td, self.assertRaises(ValueError):
            write_faa(_df([("c1", 10, 25)]), os.path.join(td, "x.faa"), proteins=["MKKK"], labels=[])


class _FakeOutput:
    """The two things run.main() reads from a PredictionOutput: the rows and their FASTA record index."""

    def __init__(self, names, records):
        self.sequence_ids = np.asarray(records, dtype=np.int64)
        self._names = [names[i] for i in records]

    def __len__(self):
        return len(self.sequence_ids)

    def to_dataframe(self):
        return _df([(n, 10, 25) for n in self._names])


class _FakePipeline:
    """One call at [10, 25) on every record of the FASTA (records named 'empty*' get none)."""

    threshold = 0.5
    resolved_genetic_code = 11
    cfg = SimpleNamespace(length_threshold_enabled=True)

    def __init__(self, **kw):
        pass

    def predict(self, fasta):
        from gene_finder.inference.fasta_io import load_sequences_from_fasta

        _, names = load_sequences_from_fasta(fasta)
        return _FakeOutput(names, [i for i, n in enumerate(names) if not n.startswith("empty")])


def _write_fasta(path, records):
    with open(path, "w") as f:
        for name, codon in records:
            f.write(f">{name}\n{_contig(codon)}\n")


class TestPredictCliIds(unittest.TestCase):
    """``predict`` end to end with a fake model: the ids, and that each record's own sequence is translated."""

    def _run(self, inp, out):
        from gene_finder.inference import run

        argv = ["predict", inp, "--ckpt", "/nonexistent.pt", "-o", out, "--out-format", "gff3,faa,ffn", "--no-report"]
        with (
            patch("gene_finder.inference.pipeline.GenePredictionPipeline", _FakePipeline),
            patch("gene_finder.inference.run.asdict", return_value={}),
            patch.object(sys, "argv", argv),
        ):
            run.main()
        faa = open(os.path.join(out, "predictions.faa")).read().splitlines()
        return [ln.split()[0][1:] for ln in faa[0::2]], faa[1::2], out

    def test_single_file_repeated_names(self):
        with tempfile.TemporaryDirectory() as td:
            fa = os.path.join(td, "asm.fa")
            _write_fasta(fa, [("k141_1", "AAA"), ("k141_2", "GGG"), ("k141_1", "CCC")])
            with self.assertLogs("gene_finder.inference.protein", "WARNING") as logs:
                ids, prots, _ = self._run(fa, os.path.join(td, "o"))
        self.assertEqual(ids, ["k141_1_1", "k141_2_1", "k141_1#1_1"])
        # each record is translated from its own sequence (not looked up by its repeated name)
        self.assertEqual(prots, ["MKKK", "MGGG", "MPPP"])
        self.assertIn("1 FASTA record(s)", logs.output[0])

    def test_single_file_unique_names_byte_identical_to_unlabelled_writer(self):
        with tempfile.TemporaryDirectory() as td:
            fa = os.path.join(td, "g.fa")
            _write_fasta(fa, [("c1", "AAA"), ("c2", "GGG")])
            _, _, out = self._run(fa, os.path.join(td, "o"))
            df = _df([("c1", 10, 25), ("c2", 10, 25)])
            ref = os.path.join(td, "ref.faa")
            write_faa(df, ref, sequences={"c1": _contig("AAA"), "c2": _contig("GGG")})
            self.assertEqual(open(ref, "rb").read(), open(os.path.join(out, "predictions.faa"), "rb").read())

    def test_pooled_directory_prefixes_stems(self):
        with tempfile.TemporaryDirectory() as td:
            d = os.path.join(td, "in")
            os.makedirs(d)
            # MEGAHIT-style names repeated across samples; s1 also repeats a name within the file; s0 has a
            # call-less record first and s2 (no calls at all) must not shift anything.
            _write_fasta(os.path.join(d, "s0.fa"), [("empty_1", "AAA"), ("k141_1", "AAA"), ("k141_2", "GGG")])
            _write_fasta(os.path.join(d, "s1.fasta"), [("k141_1", "CCC"), ("k141_1", "TTT")])
            _write_fasta(os.path.join(d, "s2.fna"), [("empty_2", "AAA")])
            ids, prots, out = self._run(d, os.path.join(td, "o"))
            gff = [ln.split("\t") for ln in open(os.path.join(out, "predictions.gff3")) if not ln.startswith("#")]
            ffn_ids = [ln.split()[0][1:] for ln in open(os.path.join(out, "predictions.ffn")) if ln.startswith(">")]
        self.assertEqual(ids, ["s0|k141_1_1", "s0|k141_2_1", "s1|k141_1_1", "s1|k141_1#1_1"])
        self.assertEqual(prots, ["MKKK", "MGGG", "MPPP", "MFFF"])
        self.assertEqual(ffn_ids, ids)
        self.assertEqual(len(set(ids)), len(ids))
        # GFF3 keeps the plain contig name as seqid and the run-wide gene_N, which the FASTA's gene_id= carries.
        self.assertEqual([r[0] for r in gff], ["k141_1", "k141_2", "k141_1", "k141_1"])
        self.assertEqual([r[8].split(";")[0] for r in gff], [f"ID=gene_{i}" for i in range(1, 5)])

    def test_stem_strips_fasta_extensions(self):
        from gene_finder.inference.run import _fasta_stem

        for name, stem in [("a.fa", "a"), ("a.FASTA.gz", "a"), ("x.y.fna", "x.y"), ("b.txt", "b")]:
            self.assertEqual(_fasta_stem(name), stem)


if __name__ == "__main__":
    unittest.main()
