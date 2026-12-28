"""``predict --run-summary``: run_summary.json / .tsv from the numbers the prediction already has."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from gene_finder.inference import run

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CKPT = REPO / "models" / "genemodel" / "lean_cl1_edge.pt"
CONTIGS = REPO / "tests" / "inference" / "data" / "partial_genes" / "contigs.fa"


class FileStatsTest(unittest.TestCase):
    def _pipeline(self, contigs, bp, table=4):
        return SimpleNamespace(last_input_contigs=contigs, last_input_bp=bp, resolved_genetic_code=table)

    def test_rows(self):
        df = pd.DataFrame({"start": [1, 2, 3], "partial": ["00", "10", "11"]})
        row = run.file_stats("a.fa", self._pipeline(2, 5000), df, 1.23456)
        self.assertEqual(
            row,
            {
                "file": "a.fa",
                "contigs": 2,
                "bp": 5000,
                "genes": 3,
                "partial_genes": 2,
                "genetic_code": 4,
                "seconds": 1.235,
                "contig_tables": None,
            },
        )
        self.assertIsNone(
            run.file_stats("a.fa", self._pipeline(2, 5000), df.drop(columns="partial"), 0)["partial_genes"]
        )
        self.assertIsNone(run.file_stats("e.fa", self._pipeline(0, 0), df.iloc[:0], 0)["genetic_code"])  # no records

    def test_new_columns_are_appended(self):  # (the order is stable: wiki/Installation.md)
        self.assertEqual(
            run.SUMMARY_COLUMNS,
            ("file", "contigs", "bp", "genes", "partial_genes", "genetic_code", "seconds", "contig_tables"),
        )

    def test_contig_tables(self):
        pipe = self._pipeline(3, 900, table=11)
        pipe.cfg = SimpleNamespace(genetic_code="contig")
        df = pd.DataFrame({"start": [1]})
        self.assertEqual(run.file_stats("a.fa", pipe, df, 0)["contig_tables"], "11:3")
        pipe.contig_genetic_codes = np.array([11, 4, 11])
        row = run.file_stats("a.fa", pipe, df, 0)
        self.assertEqual((row["genetic_code"], row["contig_tables"]), (11, "4:1,11:2"))

    def test_files(self):
        rows = [
            {"file": "a.fa", "contigs": 1, "bp": 2_000_000, "genes": 7, "partial_genes": None, "genetic_code": 11,
             "contig_tables": None, "seconds": 0.5},
            {"file": "b.fa", "contigs": 3, "bp": 1_000_000, "genes": 2, "partial_genes": None, "genetic_code": 25,
             "contig_tables": "11:1,25:2", "seconds": 0.25},
        ]  # fmt: skip
        with tempfile.TemporaryDirectory() as d:
            paths = run.write_run_summary(
                rows,
                d,
                backend="python",
                model="lean_cl1_edge_fast_c032",
                device="cpu",
                elapsed=2.0,
                predict_seconds=1.5,
            )
            summary = json.load(open(paths[0]))
            tsv = Path(paths[1]).read_text().splitlines()
        self.assertEqual((summary["backend"], summary["model"]), ("python", "lean_cl1_edge_fast_c032"))
        self.assertEqual((summary["files"], summary["contigs"], summary["bp"], summary["genes"]), (2, 4, 3_000_000, 9))
        self.assertIsNone(summary["partial_genes"])
        self.assertEqual(summary["mbp_per_second"], 2.0)
        self.assertEqual(summary["per_file"], rows)
        self.assertEqual(tsv[0].split("\t"), list(run.SUMMARY_COLUMNS))
        self.assertEqual(tsv[2], "b.fa\t3\t1000000\t2\t\t25\t0.25\t11:1,25:2")  # None -> empty field


@unittest.skipUnless(DEFAULT_CKPT.exists() and CONTIGS.exists(), "default model or test contigs missing")
class RunSummaryCliTest(unittest.TestCase):
    def test_counts_match_the_output(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "out")
            args = [str(CONTIGS), "--device", "cpu", "--partial-genes", "-q", "-o", out]
            run.main([*args, "--run-summary"])
            summary = json.load(open(os.path.join(out, "run_summary.json")))
            gff = [line for line in Path(out, "predictions.gff3").read_text().splitlines() if "\tCDS\t" in line]
            n_records = CONTIGS.read_text().count(">")
        (row,) = summary["per_file"]
        self.assertEqual(row["file"], CONTIGS.name)
        self.assertEqual(row["contigs"], n_records)
        self.assertEqual(row["bp"], sum(len(s) for s in _sequences(CONTIGS)))
        self.assertEqual(row["genes"], len(gff))
        self.assertEqual(row["partial_genes"], sum("partial=" in line for line in gff))
        self.assertGreater(row["partial_genes"], 0)
        self.assertEqual(row["genetic_code"], 11)


def _sequences(path):
    seqs, cur = [], []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if cur:
                seqs.append("".join(cur))
            cur = []
        else:
            cur.append(line.strip())
    if cur:
        seqs.append("".join(cur))
    return seqs


if __name__ == "__main__":
    unittest.main()
