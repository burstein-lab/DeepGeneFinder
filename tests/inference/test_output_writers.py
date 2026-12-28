"""Tests for gene_finder.inference.output_writers - GFF3, BED, CSV, TSV writers."""

import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from gene_finder.inference.output_writers import (
    write_bed,
    write_csv,
    write_gff3,
    write_tsv,
)


def _make_df(n: int = 5) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sequence_id": pd.array([f"contig_{i}" for i in range(n)], dtype="string"),
            "start": np.arange(100, 100 + n * 300, 300, dtype=np.int32),
            "stop": np.arange(400, 400 + n * 300, 300, dtype=np.int32),
            "strand": pd.array(["+" if i % 2 == 0 else "-" for i in range(n)], dtype="string"),
            "frame": np.array([i % 3 for i in range(n)], dtype=np.int8),
            "score": np.linspace(0.1, 0.99, n).astype(np.float32),
            "length": np.full(n, 300, dtype=np.int32),
        }
    )


class TestCSVWriter(unittest.TestCase):
    def test_csv_header_and_rows(self):
        df = _make_df(3)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "out.csv")
            write_csv(df, path)

            with open(path) as f:
                lines = f.readlines()

            header = lines[0].strip()
            self.assertEqual(header, "sequence_id,start,stop,strand,frame,score,length")
            self.assertEqual(len(lines), 4)  # header + 3 rows

    def test_csv_values(self):
        df = _make_df(1)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "out.csv")
            write_csv(df, path)

            loaded = pd.read_csv(path)
            self.assertEqual(loaded.iloc[0]["sequence_id"], "contig_0")
            self.assertEqual(loaded.iloc[0]["start"], 100)

    def test_csv_coords_half_open_default(self):
        # Library default is half-open: coords unchanged from the internal representation.
        df = _make_df(1)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "out.csv")
            write_csv(df, path, coords="half_open")
            loaded = pd.read_csv(path)
            self.assertEqual(int(loaded.iloc[0]["start"]), 100)
            self.assertEqual(int(loaded.iloc[0]["stop"]), 400)

    def test_csv_coords_closed(self):
        # Closed = 1-based inclusive: start+1, stop and length unchanged (matches GFF3).
        df = _make_df(1)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "out.csv")
            write_csv(df, path, coords="closed")
            loaded = pd.read_csv(path)
            self.assertEqual(int(loaded.iloc[0]["start"]), 101)
            self.assertEqual(int(loaded.iloc[0]["stop"]), 400)
            self.assertEqual(int(loaded.iloc[0]["length"]), 300)
        # The input df must not be mutated.
        self.assertEqual(int(df.iloc[0]["start"]), 100)


class TestTSVWriter(unittest.TestCase):
    def test_tsv_delimiter(self):
        df = _make_df(2)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "out.tsv")
            write_tsv(df, path)

            with open(path) as f:
                header = f.readline().strip()
            self.assertEqual(header, "sequence_id\tstart\tstop\tstrand\tframe\tscore\tlength")

    def test_tsv_coords_closed(self):
        df = _make_df(1)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "out.tsv")
            write_tsv(df, path, coords="closed")
            loaded = pd.read_csv(path, sep="\t")
            self.assertEqual(int(loaded.iloc[0]["start"]), 101)
            self.assertEqual(int(loaded.iloc[0]["stop"]), 400)


class TestGFF3Writer(unittest.TestCase):
    def test_gff3_header(self):
        df = _make_df(2)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "out.gff3")
            write_gff3(df, path)

            with open(path) as f:
                first_line = f.readline().strip()
            self.assertEqual(first_line, "##gff-version 3")

    def test_gff3_coords_are_1based(self):
        df = _make_df(1)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "out.gff3")
            write_gff3(df, path)

            with open(path) as f:
                f.readline()  # skip header
                record = f.readline().strip().split("\t")

            # start should be 0-based+1 = 101
            self.assertEqual(int(record[3]), 101)
            # end should equal stop (0-based exclusive = 1-based inclusive)
            self.assertEqual(int(record[4]), 400)
            self.assertEqual(record[2], "CDS")

    def test_transl_table_is_the_last_field(self):
        df = _make_df(2)
        df["partial"], df["transl_table"] = ["00", "11"], [4, 15]
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "out")
            write_gff3(df, path)
            rows = open(path).read().splitlines()[1:]
            self.assertTrue(rows[0].endswith(";frame=0;transl_table=4"), rows[0])
            self.assertTrue(rows[1].endswith(";partial=11;start_type=Edge;transl_table=15"), rows[1])
            write_tsv(df, path)
            rows = open(path).read().splitlines()
        self.assertTrue(rows[0].endswith("\tpartial\ttransl_table"))
        self.assertTrue(rows[2].endswith("\t11\t15"))

    def test_gene_tables(self):
        from types import SimpleNamespace

        from gene_finder.inference.run import gene_tables

        class Genes(list):
            sequence_ids = [2, 0, 2]

        pipe = SimpleNamespace(resolved_genetic_code=11, contig_genetic_codes=None)
        self.assertEqual(gene_tables(pipe, Genes("abc")).tolist(), [11, 11, 11])
        pipe.contig_genetic_codes = np.array([11, 25, 4])
        self.assertEqual(gene_tables(pipe, Genes("abc")).tolist(), [4, 11, 4])

    def test_gff3_phase_zero_frame_attribute(self):
        """Column 8 is the CDS phase (always 0 here), not the reading frame; the frame is an attribute."""
        df = _make_df(4)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "out.gff3")
            write_gff3(df, path)
            rows = [ln.rstrip("\n").split("\t") for ln in open(path) if not ln.startswith("#")]
        self.assertEqual([r[7] for r in rows], ["0"] * 4)
        self.assertEqual([r[8].split(";frame=")[1] for r in rows], ["0", "1", "2", "0"])
        self.assertTrue(rows[1][8].startswith("ID=gene_2;score="))

    def test_gff3_custom_source(self):
        df = _make_df(1)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "out.gff3")
            write_gff3(df, path, source="TestTool")

            with open(path) as f:
                f.readline()
                record = f.readline().strip().split("\t")
            self.assertEqual(record[1], "TestTool")


class TestBEDWriter(unittest.TestCase):
    def test_bed6_format(self):
        df = _make_df(2)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "out.bed")
            write_bed(df, path, bed_type=6)

            with open(path) as f:
                lines = f.readlines()
            self.assertEqual(len(lines), 2)

            fields = lines[0].strip().split("\t")
            self.assertEqual(len(fields), 6)
            self.assertEqual(fields[0], "contig_0")
            self.assertEqual(int(fields[1]), 100)
            self.assertEqual(int(fields[2]), 400)
            self.assertIn(fields[5], ["+", "-"])

    def test_bed3_format(self):
        df = _make_df(2)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "out.bed")
            write_bed(df, path, bed_type=3)

            with open(path) as f:
                fields = f.readline().strip().split("\t")
            self.assertEqual(len(fields), 3)

    def test_bed_score_clamped(self):
        df = _make_df(1)
        df.loc[0, "score"] = 1.5  # above 1.0
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "out.bed")
            write_bed(df, path)

            with open(path) as f:
                fields = f.readline().strip().split("\t")
            self.assertLessEqual(int(fields[4]), 1000)


if __name__ == "__main__":
    unittest.main()
