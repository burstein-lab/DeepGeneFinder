"""Tests for gene_finder.inference.protein - CDS translation and .faa output."""

import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from gene_finder.inference.output_writers import write_gff3
from gene_finder.inference.protein import (
    codon_table,
    contig_ranks,
    extract_cds,
    translate_cds,
    translate_predictions,
    write_faa,
    write_ffn,
)

# Forward CDS at [10, 25): ATG AAA GGG CCC TAA -> "MKGP" (terminal stop dropped).
FWD_CDS = "ATGAAAGGGCCCTAA"
# Reverse CDS at [30, 42): the contig holds revcomp("ATGTGGTGCTAA"), which reads M W C + stop.
REV_CDS = "ATGTGGTGCTAA"
REV_ON_CONTIG = "TTAGCACCACAT"
CONTIG = "N" * 10 + FWD_CDS + "N" * 5 + REV_ON_CONTIG + "N" * 5


def _df(rows):
    return pd.DataFrame(
        {
            "sequence_id": pd.array([r[0] for r in rows], dtype="string"),
            "start": np.array([r[1] for r in rows], dtype=np.int32),
            "stop": np.array([r[2] for r in rows], dtype=np.int32),
            "strand": pd.array([r[3] for r in rows], dtype="string"),
            "frame": np.array([r[4] for r in rows], dtype=np.int8),
            "score": np.array([r[5] for r in rows], dtype=np.float32),
            "length": np.array([r[2] - r[1] for r in rows], dtype=np.int32),
        }
    )


class TestCodonTable(unittest.TestCase):
    def test_standard_codons(self):
        t = codon_table(11)
        self.assertEqual(len(t), 64)
        self.assertEqual(t["ATG"], "M")
        self.assertEqual(t["TGG"], "W")
        self.assertEqual(t["TAA"], "*")
        self.assertEqual(t["TAG"], "*")
        self.assertEqual(t["GGG"], "G")

    def test_tables_differ_in_tga_only(self):
        t11, t4, t25 = codon_table(11), codon_table(4), codon_table(25)
        self.assertEqual(t11["TGA"], "*")
        self.assertEqual(t4["TGA"], "W")
        self.assertEqual(t25["TGA"], "G")
        for codon in t11:
            if codon != "TGA":
                self.assertEqual(t11[codon], t4[codon], codon)
                self.assertEqual(t11[codon], t25[codon], codon)

    def test_unsupported_table_rejected(self):
        with self.assertRaises(ValueError):
            codon_table(1)


class TestTranslateCDS(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(translate_cds(FWD_CDS), "MKGP")

    def test_terminal_stop_dropped_internal_kept(self):
        # ATG TGA AAA TAA - table 11 keeps the internal TGA as '*', drops the terminal TAA.
        self.assertEqual(translate_cds("ATGTGAAAATAA", table=11), "M*K")
        self.assertEqual(translate_cds("ATGTGAAAATAA", table=4), "MWK")
        self.assertEqual(translate_cds("ATGTGAAAATAA", table=25), "MGK")
        self.assertEqual(translate_cds("ATGTAGTGAAAATGA", table=15), "MQ*K")

    def test_alternative_start_becomes_met(self):
        self.assertEqual(translate_cds("GTGAAATAA"), "MK")
        self.assertEqual(translate_cds("TTGAAATAA"), "MK")
        # ...unless explicitly disabled (GTG = V, TTG = L).
        self.assertEqual(translate_cds("GTGAAATAA", force_met_start=False), "VK")
        self.assertEqual(translate_cds("TTGAAATAA", force_met_start=False), "LK")

    def test_ambiguous_codon_is_x(self):
        self.assertEqual(translate_cds("ATGNAAGGGTAA"), "MXG")

    def test_partial_trailing_codon_ignored(self):
        self.assertEqual(translate_cds("ATGAAAGG"), "MK")

    def test_lowercase_and_rna(self):
        self.assertEqual(translate_cds("atgaaagggccctaa"), "MKGP")
        self.assertEqual(translate_cds("AUGAAAGGGCCCUAA"), "MKGP")

    def test_empty(self):
        self.assertEqual(translate_cds(""), "")


class TestTranslatePredictions(unittest.TestCase):
    def test_forward_and_reverse(self):
        df = _df([("c1", 10, 25, "+", 1, 0.9), ("c1", 30, 42, "-", 0, 0.8)])
        proteins = translate_predictions(df, {"c1": CONTIG}, 11)
        self.assertEqual(proteins, ["MKGP", "MWC"])

    def test_reverse_matches_manual_revcomp(self):
        df = _df([("c1", 30, 42, "-", 0, 0.8)])
        self.assertEqual(translate_predictions(df, {"c1": CONTIG})[0], translate_cds(REV_CDS))

    def test_unknown_contig_yields_empty(self):
        df = _df([("missing", 10, 25, "+", 1, 0.9)])
        with self.assertLogs("gene_finder.inference.protein", level="WARNING"):
            self.assertEqual(translate_predictions(df, {"c1": CONTIG}), [""])

    def test_reads_sequences_from_fasta_path(self):
        with tempfile.TemporaryDirectory() as td:
            fasta = os.path.join(td, "g.fasta")
            with open(fasta, "w") as f:
                f.write(">c1 some description\n")
                for i in range(0, len(CONTIG), 20):
                    f.write(CONTIG[i : i + 20] + "\n")
            df = _df([("c1", 10, 25, "+", 1, 0.9)])
            self.assertEqual(translate_predictions(df, fasta), ["MKGP"])


class TestContigRanks(unittest.TestCase):
    def test_ranks_by_position_not_row_order(self):
        # Rows deliberately out of genomic order; ranks must follow coordinates.
        df = _df([("c1", 30, 42, "-", 0, 0.8), ("c1", 10, 25, "+", 1, 0.9), ("c2", 5, 20, "+", 0, 0.7)])
        self.assertEqual(contig_ranks(df).tolist(), [2, 1, 1])

    def test_stable_under_row_shuffle(self):
        rows = [("c1", 10, 25, "+", 1, 0.9), ("c1", 30, 42, "-", 0, 0.8), ("c1", 50, 62, "+", 2, 0.7)]
        a = contig_ranks(_df(rows))
        b = contig_ranks(_df(list(reversed(rows))))
        self.assertEqual(a.tolist(), [1, 2, 3])
        self.assertEqual(b.tolist(), [3, 2, 1])  # same gene -> same rank, whatever the row order

    def test_empty(self):
        self.assertEqual(contig_ranks(_df([])).tolist(), [])


class TestExtractCDS(unittest.TestCase):
    def test_forward_and_reverse(self):
        df = _df([("c1", 10, 25, "+", 1, 0.9), ("c1", 30, 42, "-", 0, 0.8)])
        self.assertEqual(extract_cds(df, {"c1": CONTIG}), [FWD_CDS, REV_CDS])

    def test_preserves_case(self):
        df = _df([("c1", 0, 15, "+", 0, 0.5)])
        self.assertEqual(extract_cds(df, {"c1": FWD_CDS.lower()}), [FWD_CDS.lower()])

    def test_unknown_contig_yields_empty(self):
        df = _df([("missing", 10, 25, "+", 1, 0.9)])
        with self.assertLogs("gene_finder.inference.protein", level="WARNING"):
            self.assertEqual(extract_cds(df, {"c1": CONTIG}), [""])


class TestWriteFaa(unittest.TestCase):
    def _write(self, df, writer=write_faa, **kw):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "out.fa")
            n = writer(df, path, **kw)
            with open(path) as f:
                return n, f.read()

    def test_records_and_header(self):
        df = _df([("c1", 10, 25, "+", 1, 0.9), ("c1", 30, 42, "-", 0, 0.8)])
        n, text = self._write(df, sequences={"c1": CONTIG})
        self.assertEqual(n, 2)
        lines = text.splitlines()
        self.assertEqual(len(lines), 4)  # two headers + two one-line proteins
        self.assertEqual(
            lines[0],
            ">c1_1 gene_id=gene_1 start=11 stop=25 strand=+ frame=1 score=0.900000 "
            "aa_len=4 table=11 source=DeepGeneFinder",
        )
        self.assertEqual(lines[1], "MKGP")
        self.assertEqual(
            lines[2],
            ">c1_2 gene_id=gene_2 start=31 stop=42 strand=- frame=0 score=0.800000 "
            "aa_len=3 table=11 source=DeepGeneFinder",
        )
        self.assertEqual(lines[3], "MWC")

    def test_id_is_contig_qualified(self):
        """Ids must stay unique when .faa files from separate runs are concatenated."""
        a = self._write(_df([("ctgA", 10, 25, "+", 1, 0.9)]), sequences={"ctgA": CONTIG})[1]
        b = self._write(_df([("ctgB", 10, 25, "+", 1, 0.9)]), sequences={"ctgB": CONTIG})[1]
        ids = [ln.split()[0] for ln in (a + b).splitlines() if ln.startswith(">")]
        self.assertEqual(ids, [">ctgA_1", ">ctgB_1"])
        self.assertEqual(len(set(ids)), 2)

    def test_gene_id_joins_gff3(self):
        df = _df([("c1", 10, 25, "+", 1, 0.9), ("c1", 30, 42, "-", 0, 0.8)])
        with tempfile.TemporaryDirectory() as td:
            gff = os.path.join(td, "out.gff3")
            faa = os.path.join(td, "out.faa")
            write_gff3(df, gff)
            write_faa(df, faa, sequences={"c1": CONTIG})
            with open(gff) as f:
                gff_ids = [ln.split("ID=")[1].split(";")[0] for ln in f if not ln.startswith("#")]
            with open(faa) as f:
                faa_ids = [ln.split("gene_id=")[1].split()[0] for ln in f if ln.startswith(">")]
        self.assertEqual(gff_ids, faa_ids)

    def test_line_wrapping(self):
        df = _df([("c1", 0, 3 * 200 + 3, "+", 0, 0.5)])
        seq = {"c1": "ATG" + "AAA" * 199 + "TAA"}
        _, text = self._write(df, sequences=seq, line_width=60)
        body = text.splitlines()[1:]
        self.assertEqual([len(x) for x in body], [60, 60, 60, 20])
        self.assertEqual("".join(body), "M" + "K" * 199)

    def test_uses_protein_column_when_present(self):
        df = _df([("c1", 10, 25, "+", 1, 0.9)])
        df["protein"] = ["MKGP"]
        n, text = self._write(df)  # no `sequences` needed
        self.assertEqual(n, 1)
        self.assertEqual(text.splitlines()[1], "MKGP")

    def test_untranslatable_rows_skipped_but_gene_id_preserved(self):
        df = _df([("missing", 10, 25, "+", 1, 0.9), ("c1", 10, 25, "+", 1, 0.9)])
        with self.assertLogs("gene_finder.inference.protein", level="WARNING"):
            n, text = self._write(df, sequences={"c1": CONTIG})
        self.assertEqual(n, 1)
        self.assertIn("gene_id=gene_2", text)  # row 1 still consumed gene_1

    def test_empty_df(self):
        n, text = self._write(_df([]))
        self.assertEqual(n, 0)
        self.assertEqual(text, "")

    def test_requires_a_protein_source(self):
        df = _df([("c1", 10, 25, "+", 1, 0.9)])
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                write_faa(df, os.path.join(td, "out.faa"))

    def test_source_is_configurable(self):
        """The caller name every record closes with - GFF3's source column, in FASTA form."""
        df = _df([("c1", 10, 25, "+", 1, 0.9)])
        df["protein"] = ["MKGP"]
        _, text = self._write(df, source="MyCaller")
        self.assertTrue(text.splitlines()[0].endswith(" source=MyCaller"))

    def test_per_row_table_column(self):
        df = _df([("c1", 10, 25, "+", 1, 0.9)])
        df["protein"] = ["MKGP"]
        df["table"] = [4]
        _, text = self._write(df)
        self.assertIn("table=4", text.splitlines()[0])


class TestWriteFfn(unittest.TestCase):
    def _write(self, df, **kw):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "out.ffn")
            n = write_ffn(df, path, **kw)
            with open(path) as f:
                return n, f.read()

    def test_records_and_header(self):
        df = _df([("c1", 10, 25, "+", 1, 0.9), ("c1", 30, 42, "-", 0, 0.8)])
        n, text = self._write(df, sequences={"c1": CONTIG})
        self.assertEqual(n, 2)
        lines = text.splitlines()
        self.assertEqual(
            lines[0],
            ">c1_1 gene_id=gene_1 start=11 stop=25 strand=+ frame=1 score=0.900000 " "length=15 source=DeepGeneFinder",
        )
        self.assertEqual(lines[1], FWD_CDS)  # includes the terminal stop codon
        self.assertEqual(lines[3], REV_CDS)  # reverse-complemented

    def test_ids_match_the_faa(self):
        df = _df([("c1", 10, 25, "+", 1, 0.9), ("c1", 30, 42, "-", 0, 0.8)])
        with tempfile.TemporaryDirectory() as td:
            faa, ffn = os.path.join(td, "o.faa"), os.path.join(td, "o.ffn")
            write_faa(df, faa, sequences={"c1": CONTIG})
            write_ffn(df, ffn, sequences={"c1": CONTIG})

            def hdr(path):
                with open(path) as f:
                    return [ln.split(" score=")[0] for ln in f if ln.startswith(">")]

            self.assertEqual(hdr(faa), hdr(ffn))

    def test_uses_cds_column_when_present(self):
        df = _df([("c1", 10, 25, "+", 1, 0.9)])
        df["cds"] = [FWD_CDS]
        n, text = self._write(df)
        self.assertEqual(n, 1)
        self.assertEqual(text.splitlines()[1], FWD_CDS)

    def test_translating_the_ffn_reproduces_the_faa(self):
        df = _df([("c1", 10, 25, "+", 1, 0.9), ("c1", 30, 42, "-", 0, 0.8)])
        cds = extract_cds(df, {"c1": CONTIG})
        self.assertEqual([translate_cds(c) for c in cds], translate_predictions(df, {"c1": CONTIG}))

    def test_empty_df(self):
        n, text = self._write(_df([]))
        self.assertEqual((n, text), (0, ""))

    def test_requires_a_cds_source(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                write_ffn(_df([("c1", 10, 25, "+", 1, 0.9)]), os.path.join(td, "o.ffn"))


if __name__ == "__main__":
    unittest.main()
