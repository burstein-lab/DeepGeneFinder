"""P0 / P1 / P2 fragment-scoring protocols on tiny hand-made cases (every gene class x every protocol)."""

import gzip
import json
import os
import tempfile
import unittest

from gene_finder.evaluation import fragment_scoring as S

L = 1000
# one contig "c" of a genome "g"; the fragment is [0, 1000) of the contig (f0 = 0)
CONTAINED = (100, 400, 1)  # start 100, stop 400 on +
CUT5_PLUS = (-200, 300, 1)  # + gene whose start is before the fragment: 300 bp inside (stop inside)
CUT3_PLUS = (800, 1300, 1)  # + gene whose stop is after the fragment: 200 bp inside (start inside)
CUT5_MINUS = (700, 1200, -1)  # - gene: biological start at 1200 (outside), stop at 700 (inside)
CUT3_MINUS = (-300, 150, -1)  # - gene: start at 150 inside, stop outside; 150 bp inside
SPANNING = (-500, 1500, -1)
CUT5_SHORT = (-200, 50, 1)  # only 50 bp inside -> not in the P2 truth


def _frag(f0=0, f1=L, **kw):
    return dict(gname="g", contig="c", f0=f0, f1=f1, **kw)


def _score(genes, calls, **kw):
    gi = {"g": S.GeneIndex({"c": set(genes)})}
    return S.score([_frag(**kw)], [calls], gi)


class GeneClassTests(unittest.TestCase):
    def test_classes(self):
        genes = [CONTAINED, CUT5_PLUS, CUT3_PLUS, CUT5_MINUS, CUT3_MINUS, SPANNING]
        gc = S.gene_classes(S.GeneIndex({"c": set(genes)}).overlapping("c", 0, L), L)
        self.assertEqual(gc["contained"], [CONTAINED])
        self.assertEqual(sorted(gc["cut5"]), sorted([CUT5_PLUS + (300,), CUT5_MINUS + (300,)]))
        self.assertEqual(sorted(gc["cut3"]), sorted([CUT3_PLUS + (200,), CUT3_MINUS + (150,)]))
        self.assertEqual(gc["spanning"], [SPANNING + (1000,)])

    def test_overlapping_local_coordinates(self):
        gi = S.GeneIndex({"c": {(5100, 5400, 1), (4000, 4500, 1), (9000, 9300, -1)}})
        self.assertEqual(gi.overlapping("c", 5000, 6000), [(100, 400, 1)])
        self.assertEqual(gi.overlapping("c", 4400, 5000), [(-400, 100, 1)])
        self.assertEqual(gi.overlapping("x", 0, 10), [])


class ProtocolTests(unittest.TestCase):
    def test_contained_exact_match_all_protocols(self):
        r = _score([CONTAINED], [(100, 400, 1, "c")])
        for p in ("P0", "P1", "P2"):
            self.assertEqual((r[p]["tp"], r[p]["fp"], r[p]["fn"]), (1, 0, 0), p)
        self.assertEqual(r["P2"]["tp_complete"], 1)
        r = _score([CONTAINED], [(130, 400, 1, "c")])  # wrong start
        for p in ("P0", "P1", "P2"):
            self.assertEqual((r[p]["tp"], r[p]["fp"], r[p]["fn"]), (0, 1, 1), p)
        self.assertEqual(r["P0"]["fp_classes"], {"b_start_error": 1})

    def test_cut5_gene(self):
        partial = (0, 300, 1, "p5")  # runs to the 5' edge, same stop
        complete_inner = (90, 300, 1, "c")  # complete call with an internal start, same stop
        r = _score([CUT5_PLUS], [partial])
        self.assertEqual((r["P0"]["tp"], r["P0"]["fp"], r["P0"]["fn"]), (0, 1, 0))  # partial = FP under P0
        self.assertEqual((r["P1"]["tp"], r["P1"]["fp"], r["P1"]["fn"], r["P1"]["dropped_partial"]), (0, 0, 0, 1))
        self.assertEqual((r["P2"]["tp"], r["P2"]["fp"], r["P2"]["fn"], r["P2"]["tp_cut5"]), (1, 0, 0, 1))
        r = _score([CUT5_PLUS], [complete_inner])
        self.assertEqual((r["P0"]["fp"], r["P1"]["fp"], r["P1"]["neutral"]), (1, 0, 1))  # P1: neutral
        self.assertEqual(r["P0"]["fp_classes"], {"a_cut_gene_same_stop": 1})
        self.assertEqual(r["P2"]["tp_cut5"], 1)  # any call with the same strand + stop
        r = _score([CUT5_PLUS], [])
        self.assertEqual((r["P0"]["fn"], r["P1"]["fn"], r["P2"]["fn"]), (0, 0, 1))  # only P2 counts cut genes

    def test_cut5_minus_strand(self):
        r = _score([CUT5_MINUS], [(700, 999, -1, "p5")])  # - p5: inside boundary = stop at 700 (forward left)
        self.assertEqual(r["P2"]["tp_cut5"], 1)
        r = _score([CUT5_MINUS], [(700, 999, -1, "p3")])  # a 3'-partial cannot match a 5'-cut gene
        self.assertEqual((r["P2"]["tp"], r["P2"]["fp"], r["P2"]["fp_p3"]), (0, 1, 1))

    def test_cut3_gene(self):
        r = _score([CUT3_PLUS], [(800, 1000, 1, "p3")])
        self.assertEqual((r["P0"]["fp"], r["P1"]["fp"], r["P1"]["fn"]), (1, 0, 0))
        self.assertEqual((r["P2"]["tp"], r["P2"]["tp_cut3"], r["P2"]["fp"]), (1, 1, 0))
        r = _score([CUT3_MINUS], [(0, 150, -1, "p3")])  # - p3: inside boundary = start at 150 (forward right)
        self.assertEqual(r["P2"]["tp_cut3"], 1)
        r = _score([CUT3_PLUS], [(800, 1000, 1, "p5")])  # wrong partial kind
        self.assertEqual((r["P2"]["tp"], r["P2"]["fp_p5"], r["P2"]["fn"]), (0, 1, 1))

    def test_spanning_gene_and_both_open_call(self):
        r = _score([SPANNING], [(0, 999, -1, "p53")])
        self.assertEqual((r["P0"]["fp"], r["P1"]["fp"], r["P1"]["dropped_partial"]), (1, 0, 1))
        self.assertEqual((r["P2"]["tp"], r["P2"]["fp"], r["P2"]["fn"], r["P2"]["neutral"]), (0, 0, 0, 1))
        self.assertEqual(r["P2"]["n_cut5"] + r["P2"]["n_cut3"] + r["P2"]["n_complete"], 0)

    def test_short_cut_gene_not_in_p2_truth(self):
        # < 90 bp inside: not truth, but a call matching it by the >= 90 bp rule is neutral, not FP
        r = _score([CUT5_SHORT], [(0, 50, 1, "p5")])
        self.assertEqual((r["P2"]["n_cut5"], r["P2"]["tp"], r["P2"]["fp"], r["P2"]["fn"]), (0, 0, 0, 0))
        self.assertEqual((r["P2"]["neutral"], r["P2"]["neutral_short_cut"]), (1, 1))
        r = _score([(-210, 89, 1)], [(20, 89, 1, "c")])  # complete call on the 5'-cut gene's stop: neutral too
        self.assertEqual((r["P2"]["tp"], r["P2"]["fp"], r["P2"]["neutral_short_cut"]), (0, 0, 1))
        r = _score([(-210, 90, 1)], [(0, 90, 1, "p5")])  # exactly 90 bp inside: truth, TP
        self.assertEqual((r["P2"]["n_cut5"], r["P2"]["tp"], r["P2"]["neutral_short_cut"]), (1, 1, 0))
        # 3'-cut with < 90 bp inside: matched on strand + start by 'c' / 'p3' (+ and - strand)
        r = _score([(950, 1300, 1)], [(950, 1000, 1, "p3")])
        self.assertEqual((r["P2"]["n_cut3"], r["P2"]["fp"], r["P2"]["neutral_short_cut"]), (0, 0, 1))
        r = _score([(-300, 60, -1)], [(0, 60, -1, "p3")])
        self.assertEqual((r["P2"]["fp"], r["P2"]["neutral_short_cut"]), (0, 1))
        # the wrong kind or the wrong inside boundary is still an FP
        r = _score([CUT5_SHORT], [(0, 50, 1, "p3")])
        self.assertEqual((r["P2"]["fp"], r["P2"]["neutral_short_cut"]), (1, 0))
        r = _score([CUT5_SHORT], [(0, 53, 1, "p5")])
        self.assertEqual((r["P2"]["fp"], r["P2"]["neutral_short_cut"]), (1, 0))
        # P0 / P1 are unchanged by the P2 rule
        r = _score([CUT5_SHORT], [(0, 50, 1, "p5")])
        self.assertEqual((r["P0"]["fp"], r["P1"]["fp"], r["P1"]["dropped_partial"]), (1, 0, 1))

    def test_p0_partial_call_never_tp(self):
        # a partial call whose coordinates equal a contained gene touching the edge is still an FP under P0
        r = _score([(0, 400, 1)], [(0, 400, 1, "p5")])
        self.assertEqual((r["P0"]["tp"], r["P0"]["fp"], r["P0"]["fn"]), (0, 1, 1))
        self.assertEqual(r["recall_by_gene_len"]["360-599"], dict(n=1, recall=0.0))
        r = _score([(0, 400, 1)], [(0, 400, 1, "c")])
        self.assertEqual((r["P0"]["tp"], r["P0"]["fp"], r["P0"]["fn"]), (1, 0, 0))

    def test_each_gene_and_call_match_once(self):
        r = _score([CUT5_PLUS], [(0, 300, 1, "p5"), (90, 300, 1, "c")])
        self.assertEqual((r["P2"]["tp"], r["P2"]["fp"]), (1, 1))
        r = _score([CONTAINED], [(100, 400, 1, "c"), (100, 400, 1, "c")])  # duplicates collapse
        self.assertEqual((r["P0"]["tp"], r["P0"]["fp"]), (1, 0))
        self.assertEqual((r["P2"]["tp"], r["P2"]["fp"]), (1, 0))

    def test_dedup_prefers_complete_call_order_independent(self):
        # a complete gene touching the 5' edge: a partial and a complete call on the same coordinates
        calls = [(0, 400, 1, "p5"), (0, 400, 1, "c")]
        for cl in (calls, calls[::-1]):
            r = _score([(0, 400, 1)], cl)
            for p in ("P0", "P1", "P2"):
                self.assertEqual((r[p]["tp"], r[p]["fp"], r[p]["fn"]), (1, 0, 0), (p, cl))
        self.assertEqual(
            S._dedup_calls([(5, 9, -1, "p53"), (1, 4, 1, "c"), (5, 9, -1, "p3")]), [(5, 9, -1, "p3"), (1, 4, 1, "c")]
        )

    def test_complete_call_can_match_cut3_on_start(self):
        r = _score([CUT3_PLUS], [(800, 990, 1, "c")])  # a "complete" call with the true start
        self.assertEqual(r["P2"]["tp_cut3"], 1)
        self.assertEqual(r["P1"]["fp"], 1)  # P1: not contained, no cut5 stop -> FP

    def test_mixed_fragment_prf(self):
        genes = [CONTAINED, CUT5_PLUS, CUT3_PLUS, SPANNING]
        calls = [(100, 400, 1, "c"), (0, 300, 1, "p5"), (800, 1000, 1, "p3"), (0, 999, -1, "p53"), (450, 600, -1, "c")]
        r = _score(genes, calls)
        self.assertEqual((r["P0"]["tp"], r["P0"]["fp"], r["P0"]["fn"]), (1, 4, 0))
        self.assertEqual((r["P1"]["tp"], r["P1"]["fp"], r["P1"]["fn"]), (1, 1, 0))
        self.assertEqual((r["P2"]["tp"], r["P2"]["fp"], r["P2"]["fn"]), (3, 1, 0))
        P, R, F = S.prf_from_counts(3, 1, 0)
        self.assertAlmostEqual(r["P2"]["F1"], F)
        self.assertEqual(r["recall_by_gene_len"]["240-359"]["n"], 1)
        self.assertEqual(r["P2_recall_cut_by_inside_len"]["150-239"]["n3"], 1)

    def test_fragment_offset(self):
        gi = {"g": S.GeneIndex({"c": {(5100, 5400, 1)}})}
        r = S.score([_frag(5000, 6000)], [[(100, 400, 1, "c")]], gi)
        self.assertEqual(r["P0"]["tp"], 1)

    def test_ignored_genes_are_neutral(self):
        ign = [(450, 700, 1)]
        r = _score([CONTAINED, (450, 700, 1)], [(100, 400, 1, "c"), (460, 700, 1, "c"), (500, 650, -1, "c")], ign=ign)
        self.assertEqual((r["P0"]["tp"], r["P0"]["fp"], r["P0"]["fn"]), (1, 1, 0))  # same-strand overlap neutral
        self.assertEqual([r[p]["neutral_ign"] for p in ("P0", "P1", "P2")], [1, 1, 1])
        self.assertEqual(r["P2"]["n_complete"], 1)

    def test_ignored_gene_does_not_hide_an_exact_call(self):
        # a scoreable gene overlapping an ignored one (4 bp, same strand) keeps its exact call as a TP; an unmatched
        # call overlapping the ignored gene is still neutral
        ign = [(100, 400, 1)]
        genes = [(100, 400, 1), (396, 700, 1)]
        for calls, want, neutral in (
            ([(396, 700, 1, "c")], (1, 0, 0), 0),
            ([(396, 700, 1, "c"), (130, 400, 1, "c")], (1, 0, 0), 1),
            ([(399, 700, 1, "c")], (0, 0, 1), 1),  # wrong start on the scoreable gene: neutral call, missed gene
        ):
            r = _score(genes, calls, ign=ign)
            for p in ("P0", "P1", "P2"):
                self.assertEqual((r[p]["tp"], r[p]["fp"], r[p]["fn"]), want, (calls, p))
                self.assertEqual(r[p]["neutral_ign"], neutral, (calls, p))
        # P2 cut genes next to an ignored gene: matched first too
        r = _score([(-200, 300, 1), (250, 600, 1)], [(0, 300, 1, "p5")], ign=[(250, 600, 1)])
        self.assertEqual((r["P2"]["tp"], r["P2"]["fp"], r["P2"]["neutral_ign"]), (1, 0, 0))

    def test_score_one_and_score_contigs(self):
        gi = {"g": S.GeneIndex({"c": {CONTAINED}})}
        self.assertEqual(S.score_one(_frag(), [(100, 400, 1, "c")], gi)["P0"], (1, 0, 0))
        r = S.score_contigs(
            {"c1": 1000, "c2": 500}, {"c1": [(100, 400, 1, "c")]}, {"c1": [CONTAINED, CUT3_PLUS], "c2": [(10, 400, -1)]}
        )
        self.assertEqual((r["P2"]["tp"], r["P2"]["fn"]), (1, 2))


class ReaderTests(unittest.TestCase):
    def test_kind_mapping(self):
        self.assertEqual(S.kind_from_partial(1, "10"), "p5")
        self.assertEqual(S.kind_from_partial(1, "01"), "p3")
        self.assertEqual(S.kind_from_partial(-1, "01"), "p5")
        self.assertEqual(S.kind_from_partial(-1, "10"), "p3")
        self.assertEqual(S.kind_from_partial(-1, "11"), "p53")
        self.assertEqual(S.kind_from_partial(1, None), "c")
        for (st, k), p in S.PARTIAL_FROM_KIND.items():
            self.assertEqual(S.kind_from_partial(st, p), k)

    def test_read_gff_tsv_dump(self):
        with tempfile.TemporaryDirectory() as tmp:
            gff = os.path.join(tmp, "x.gff3")
            with open(gff, "w") as fh:
                fh.write("##gff-version 3\n")
                fh.write("c1\tDGF\tCDS\t101\t400\t900\t+\t0\tID=gene_1;score=0.9;frame=2\n")
                fh.write("c1\tDGF\tCDS\t1\t300\t800\t+\t0\tID=gene_2;score=0.8;frame=0;partial=10\n")
                fh.write("c2\tDGF\tCDS\t701\t999\t800\t-\t0\tID=gene_3;score=0.8;frame=0;partial=01\n")
                fh.write("c2\tDGF\tregion\t1\t999\t.\t+\t.\tID=r\n")
            self.assertEqual(
                S.read_calls(gff), {"c1": [(100, 400, 1, "c"), (0, 300, 1, "p5")], "c2": [(700, 999, -1, "p5")]}
            )
            tsv = os.path.join(tmp, "x.tsv")
            with open(tsv, "w") as fh:
                fh.write("sequence_id\tstart\tstop\tstrand\tpartial\n")
                fh.write("c1\t801\t1000\t+\t01\n")
                fh.write("c1\t1\t999\t-\t11\n")
            self.assertEqual(S.read_calls(tsv, half_open=False), {"c1": [(800, 1000, 1, "p3"), (0, 999, -1, "p53")]})
            self.assertEqual(S.read_calls(tsv, half_open=True), {"c1": [(801, 1000, 1, "p3"), (1, 999, -1, "p53")]})
            with self.assertRaises(ValueError):  # TSV/CSV: the coordinate convention must be explicit
                S.read_calls(tsv)
            dump = os.path.join(tmp, "d.jsonl.gz")
            with gzip.open(dump, "wt") as fh:
                fh.write(json.dumps(dict(format="dgf-v3-dump", version=1)) + "\n")
                fh.write(json.dumps(dict(id="c1", len=1000, calls=[[0, 300, 1, "p5", 0.9]])) + "\n")
            self.assertEqual(S.read_calls(dump), {"c1": [(0, 300, 1, "p5")]})

    def test_read_dgf_writer_tsv_csv(self):
        """Round trip through the DGF writers: library default 0-based half-open, ``coords='closed'`` 1-based."""
        import pandas as pd

        from gene_finder.inference.output_writers import write_csv, write_tsv

        df = pd.DataFrame(
            dict(
                sequence_id=["c1", "c1"],
                start=[100, 0],
                stop=[400, 300],
                strand=["+", "-"],
                score=[0.9, 0.8],
                length=[300, 300],
                frame=[1, 0],
                partial=["00", "10"],
            )
        )
        want = {"c1": [(100, 400, 1, "c"), (0, 300, -1, "p3")]}
        with tempfile.TemporaryDirectory() as tmp:
            for writer, ext in ((write_tsv, "tsv"), (write_csv, "csv")):
                p = os.path.join(tmp, f"ho.{ext}")
                writer(df, p)
                self.assertEqual(S.read_calls(p, fmt="tsv", half_open=True), want, ext)
                p = os.path.join(tmp, f"cl.{ext}")
                writer(df, p, coords="closed")
                self.assertEqual(S.read_calls(p, fmt="tsv", half_open=False), want, ext)


if __name__ == "__main__":
    unittest.main()
