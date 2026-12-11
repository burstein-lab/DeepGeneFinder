"""Partial genes: self-contained unit tests of the core (synthetic bundles and sequences, no data needed)."""

import json
import os
import tempfile
import unittest

import numpy as np

from gene_finder.inference.post_processing.partial_genes import assets as A
from gene_finder.inference.post_processing.partial_genes import candidates as CA
from gene_finder.inference.post_processing.partial_genes import core as V
from gene_finder.utils.hashing import sha256_file

PARAMS = dict(dc=0.0, tp3=0.5, use_p3=True, s53=1.0, t53=0.3, lock_min_len=20000, tp5=0.4, s5=1.5)
THR = [0.7415, 0.6938, 0.6462, 0.5746, 0.4792]


def _stump(n_features, feature, threshold, left_value, right_value, baseline=0.0):
    return dict(
        baseline=baseline,
        n_features=n_features,
        link="sigmoid",
        trees=[
            dict(
                feature=[feature, 0, 0],
                threshold=[threshold, 0.0, 0.0],
                missing_left=[1, 0, 0],
                left=[1, 0, 0],
                right=[2, 0, 0],
                is_leaf=[0, 1, 1],
                value=[0.0, left_value, right_value],
            )
        ],
    )


def _tiny_bundle_dir(tmp, params=None, hex_q=None):
    """A complete, loadable bundle with hand-made stumps (open5 / open3 / both_open)."""
    rng = np.random.default_rng(0)
    q = hex_q if hex_q is not None else rng.integers(-(1 << 24), 1 << 24, size=(3, 4096)).astype(np.int32)
    ht = A.HexTable(np.array([0.3, 0.5, 0.7]), q)
    hp = os.path.join(tmp, A.DEFAULT_HEX_NAME)
    ht.save(hp)
    d = dict(
        format=A.BUNDLE_FORMAT,
        version=A.BUNDLE_VERSION,
        base_model="toy",
        checkpoint="toy.pt",
        engine_sidecar=None,
        hexamer_table=A.DEFAULT_HEX_NAME,
        hexamer_table_sha256=sha256_file(hp),
        hexamer_scale_log2=24,
        params=dict(PARAMS if params is None else params),
        length_edges=list(V.DEFAULT_LENGTH_EDGES),
        length_thresholds=THR,
        constants=dict(
            MINLEN=90,
            MIN_INSIDE=90,
            OVL_COMP=60,
            WIS_BUDGET=60,
            NO_ROW_SCORE=-0.1,
            NO_ROW_RELPOS=-1.0,
            N_START_MIN_DIST=90,
        ),
        codons=dict(
            starts=["ATG", "GTG", "TTG"], stops={"11": ["TAA", "TAG", "TGA"], "4": ["TAA", "TAG"], "25": ["TAA", "TAG"]}
        ),
        features=dict(open5=V.F5_NAMES, open3=V.F3_NAMES, both_open=V.FF_NAMES),
        models=dict(
            open5=_stump(16, 0, 150.0, -2.0, 2.0),
            open3=_stump(12, 11, 0.5, -2.0, 2.0),
            both_open=_stump(8, 0, 200.0, -2.0, 2.0),
        ),
        provenance={},
    )
    bp = os.path.join(tmp, "v3_bundle.json")
    A.write_bundle(bp, d)
    return bp


def _naive_orfs(seq, min_len=90):
    """Longest-ORF-per-stop complete candidates (enough for unit tests; production uses the ORF finder)."""
    out = []
    n = len(seq)
    for st, o in ((1, seq), (-1, V.revcomp(seq))):
        for f in range(3):
            start = None
            for p in range(f, n - 2, 3):
                c = o[p : p + 3]
                if start is None and c in ("ATG", "GTG", "TTG"):
                    start = p
                elif c in ("TAA", "TAG", "TGA"):
                    if start is not None and p + 3 - start >= min_len:
                        out.append((start, p + 3, 1) if st == 1 else (n - p - 3, n - start, -1))
                    start = None
    return out


def _rand_seq(n, seed):
    return "".join(np.random.default_rng(seed).choice(list("ACGT"), n))


class SequenceHelpersTests(unittest.TestCase):
    def test_revcomp_keeps_non_acgt(self):
        self.assertEqual(V.revcomp("ACGTN-"), "-NACGT")

    def test_hex_track_ids_and_invalid(self):
        t = V.hex_track("AAAAAACGTNAAAAAA")
        self.assertEqual(len(t), 16 - 5)
        self.assertEqual(t[0], 0)  # AAAAAA
        self.assertEqual(t[1], 1)  # AAAAAC
        self.assertTrue(all(t[i] == -1 for i in range(4, 10)))  # every hexamer covering the N
        self.assertEqual(len(V.hex_track("ACGTA")), 0)

    def test_codon_sets_follow_genetic_code(self):
        s11, st11 = V.codon_sets(11)
        s4, st4 = V.codon_sets(4)
        self.assertEqual(st11, frozenset({"TAA", "TAG", "TGA"}))
        self.assertEqual(st4, frozenset({"TAA", "TAG"}))
        self.assertEqual(V.codon_sets(25)[1], st4)
        self.assertEqual(s11, s4)
        self.assertEqual(s11, frozenset({"ATG", "GTG", "TTG"}))
        with self.assertRaises(ValueError):
            V.codon_sets(1)

    def test_len_bin(self):
        self.assertEqual(
            [V.len_bin(x) for x in (0, 149, 150, 239, 240, 359, 360, 599, 600, 10**7)], [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
        )


class GroupsFramesCandidatesTests(unittest.TestCase):
    def test_open_group_and_table4_readthrough(self):
        seq = "AAA" * 10 + "TGA" + "AAA" * 30 + "TAA" + "CCC" * 20
        g11 = [g for g in V.open_groups(V.Contig(seq, None, 11)) if g[0] == 1 and g[1] == 0]
        g4 = [g for g in V.open_groups(V.Contig(seq, None, 4)) if g[0] == 1 and g[1] == 0]
        self.assertEqual(g11, [])  # TGA at 30 -> end 33 < MIN_INSIDE
        self.assertEqual(g4, [(1, 0, 126, 0, 126)])  # table 4 reads TGA through, stops at TAA

    def test_reverse_group_coordinates(self):
        fwd = "AAA" * 50 + "TTA" + "CCC" * 10  # TTA on + = TAA on - (oriented)
        n = len(fwd)
        ctg = V.Contig(fwd, None, 11)
        for st, f, end, lo, hi in V.open_groups(ctg):
            if st == -1:
                self.assertEqual((lo, hi), (n - end, n - f))
                self.assertTrue(ctg.is_stop(-1, end - 3))

    def test_full_frame_needs_no_stop(self):
        seq = "GCA" * 40  # no stop on + in frame 0 (GCA), check the frame list is consistent
        ctg = V.Contig(seq, None, 11)
        full, XF = V.full_frames(V.Contig(seq, A.HexTable(np.array([0.5]), np.zeros((1, 4096), np.int32)), 11), [])
        self.assertIn((0, 120, 1), full)
        self.assertEqual(XF.shape, (len(full), 8))
        for lo, hi, st in full:
            o = ctg.o[st]
            olo = lo if st == 1 else len(seq) - hi
            ohi = hi if st == 1 else len(seq) - lo
            self.assertFalse(any(o[p : p + 3] in ctg.stops for p in range(olo, ohi - 2, 3)))
            self.assertEqual(XF[full.index((lo, hi, st)), 7], V.NO_ROW_SCORE)

    def test_open3_candidates(self):
        seq = "CCC" * 10 + "ATG" + "AAA" * 40
        c = CA.open3_candidates(seq, 11)
        self.assertIn((30, 153, 1), c)
        n = len(seq)
        o = {1: seq, -1: V.revcomp(seq)}
        _, stops = V.codon_sets(11)
        for a, b, st in c:
            so, eo = (a, b) if st == 1 else (n - b, n - a)
            self.assertIn(o[st][so : so + 3], ("ATG", "GTG", "TTG"))
            self.assertGreaterEqual(eo - so, V.MINLEN)
            self.assertLess(n - eo, 3)  # runs to the frame-aligned 3' edge
            self.assertFalse(any(o[st][p : p + 3] in stops for p in range(so, eo, 3)))

    def test_open3_candidates_table_aware(self):
        seq = "CCC" * 10 + "ATG" + "AAA" * 10 + "TGA" + "AAA" * 30
        self.assertNotIn((30, len(seq), 1), CA.open3_candidates(seq, 11))
        self.assertIn((30, len(seq), 1), CA.open3_candidates(seq, 4))

    def test_open3_orf_data_and_split_rows(self):
        seqs = ["CCC" * 10 + "ATG" + "AAA" * 40, "GGG" * 40]
        od = CA.open3_orf_data(seqs, 11)
        self.assertEqual(od.shape[1], 4)
        self.assertTrue((od[:, 0] == 0).any())
        keys = {tuple(int(x) for x in r) for r in od}
        positions = [(10, 160), (13, 160), (30, 153)]
        seq_ids = [0, 0, 0]
        strands = [1, 1, 1]
        scores = [0.2, 0.7, 0.9]
        rows = CA.split_rows(positions, seq_ids, strands, scores, keys, 2)
        C, P3 = rows[0]
        self.assertEqual(C.tolist(), [[13, 160, 1, 0.7]])  # argmax per (strand, stop)
        self.assertEqual(P3[:, :3].tolist(), [[30, 153, 1]])
        self.assertEqual(rows[1][0].shape, (0, 4))


class AssetsTests(unittest.TestCase):
    def test_hextable_roundtrip_and_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = np.random.default_rng(1).normal(size=(2, 4096)).astype(np.float32)
            ht = A.HexTable.from_float_tables([0.25, 0.75], t)
            self.assertLessEqual(np.abs(ht.q / 2.0**24 - t).max(), 2.0**-25 + 1e-12)
            p = os.path.join(tmp, "h.bin")
            ht.save(p)
            back = A.HexTable.load(p)
            self.assertTrue(np.array_equal(back.q, ht.q) and np.array_equal(back.grid, ht.grid))
            self.assertEqual(os.path.getsize(p), 24 + 8 * 2 + 4 * 2 * 4096)
            self.assertTrue(np.array_equal(back.row(0.5), back.q[0]))  # exact tie -> first minimum
            self.assertTrue(np.array_equal(back.row(0.51), back.q[1]))
            with open(p, "r+b") as fh:
                fh.write(b"XXXXXXXX")
            with self.assertRaises(ValueError):
                A.HexTable.load(p)

    def test_forest_matches_sklearn(self):
        try:
            from sklearn.ensemble import HistGradientBoostingClassifier
        except ImportError:  # pragma: no cover
            self.skipTest("sklearn missing")
        rng = np.random.default_rng(0)
        X = rng.normal(size=(600, 5))
        y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(scale=0.5, size=600) > 0).astype(int)
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=2):
            m = HistGradientBoostingClassifier(max_iter=30, random_state=0).fit(X, y)
        f = A.Forest(json.loads(json.dumps(A.export_forest(m))))
        self.assertTrue(np.array_equal(f.raw(X), m._raw_predict(X).ravel()))
        self.assertTrue(np.array_equal(f.proba(X), m.predict_proba(X)[:, 1]))

    def test_bundle_load_verify_and_versioning(self):
        with tempfile.TemporaryDirectory() as tmp:
            bp = _tiny_bundle_dir(tmp)
            B = A.PartialGeneBundle.load(bp)
            self.assertEqual(B.params, PARAMS)
            self.assertEqual(B.thr_bins, THR)
            self.assertTrue(B.supports_table(11) and B.supports_table(4) and not B.supports_table(1))
            self.assertTrue(
                B.check_length_thresholds([(150, 0.7415), (240, 0.6938), (360, 0.6462), (600, 0.5746), (None, 0.4792)])
            )
            with self.assertLogs(A.logger, "WARNING"):
                self.assertFalse(B.check_length_thresholds([0.5] * 5))
            self.assertTrue(B.check_length_thresholds(THR))  # plain thresholds: nothing to compare the edges with
            for edges in ((150, 241, 360, 600, None), (150, 240, 360, 600, 10**9), (None, 240, 360, 600, None)):
                with self.assertLogs(A.logger, "WARNING"):  # same thresholds, other bin edges
                    self.assertFalse(B.check_length_thresholds(list(zip(edges, THR))))
            info = B.info()
            self.assertEqual(info["bundle_sha256"], sha256_file(bp))
            self.assertEqual(info["hexamer_table_sha256"], sha256_file(os.path.join(tmp, A.DEFAULT_HEX_NAME)))
            # tampered hexamer table -> refused
            hp = os.path.join(tmp, A.DEFAULT_HEX_NAME)
            ht = A.HexTable.load(hp)
            ht.q[0, 0] += 1
            ht.save(hp)
            with self.assertRaises(ValueError):
                A.PartialGeneBundle.load(bp)
            A.PartialGeneBundle.load(bp, verify=False)
            with open(bp) as fh:
                d = json.load(fh)
            d["version"] = 2
            with open(bp, "w") as fh:
                json.dump(d, fh)
            with self.assertRaises(ValueError):
                A.PartialGeneBundle.load(bp, verify=False)

    def test_bundle_constants_checked(self):
        for key in ("MINLEN", "N_START_MIN_DIST"):
            with tempfile.TemporaryDirectory() as tmp:
                bp = _tiny_bundle_dir(tmp)
                with open(bp) as fh:
                    d = json.load(fh)
                d["constants"][key] = 60
                with open(bp, "w") as fh:
                    json.dump(d, fh)
                with self.assertRaisesRegex(ValueError, key):
                    A.PartialGeneBundle.load(bp, verify=False)

    def test_bundle_path_convention(self):
        self.assertEqual(A.assets_dir_for_checkpoint("/m/lean_cl1_edge.pt"), "/m/lean_cl1_edge.partial")
        self.assertEqual(A.bundle_path_for_checkpoint("/m/lean_cl1_edge.pt"), "/m/lean_cl1_edge.partial/v3_bundle.json")


class CallLogicTests(unittest.TestCase):
    def _q(self, n, C, P3=()):
        return V.Prepared(n, C, P3, THR)

    def test_strong_complete_stays_complete(self):
        q = self._q(1000, [[150, 300, 1, 0.9]])
        calls, info = V.decide_calls(q, [(1, 0, 300, 0, 300)], [0.99], None, [], [], PARAMS)
        self.assertEqual(calls, [(150, 300, 1, "c")])
        self.assertFalse(info["changed"])

    def test_weak_complete_replaced_by_p5(self):
        q = self._q(1000, [[150, 300, 1, 0.2]])
        calls, info = V.decide_calls(q, [(1, 0, 300, 0, 300)], [0.9], None, [], [], PARAMS)
        self.assertEqual(calls, [(0, 300, 1, "p5")])
        self.assertTrue(info["changed"])
        calls, _ = V.decide_calls(q, [(1, 0, 300, 0, 300)], [0.3], None, [], [], PARAMS)  # below tp5: nothing
        self.assertEqual(calls, [])

    def test_group_without_row_appends(self):
        q = self._q(1000, [[500, 800, 1, 0.9]])
        # p5 (600, 999) overlaps the complete by 200 bp; weight 1.5*0.41*399 < 0.9*300 -> WIS keeps the complete
        calls, _ = V.decide_calls(q, [(-1, 1, 400, 600, 999)], [0.41], None, [], [], PARAMS)
        self.assertEqual(calls, [(500, 800, 1, "c")])
        calls, _ = V.decide_calls(q, [(-1, 1, 400, 600, 999)], [0.9], None, [], [], PARAMS)  # heavier p5 wins
        self.assertEqual(calls, [(600, 999, -1, "p5")])
        calls, _ = V.decide_calls(q, [(-1, 1, 150, 850, 999)], [0.8], None, [], [], PARAMS)  # no conflict: both
        self.assertEqual(calls, [(500, 800, 1, "c"), (850, 999, -1, "p5")])

    def test_p3_and_p53(self):
        P3 = [[700, 999, 1, 0.3]]
        q = self._q(999, [], P3)
        calls, _ = V.decide_calls(q, [], [], np.array([0.6]), [], [], PARAMS)
        self.assertEqual(calls, [(700, 999, 1, "p3")])
        calls, _ = V.decide_calls(q, [], [], np.array([0.4]), [], [], PARAMS)
        self.assertEqual(calls, [])
        calls, _ = V.decide_calls(q, [], [], np.array([0.6]), [], [], dict(PARAMS, use_p3=False))  # raw 0.3 < tp3
        self.assertEqual(calls, [])
        q = self._q(999, [])
        calls, _ = V.decide_calls(q, [], [], None, [(0, 999, -1)], [0.5], PARAMS)
        self.assertEqual(calls, [(0, 999, -1, "p53")])
        calls, _ = V.decide_calls(q, [], [], None, [(0, 999, -1)], [0.5], dict(PARAMS, s53=0.0))
        self.assertEqual(calls, [])

    def test_unchanged_reuses_engine_keep0(self):
        C = [[0, 300, 1, 0.9], [250, 600, -1, 0.95]]
        q = V.Prepared(5000, C, [], THR, keep0=np.array([True, True]))  # engine kept both (e.g. other tie order)
        calls, info = V.decide_calls(q, [], [], None, [], [], PARAMS)
        self.assertFalse(info["changed"])
        self.assertEqual(calls, [(0, 300, 1, "c"), (250, 600, -1, "c")])

    def test_lock_mode_keeps_engine_complete_and_adds_non_conflicting(self):
        n = 30000
        C = [[1000, 1300, 1, 0.2], [5000, 6000, 1, 0.9]]
        q = V.Prepared(n, C, [[29000, 30000, 1, 0.9]], THR)
        groups = [(1, 0, 1300, 0, 1300)]
        calls, info = V.decide_calls(q, groups, [0.95], np.array([0.9]), [], [], PARAMS)
        self.assertTrue(info["lock"])
        self.assertEqual(calls, [(5000, 6000, 1, "c"), (0, 1300, 1, "p5"), (29000, 30000, 1, "p3")])
        # engine complete calls (e.g. re-ranked) are authoritative; overlapping partials are dropped
        eng = [(100, 1250, 1)]
        calls, _ = V.decide_calls(q, groups, [0.95], np.array([0.9]), [], [], PARAMS, engine_complete=eng)
        self.assertEqual(calls, [(100, 1250, 1, "c"), (29000, 30000, 1, "p3")])
        # a short re-ranked contig is locked too
        q2 = V.Prepared(5000, [[1000, 1300, 1, 0.2]], [], THR)
        _, info = V.decide_calls(q2, groups, [0.95], None, [], [], PARAMS, engine_complete=[], reranked=True)
        self.assertTrue(info["lock"])

    def test_wis_stable_ties(self):
        keep = V.wis_keep([0, 0], [300, 300], [1.0, 1.0])
        self.assertEqual(keep.tolist(), [True, False])  # identical rows: the first (row order) wins

    def test_wis_keep_is_the_shared_wis(self):
        from gene_finder.inference.post_processing.wis import apply_wis

        rng = np.random.default_rng(5)
        for _ in range(50):
            n = int(rng.integers(1, 80))
            lo = rng.integers(0, 4000, n)
            hi = lo + rng.integers(90, 1200, n)
            w = rng.choice([1.0, 2.0], n) if n % 2 else rng.random(n) * 900
            ref = apply_wis(lo, hi, w, np.zeros(n, np.int64), overlap_budget=V.WIS_BUDGET, weight_fn="score")
            self.assertEqual(V.wis_keep(lo, hi, w).tolist(), ref.tolist())

    def test_partial_call_flags(self):
        self.assertEqual(V.PartialCall(0, 300, 1, "p5", 0.9).partial, "10")
        self.assertEqual(V.PartialCall(0, 300, 1, "p3", 0.9).partial, "01")
        self.assertEqual(V.PartialCall(0, 300, -1, "p5", 0.9).partial, "01")
        self.assertEqual(V.PartialCall(0, 300, -1, "p3", 0.9).partial, "10")
        self.assertEqual(V.PartialCall(0, 300, -1, "p53", 0.9).partial, "11")
        c = V.PartialCall(4, 304, -1, "c", 0.9)
        self.assertEqual((c.partial, c.is_partial, c.open5, c.open3), ("00", False, False, False))
        self.assertEqual(c.frame(1000), (1000 - 304) % 3)
        self.assertTrue(V.PartialCall(0, 300, 1, "p53", 0.5).open5 and V.PartialCall(0, 300, 1, "p53", 0.5).open3)


class CallerTests(unittest.TestCase):
    def test_call_many_equals_call_contig_and_disabled_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            B = A.PartialGeneBundle.load(_tiny_bundle_dir(tmp))
            cal = V.PartialGeneCaller(B)
            items = []
            for k in range(6):
                seq = _rand_seq(900 + 150 * k, k)
                o3 = CA.open3_candidates(seq)
                C = [[a, b, st, 0.1 * (j % 10)] for j, (a, b, st) in enumerate(_naive_orfs(seq))]
                P3 = [[a, b, st, 0.33 + 0.1 * j] for j, (a, b, st) in enumerate(o3[:3])]
                items.append(dict(seq=seq, C=C, P3=P3, table=11))
            batch = cal.call_many(items)
            for it, (calls, det) in zip(items, batch):
                single, det1 = cal.call_contig(it["seq"], it["C"], it["P3"], table=11)
                self.assertEqual(calls, single)
                for k in ("p5", "p3", "pfull"):
                    self.assertTrue(np.array_equal(det[k], det1[k]))
            calls, det = cal.call_contig(items[0]["seq"], [[0, 300, 1, 0.9]], [], table=2)
            self.assertTrue(det["disabled"])
            self.assertEqual([(c.start, c.stop, c.kind) for c in calls], [(0, 300, "c")])


class FrozenConstantsAgree(unittest.TestCase):
    """partial_genes.core keeps frozen copies of the pipeline's WIS budget and candidate floor: pin them."""

    def test_wis_budget_matches_the_pipeline(self):
        from gene_finder.inference.post_processing.wis import DEFAULT_WIS_OVERLAP_BUDGET

        self.assertEqual(V.WIS_BUDGET, DEFAULT_WIS_OVERLAP_BUDGET)
        self.assertEqual(V.OVL_COMP, DEFAULT_WIS_OVERLAP_BUDGET)

    def test_minlen_matches_the_candidate_floor(self):
        from gene_finder.preprocess.candidate_windows import MINLEN

        self.assertEqual(V.MINLEN, MINLEN)


if __name__ == "__main__":
    unittest.main()
