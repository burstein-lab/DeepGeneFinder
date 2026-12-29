"""Tests for length-conditional thresholds + genome-wide WIS post-processing."""

import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from gene_finder.inference.post_processing import (
    apply_length_conditional_threshold,
    apply_wis,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DGF_INFER_BIN = os.path.join(REPO_ROOT, "gene_finder_cpp", "build", "dgf_infer")


class TestLengthConditionalThreshold(unittest.TestCase):
    TEST_BINS = [(150, 0.80), (300, 0.60), (None, 0.20)]

    def test_filters_each_bucket(self):
        # tiny <150: needs >=0.80; short <300: >=0.60; long >=300: >=0.20
        scores = np.array([0.79, 0.81, 0.59, 0.61, 0.19, 0.21], dtype=np.float64)
        lengths = np.array([100, 100, 200, 200, 500, 500], dtype=np.int64)
        keep = apply_length_conditional_threshold(scores, lengths, self.TEST_BINS)
        np.testing.assert_array_equal(keep, [False, True, False, True, False, True])

    def test_boundary_values(self):
        # Exactly 150 -> uses the SHORT bucket (since 150 < 300 but not < 150).
        scores = np.array([0.79, 0.59, 0.59, 0.20], dtype=np.float64)
        lengths = np.array([149, 150, 299, 300], dtype=np.int64)
        keep = apply_length_conditional_threshold(scores, lengths, self.TEST_BINS)
        # 149bp@0.79: tiny bucket needs 0.80 -> drop
        # 150bp@0.59: short bucket needs 0.60 -> drop
        # 299bp@0.59: short bucket needs 0.60 -> drop
        # 300bp@0.20: long bucket needs 0.20 -> keep
        np.testing.assert_array_equal(keep, [False, False, False, True])

    def test_empty_input(self):
        keep = apply_length_conditional_threshold(np.empty(0), np.empty(0, dtype=np.int64), self.TEST_BINS)
        self.assertEqual(keep.shape, (0,))

    def test_only_last_bin_can_have_none(self):
        with self.assertRaises(ValueError):
            apply_length_conditional_threshold(
                np.array([0.5]),
                np.array([100]),
                [(None, 0.50), (300, 0.60)],
            )

    def test_empty_bins_rejected(self):
        with self.assertRaises(ValueError):
            apply_length_conditional_threshold(np.array([0.5]), np.array([100]), [])

    def test_non_monotonic_bins_rejected(self):
        scores = np.array([0.5])
        lengths = np.array([100])
        # duplicate boundary
        with self.assertRaises(ValueError):
            apply_length_conditional_threshold(scores, lengths, [(150, 0.80), (150, 0.60), (None, 0.20)])
        # decreasing boundary
        with self.assertRaises(ValueError):
            apply_length_conditional_threshold(scores, lengths, [(300, 0.80), (150, 0.60), (None, 0.20)])


class TestWIS(unittest.TestCase):
    def test_simple_overlap_picks_highest_weight(self):
        # Three nested ORFs on the same sequence; only one survives.
        starts = np.array([100, 110, 120], dtype=np.int64)
        stops = np.array([400, 410, 420], dtype=np.int64)
        scores = np.array([0.8, 0.9, 0.7], dtype=np.float64)
        seq_ids = np.array([0, 0, 0])
        keep = apply_wis(starts, stops, scores, seq_ids, overlap_budget=0)
        # All three overlap; weight = score x length, all lengths = 300.
        # Highest score (0.9) wins.
        np.testing.assert_array_equal(keep, [False, True, False])

    def test_non_overlapping_all_kept(self):
        starts = np.array([0, 500, 1000], dtype=np.int64)
        stops = np.array([300, 800, 1300], dtype=np.int64)
        scores = np.array([0.5, 0.5, 0.5], dtype=np.float64)
        seq_ids = np.array([0, 0, 0])
        keep = apply_wis(starts, stops, scores, seq_ids, overlap_budget=0)
        np.testing.assert_array_equal(keep, [True, True, True])

    def test_overlap_budget_allows_short_overlap(self):
        # Two ORFs overlapping by exactly 30 bp.
        starts = np.array([0, 270], dtype=np.int64)
        stops = np.array([300, 570], dtype=np.int64)
        scores = np.array([0.5, 0.5], dtype=np.float64)
        seq_ids = np.array([0, 0])
        keep_strict = apply_wis(starts, stops, scores, seq_ids, overlap_budget=0)
        keep_lax = apply_wis(starts, stops, scores, seq_ids, overlap_budget=30)
        # Strict: 30bp overlap exceeds 0 -> only one kept.
        self.assertEqual(keep_strict.sum(), 1)
        # Lax: budget=30 lets the j-array find the prior interval -> both kept.
        np.testing.assert_array_equal(keep_lax, [True, True])

    def test_per_genome_partition(self):
        # Same coords on two contigs - they shouldn't compete.
        starts = np.array([100, 100], dtype=np.int64)
        stops = np.array([400, 400], dtype=np.int64)
        scores = np.array([0.5, 0.5], dtype=np.float64)
        seq_ids = np.array([0, 1])
        keep = apply_wis(starts, stops, scores, seq_ids, overlap_budget=0)
        np.testing.assert_array_equal(keep, [True, True])

    def test_cross_strand_picks_one(self):
        # Same genomic interval on both strands - cross-strand competition
        # picks the higher score; per-strand keeps both.
        starts = np.array([100, 100], dtype=np.int64)
        stops = np.array([400, 400], dtype=np.int64)
        scores = np.array([0.7, 0.9], dtype=np.float64)
        seq_ids = np.array([0, 0])
        strands = np.array([1, -1])
        keep_cross = apply_wis(
            starts,
            stops,
            scores,
            seq_ids,
            strands=strands,
            overlap_budget=0,
            cross_strand=True,
        )
        keep_per = apply_wis(
            starts,
            stops,
            scores,
            seq_ids,
            strands=strands,
            overlap_budget=0,
            cross_strand=False,
        )
        np.testing.assert_array_equal(keep_cross, [False, True])
        np.testing.assert_array_equal(keep_per, [True, True])

    def test_weight_fn_score(self):
        # With weight=score, the longest interval does not win automatically.
        starts = np.array([100, 110], dtype=np.int64)
        stops = np.array([400, 200], dtype=np.int64)  # second one is much shorter
        scores = np.array([0.7, 0.95], dtype=np.float64)
        seq_ids = np.array([0, 0])
        keep_sl = apply_wis(starts, stops, scores, seq_ids, weight_fn="score_x_length", overlap_budget=0)
        keep_s = apply_wis(starts, stops, scores, seq_ids, weight_fn="score", overlap_budget=0)
        # score_x_length: 0.7 * 300 = 210 vs 0.95 * 90 = 85.5 -> first wins.
        np.testing.assert_array_equal(keep_sl, [True, False])
        # score-only: 0.95 > 0.7 -> second wins.
        np.testing.assert_array_equal(keep_s, [False, True])

    def test_weight_fn_invalid_rejected(self):
        with self.assertRaises(ValueError):
            apply_wis(
                np.array([0]),
                np.array([100]),
                np.array([0.5]),
                np.array([0]),
                weight_fn="bogus",
            )

    def test_empty_input(self):
        keep = apply_wis(
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0),
            np.empty(0, dtype=np.int64),
        )
        self.assertEqual(keep.shape, (0,))

    def test_per_strand_requires_strands_arg(self):
        with self.assertRaises(ValueError):
            apply_wis(
                np.array([0]),
                np.array([100]),
                np.array([0.5]),
                np.array([0]),
                strands=None,
                cross_strand=False,
            )


class TestWISReferenceParity(unittest.TestCase):
    """Cross-check the vectorized WIS against a straightforward per-group reference DP (``ref_wis`` below)."""

    def test_matches_reference_on_synthetic(self):
        # Generate a non-trivial test case: 50 overlapping ORFs across two contigs.
        rng = np.random.default_rng(seed=42)
        n_per_seq = 25
        n = 2 * n_per_seq
        starts = np.concatenate(
            [
                rng.integers(0, 5000, size=n_per_seq),
                rng.integers(0, 5000, size=n_per_seq),
            ]
        ).astype(np.int64)
        lengths = rng.integers(150, 1500, size=n).astype(np.int64)
        stops = starts + lengths
        scores = rng.uniform(0.2, 0.99, size=n).astype(np.float64)
        seq_ids = np.array([0] * n_per_seq + [1] * n_per_seq)

        # Run our implementation.
        keep_ours = apply_wis(starts, stops, scores, seq_ids, overlap_budget=30)

        # Reference WIS implementation.
        def ref_wis(s, e, sc, sid, budget):
            keep = np.zeros(len(s), dtype=bool)
            for sq in np.unique(sid):
                idx = np.where(sid == sq)[0]
                g_min = np.minimum(s[idx], e[idx])
                g_max = np.maximum(s[idx], e[idx])
                w = sc[idx] * (g_max - g_min)
                order = np.lexsort((g_min, g_max))
                ordered = idx[order]
                gm = g_min[order]
                gx = g_max[order]
                ww = w[order]
                m = len(idx)
                thr = gm + budget
                j = np.searchsorted(gx, thr, side="right") - 1
                j = np.minimum(j, np.arange(m) - 1)
                dp = np.zeros(m)
                take = np.zeros(m, dtype=bool)
                for i in range(m):
                    jj = int(j[i])
                    wi = ww[i] + (dp[jj] if jj >= 0 else 0.0)
                    wo = dp[i - 1] if i > 0 else 0.0
                    if wi > wo:
                        dp[i] = wi
                        take[i] = True
                    else:
                        dp[i] = wo
                ii = m - 1
                while ii >= 0:
                    if take[ii]:
                        keep[ordered[ii]] = True
                        ii = int(j[ii])
                    else:
                        ii -= 1
            return keep

        keep_ref = ref_wis(starts, stops, scores, seq_ids, 30)
        np.testing.assert_array_equal(keep_ours, keep_ref)


class TestCLIMutualExclusion(unittest.TestCase):
    """Both CLIs must reject ``--threshold`` and ``--length-threshold`` together."""

    def test_python_cli_rejects_both(self):
        """A scalar threshold and the length bins are two regimes; a config asking for both is a usage error."""
        with tempfile.TemporaryDirectory() as tmp:
            cfg = os.path.join(tmp, "both.json")
            with open(cfg, "w") as f:
                json.dump({"threshold": 0.5, "length_threshold_enabled": True}, f)
            result = subprocess.run(
                [sys.executable, "-m", "gene_finder", "predict", "--ckpt", "/dev/null", "-c", cfg, "/dev/null/g.fa"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=30,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("two regimes", result.stderr)

    def test_python_cli_rejects_both_flags(self):
        result = subprocess.run(
            [
                *(sys.executable, "-m", "gene_finder", "predict", "--ckpt", "/dev/null"),
                *("--threshold", "0.5", "--length-threshold", "/dev/null/g.fa"),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("--length-threshold", result.stderr)

    @unittest.skipUnless(os.path.exists(DGF_INFER_BIN), "dgf_infer not built")
    def test_cpp_cli_rejects_both(self):
        result = subprocess.run(
            [
                DGF_INFER_BIN,
                "-t",
                "0.5",
                "--length-threshold",
                "/dev/null/g.fa",
                "/dev/null/m.singlepass.json",
                "/dev/null/o.gff3",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--length-threshold", result.stderr)


if __name__ == "__main__":
    unittest.main()
