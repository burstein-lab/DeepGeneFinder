"""apply_wis's keep-mask must equal a per-group reference exactly, including (stop, start) ties and string contig
ids, and stay fast on many contigs."""

import time
import unittest

import numpy as np

from gene_finder.inference.post_processing.wis import _compute_weights, _wis_dp, apply_wis


def _reference(starts, stops, scores, sids, strands, budget, wf, cross_strand):
    """Per-group reference implementation."""
    weights = _compute_weights(scores.astype(np.float64), stops - starts, wf)
    keys = sids if cross_strand else np.array([f"{s}|{int(t)}" for s, t in zip(sids, strands)], dtype=object)
    keep = np.zeros(len(starts), bool)
    for gk in np.unique(keys):
        idx = np.where(keys == gk)[0]
        sidx = idx[np.lexsort((starts[idx], stops[idx]))]
        k = _wis_dp(weights[sidx], starts[sidx].astype(np.int64), stops[sidx].astype(np.int64), budget)
        keep[sidx[k]] = True
    return keep


class WisGroupingTests(unittest.TestCase):
    def test_matches_per_group_reference(self):
        rng = np.random.default_rng(0)
        for trial in range(30):
            n, groups = int(rng.integers(1, 2000)), int(rng.integers(1, 200))
            st = rng.integers(0, 10000, n)
            ln = rng.integers(90, 2000, n) // 3 * 3
            if trial % 3 == 0:  # many exact ties
                st, ln = st // 50 * 50, ln // 300 * 300 + 90
            sp = st + ln
            sc = rng.random(n)
            sc[rng.random(n) < 0.2] = 0.5
            sid = rng.integers(0, groups, n)
            if trial % 4 == 1:
                sid = np.array([f"ctg{x}" for x in sid], dtype=object)
            strand = rng.choice([-1, 1], n)
            for cross in (True, False):
                for wf in ("score_x_length", "score", "length"):
                    got = apply_wis(st, sp, sc, sid, strand, 60, wf, cross)
                    exp = _reference(st, sp, sc, sid, strand, 60, wf, cross)
                    np.testing.assert_array_equal(got, exp, err_msg=f"trial {trial} cross={cross} wf={wf}")

    def test_many_contigs_is_fast(self):
        rng = np.random.default_rng(1)
        n, groups = 200_000, 50_000
        st = rng.integers(0, 5000, n)
        t = time.perf_counter()
        keep = apply_wis(st, st + 300, rng.random(n), rng.integers(0, groups, n))
        self.assertEqual(keep.shape, (n,))
        self.assertLess(time.perf_counter() - t, 30.0)  # guards against an O(groups x n) per-group scan


if __name__ == "__main__":
    unittest.main()
