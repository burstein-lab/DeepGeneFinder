"""The Python re-ranker trains its coding table on the resolved genetic code's ORFs (as the C++ re-ranker
does); table 11 keeps the shared default enumeration."""

import unittest
from unittest.mock import patch

import numpy as np

from gene_finder.evaluation.protocol import contig_candidates
from gene_finder.inference import reranker as R
from gene_finder.preprocess.candidate_windows import genome_candidates


def _seq(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    return "".join(rng.choice(list("ACGT"), n))


class AssembleFeaturesTableTests(unittest.TestCase):
    def _table_cands_used(self, seq, coords, **kw):
        seen = {}

        def fake(seq_, cands, table_cands=None, **_):
            seen["table_cands"] = np.asarray(table_cands)
            return np.zeros(len(cands), np.float32)

        with patch.object(R.CP, "score_candidates_adaptive", side_effect=fake):
            X = R.assemble_features(coords, np.full(len(coords), 0.5, np.float32), seq, "cpu", **kw)
        return X, seen["table_cands"]

    def test_table_11_is_the_default_enumeration(self):
        seq = _seq()
        full, *_ = genome_candidates(seq, R.ENUM_MINLEN)
        coords = np.asarray(full[:5], np.int64)
        X11, used11 = self._table_cands_used(seq, coords)
        X11b, used11b = self._table_cands_used(seq, coords, table=11)
        np.testing.assert_array_equal(used11, np.asarray(full, np.int64))
        np.testing.assert_array_equal(used11, used11b)
        np.testing.assert_array_equal(X11, X11b)

    def test_table_4_uses_table_4_candidates(self):
        seq = _seq(seed=3)
        t4 = contig_candidates(seq, 4, R.ENUM_MINLEN)
        full11, *_ = genome_candidates(seq, R.ENUM_MINLEN)
        self.assertNotEqual(sorted(t4), sorted(full11))  # TGA reads through under table 4
        coords = np.asarray(t4[:5], np.int64)
        X4, used4 = self._table_cands_used(seq, coords, table=4)
        np.testing.assert_array_equal(used4, np.asarray(t4, np.int64))
        X11, _ = self._table_cands_used(seq, coords, table=11)
        np.testing.assert_array_equal(X4[:, 2:], X11[:, 2:])  # gc1..3 / loglen do not depend on the table

    def test_rescore_passes_table(self):
        class _Gbm:
            def predict_proba(self, X):
                return np.column_stack([1 - X[:, 0], X[:, 0]])

        rr = R.Reranker(_Gbm())
        with patch.object(R, "assemble_features", return_value=np.full((2, 6), 0.25, np.float32)) as af:
            out = rr.rescore(np.zeros((2, 3), np.int64), np.ones(2, np.float32), "ACGT", "cpu", table=25)
        self.assertEqual(af.call_args.kwargs["table"], 25)
        np.testing.assert_allclose(out, 0.25)


if __name__ == "__main__":
    unittest.main()
