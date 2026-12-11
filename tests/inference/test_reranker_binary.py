"""The re-ranker's C++ sidecar (``Reranker.save_binary``, format ``DGFRRNK2``) reproduces sklearn exactly.

The C++ engine (``gene_finder_cpp/src/coding_reranker_kernels.cu``) descends the flat trees with the float32
feature compared in double against the stored threshold and sums the leaf values in double in tree order. With the
float64 thresholds / leaf values of ``DGFRRNK2`` that is sklearn's own ``_raw_predict``, bit for bit -- also for
features lying exactly on a threshold or between its float32 rounding and the float64 value. The reader below is a
line-for-line mirror of ``GbmForest::load`` / the ``rescore_seg`` kernel.
"""

import os
import struct
import tempfile
import unittest

import numpy as np

try:
    from sklearn.ensemble import HistGradientBoostingClassifier
except ImportError:  # pragma: no cover
    HistGradientBoostingClassifier = None

from gene_finder.inference.reranker import Reranker


def read_flat_forest(path):
    """Mirror of the C++ ``GbmForest::load``: (magic, baseline, thr, value, feat, left, right, root)."""
    b = open(path, "rb").read()
    magic = b[:8]
    assert magic == b"DGFRRNK2", magic
    fdt = "<f8"
    (base,) = struct.unpack("<d", b[8:16])
    n, t = struct.unpack("<ii", b[16:24])
    o = 24

    def arr(dt, k):
        nonlocal o
        a = np.frombuffer(b, dt, k, o)
        o += a.nbytes
        return a

    thr, val = arr(fdt, n).astype(np.float64), arr(fdt, n).astype(np.float64)
    feat, left, right, root = arr("<i4", n), arr("<i4", n), arr("<i4", n), arr("<i4", t)
    assert o == len(b), (o, len(b))
    return magic, base, thr, val, feat, left, right, root


def flat_margin(forest, X32):
    """Mirror of the ``rescore_seg`` forest descent without the sigmoid: double margin per row of float32 features."""
    _, base, thr, val, feat, left, right, root = forest
    out = np.empty(len(X32), np.float64)
    for i, x in enumerate(X32):
        r = base
        for nd in root:
            while feat[nd] >= 0:
                nd = left[nd] if float(x[feat[nd]]) <= thr[nd] else right[nd]
            r += val[nd]
        out[i] = r
    return out


@unittest.skipIf(HistGradientBoostingClassifier is None, "scikit-learn not installed")
class RerankerBinaryFormatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(7)
        X = rng.normal(size=(4000, 6)).astype(np.float32)
        y = (X[:, 0] + 0.5 * X[:, 1] - 0.3 * X[:, 5] + 0.2 * rng.normal(size=len(X)) > 0).astype(int)
        cls.gbm = HistGradientBoostingClassifier(max_iter=40, max_leaf_nodes=15, random_state=0).fit(X, y)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = os.path.join(cls.tmp.name, "rr.reranker.bin")
        Reranker(cls.gbm).save_binary(cls.path)
        cls.forest = read_flat_forest(cls.path)
        # probe rows: random, exactly-on-threshold, and the float32 neighbours of every threshold
        thr, feat = cls.forest[2], cls.forest[4]
        splits = [(int(f), float(t)) for f, t in zip(feat, thr) if f >= 0]
        probe = [rng.normal(size=(500, 6)).astype(np.float32)]
        for f, t in splits:
            t32 = np.float32(t)
            for v in (t32, np.nextafter(t32, np.float32(-np.inf)), np.nextafter(t32, np.float32(np.inf))):
                row = rng.normal(size=(1, 6)).astype(np.float32)
                row[0, f] = v
                probe.append(row)
        cls.X = np.concatenate(probe)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_magic_and_layout(self):
        magic, base, thr, val, feat, left, right, root = self.forest
        self.assertEqual(magic, b"DGFRRNK2")
        self.assertEqual(len(root), sum(len(it) for it in self.gbm._predictors))
        internal = feat >= 0
        self.assertTrue(((left[internal] >= 0) & (right[internal] >= 0)).all())
        self.assertTrue(((left[~internal] == -1) & (right[~internal] == -1)).all())

    def test_margin_bit_exact_with_sklearn(self):
        want = self.gbm._raw_predict(self.X).ravel()
        got = flat_margin(self.forest, self.X)
        self.assertEqual(np.count_nonzero(got != want), 0)
        p_want = self.gbm.predict_proba(self.X)[:, 1].astype(np.float32)
        p_got = (1.0 / (1.0 + np.exp(-got))).astype(np.float32)
        self.assertLessEqual(np.count_nonzero(p_got != p_want), 0)

    def test_flat_forest_reranker_identical_to_sklearn(self):
        """The pickle-free FlatForest gives the sklearn GBM's predict_proba bit for bit (float64 and
        the float32 the re-ranker returns), and Reranker.load(<x>.bin) uses it."""
        from gene_finder.inference.reranker import FlatForest

        ff = FlatForest.load(self.path)
        self.assertEqual(np.count_nonzero(ff.raw_predict(self.X) != self.gbm._raw_predict(self.X).ravel()), 0)
        want = self.gbm.predict_proba(self.X)
        got = ff.predict_proba(self.X)
        self.assertEqual(np.count_nonzero(got[:, 1] != want[:, 1]), 0)
        self.assertEqual(np.count_nonzero(got[:, 1].astype(np.float32) != want[:, 1].astype(np.float32)), 0)
        rk = Reranker.load(self.path)
        self.assertIsInstance(rk.gbm, FlatForest)

    def test_binary_format_is_the_default(self):
        from gene_finder.inference.inference_config import InferenceConfig
        from gene_finder.inference.reranker import reranker_sidecar_path

        self.assertEqual(InferenceConfig().gbm_reranker_format, "binary")
        with self.assertRaisesRegex(ValueError, "gbm_reranker_format"):
            InferenceConfig(gbm_reranker_format="json")
        self.assertEqual(reranker_sidecar_path("/m/x.pt"), "/m/x.reranker.pkl")
        self.assertEqual(reranker_sidecar_path("/m/x.pt", binary=True), "/m/x.reranker.bin")

    def test_find_sidecar_prefers_format_then_falls_back(self):
        from gene_finder.inference.reranker import find_reranker_sidecar

        d = os.path.join(self.tmp.name, "find")
        os.makedirs(d)
        ck = os.path.join(d, "m.pt")
        self.assertIsNone(find_reranker_sidecar(ck))
        pkl, bn = os.path.join(d, "m.reranker.pkl"), os.path.join(d, "m.reranker.bin")
        open(pkl, "wb").close()
        self.assertEqual(find_reranker_sidecar(ck), pkl)  # no .bin: the pickle
        open(bn, "wb").close()
        self.assertEqual(find_reranker_sidecar(ck), bn)
        self.assertEqual(find_reranker_sidecar(ck, "pickle"), pkl)
        os.remove(pkl)
        self.assertEqual(find_reranker_sidecar(ck, "pickle"), bn)

    def test_flat_forest_rejects_bad_files(self):
        from gene_finder.inference.reranker import FlatForest

        bad = os.path.join(self.tmp.name, "bad.bin")
        with open(bad, "wb") as f:
            f.write(b"NOTMAGIC" + b"\0" * 16)
        with self.assertRaisesRegex(ValueError, "not a DGF re-ranker binary"):
            FlatForest.load(bad)
        with open(self.path, "rb") as f:
            v2 = f.read()
        with open(bad, "wb") as f:  # another layout's magic is refused
            f.write(b"DGFRRNK0" + v2[8:])
        with self.assertRaisesRegex(ValueError, "expected b'DGFRRNK2'"):
            FlatForest.load(bad)
        with open(self.path, "rb") as f:
            good = f.read()
        with open(bad, "wb") as f:
            f.write(good + b"x")
        with self.assertRaisesRegex(ValueError, "trailing bytes"):
            FlatForest.load(bad)


if __name__ == "__main__":
    unittest.main()
