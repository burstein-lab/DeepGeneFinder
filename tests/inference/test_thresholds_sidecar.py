"""The thresholds sidecar module: one length binning, the checked bin loader and the writer round trip."""

import json
import os
import tempfile
import unittest

from gene_finder.evaluation import metrics
from gene_finder.inference import thresholds_sidecar as TS
from gene_finder.inference.inference_config import DEFAULT_LENGTH_THRESHOLD_BINS
from gene_finder.inference.post_processing.partial_genes import core as V
from gene_finder.utils.default_paths import REPO_ROOT

SHIPPED_BUNDLE = os.path.join(REPO_ROOT, "models", "genemodel", "lean_cl1_edge.partial", "v3_bundle.json")


class LengthEdgesAgreeTests(unittest.TestCase):
    def test_every_copy_of_the_edges_agrees(self):
        self.assertIs(metrics.LEN_EDGES, TS.LEN_EDGES)
        self.assertEqual(V.DEFAULT_LENGTH_EDGES, (0, 150, 240, 360, 600))
        self.assertEqual(list(V.DEFAULT_LENGTH_EDGES), TS.LEN_EDGES[:-1])
        # InferenceConfig's shipped bins: upper bound of bin i = LEN_EDGES[i + 1], the last one open (None)
        self.assertEqual([u for u, _t in DEFAULT_LENGTH_THRESHOLD_BINS], TS.LEN_EDGES[1:-1] + [None])
        self.assertEqual(
            [u for u, _t in TS.thr_to_length_bins({i: 0.5 for i in range(5)})], TS.LEN_EDGES[1:-1] + [None]
        )

    @unittest.skipUnless(os.path.exists(SHIPPED_BUNDLE), "shipped partial-gene bundle not present")
    def test_shipped_partial_bundle_uses_the_same_edges(self):
        # the C++ engine reads its length edges from this bundle (dgf::partial::Bundle::len_edges)
        with open(SHIPPED_BUNDLE) as f:
            self.assertEqual(json.load(f)["length_edges"], list(V.DEFAULT_LENGTH_EDGES))


class CheckedLoaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_round_trip_by_index(self):
        path = os.path.join(self.tmp.name, "m.thresholds.json")
        thr = {i: 0.1 * (i + 1) for i in range(len(TS.LEN_EDGES) - 1)}
        gbm = {i: 0.05 * (i + 1) for i in range(len(TS.LEN_EDGES) - 1)}
        TS.save_length_thresholds(path, thr, n_tune=32, thr_by_bin_gbm=gbm, gbm_tuning=TS.gbm_tuning_rule(100_000))
        self.assertEqual(TS.load_bins_by_index(path), {i: round(t, 4) for i, t in thr.items()})
        self.assertEqual(TS.load_bins_by_index(path, gbm=True), {i: round(t, 4) for i, t in gbm.items()})
        with open(path) as f:
            text = f.read()
        self.assertEqual(json.loads(text)["len_edges"], TS.LEN_EDGES)
        self.assertIn('\n  "length_threshold_bins": [', text)  # indent=2

    def test_bin_count_mismatch_raises(self):
        path = os.path.join(self.tmp.name, "bad.json")
        with open(path, "w") as f:
            json.dump({"length_threshold_bins": [[150, 0.5], [None, 0.4]]}, f)
        self.assertEqual(len(TS.load_length_threshold_bins(path)), 2)  # the raw reader does not check
        for load in (TS.load_checked_bins, TS.load_bins_by_index):
            with self.assertRaisesRegex(ValueError, "has 2 bins but LEN_EDGES defines 5"):
                load(path)


if __name__ == "__main__":
    unittest.main()
