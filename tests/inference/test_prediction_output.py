# PredictionOutput tests
import csv
import json
import os
import tempfile
import unittest
from typing import List, Tuple

import numpy as np
import torch

from gene_finder.inference.prediction_output import PredictionOutput


class PredictionOutputFixture:
    @staticmethod
    def make_basic():
        # 5 examples, binary logits
        logits = torch.tensor(
            [
                [2.0, 1.0],  # class1 prob < 0.5
                [0.0, 3.0],  # class1 prob ~0.95
                [1.0, -1.0],  # class1 prob < 0.5
                [0.5, 0.6],  # class1 prob > 0.5
                [0.1, -0.2],  # class1 prob < 0.5
            ],
            dtype=torch.float32,
        )
        positions: List[Tuple[int, int]] = [(10, 20), (30, 45), (12, 18), (100, 130), (5, 25)]
        sequence_ids = [0, 0, 1, 1, 0]
        strands = [1, 1, -1, 1, -1]
        frames = [0, 1, 2, 0, 1]
        cfg = {"foo": "bar"}
        return PredictionOutput(
            logits=logits,
            positions=positions,
            sequence_ids=sequence_ids,
            strands=strands,
            frames=frames,
            config=cfg,
            confidence_threshold=0.5,
        )

    @staticmethod
    def make_with_duplicate_stops():
        # Two positives competing for one (sequence, strand, stop) group, two alone in theirs, one negative
        logits = torch.tensor(
            [
                [0.0, 2.0],  # seq0 stop=100, high prob
                [0.0, 1.0],  # seq0 stop=100, lower prob
                [0.0, 3.0],  # seq1 - strand, bio stop=5, high prob
                [0.0, 2.2],  # seq1 stop=150, high prob
                [3.0, 0.0],  # negative, different stop
            ],
            dtype=torch.float32,
        )
        positions = [(10, 100), (40, 100), (5, 200), (30, 150), (70, 90)]
        sequence_ids = [0, 0, 1, 1, 1]
        strands = [1, 1, -1, 1, -1]
        frames = [0, 0, 0, 0, 0]
        cfg = {}
        # Keyword args: positionally, ``cfg`` would land in ``sequence_names`` and 0.5 in ``config``.
        return PredictionOutput(
            logits=logits,
            positions=positions,
            sequence_ids=sequence_ids,
            strands=strands,
            frames=frames,
            config=cfg,
            confidence_threshold=0.5,
        )


class PredictionOutputCoreTests(unittest.TestCase):
    def setUp(self):
        self.po = PredictionOutputFixture.make_basic()

    def test_len_bool_device_dtype(self):
        self.assertEqual(len(self.po), 5)
        self.assertTrue(bool(self.po))
        self.assertIsInstance(self.po.device, torch.device)
        self.assertEqual(self.po.dtype, torch.float32)

    def test_fields_are_numpy_arrays(self):
        """Verify list inputs are converted to numpy arrays in __post_init__."""
        self.assertIsInstance(self.po.positions, np.ndarray)
        self.assertIsInstance(self.po.sequence_ids, np.ndarray)
        self.assertIsInstance(self.po.strands, np.ndarray)
        self.assertIsInstance(self.po.frames, np.ndarray)
        self.assertEqual(self.po.positions.shape, (5, 2))
        self.assertEqual(self.po.sequence_ids.dtype, np.int64)
        self.assertEqual(self.po.strands.dtype, np.int8)
        self.assertEqual(self.po.frames.dtype, np.int8)

    def test_probabilities_and_predictions(self):
        probs = self.po.probabilities
        self.assertEqual(probs.shape, (5, 2))
        row_sums = probs.sum(dim=1)
        self.assertTrue(torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-6))
        # With threshold=0.5, only items 1 and 3 are positive (0-indexed)
        preds = self.po.predictions
        self.assertEqual(preds.tolist(), [0, 1, 0, 1, 0])

    def test_positive_subset(self):
        pos = self.po.positive_predictions
        self.assertEqual(len(pos), 2)
        pos_idx = [i for i, p in enumerate(self.po.predictions.tolist()) if p == 1]
        np.testing.assert_array_equal(pos.positions, self.po.positions[pos_idx])

    def test_sequence_stats(self):
        np.testing.assert_array_equal(self.po.unique_sequences, [0, 1])
        self.assertEqual(self.po.num_sequences, 2)

    def test_length_stats_and_distribution(self):
        lengths = self.po.orf_lengths
        np.testing.assert_array_equal(lengths, [10, 15, 6, 30, 20])
        self.assertAlmostEqual(self.po.mean_orf_length, np.mean([10, 15, 6, 30, 20]), places=6)
        dist = self.po.length_distribution(bins=3)
        self.assertIn("bins", dist)
        self.assertIn("counts", dist)
        self.assertIn("bin_centers", dist)
        self.assertEqual(len(dist["counts"]), 3)

    def test_to_dataframe_and_serializations(self):
        df = self.po.to_dataframe()
        self.assertTrue(
            set(["sequence_id", "start", "stop", "strand", "frame", "score", "length"]) <= set(df.columns),
        )
        # JSON string
        s = self.po.to_json()
        d = json.loads(s)
        self.assertEqual(d["num_predictions"], len(self.po))
        self.assertEqual(d["num_sequences"], self.po.num_sequences)
        self.assertEqual(d["num_positive"], self.po.num_positive)

    def test_save_and_load_pickle(self):
        with tempfile.TemporaryDirectory() as td:
            pkl = os.path.join(td, "preds.pkl")
            csvp = os.path.join(td, "preds.csv")
            jsonp = os.path.join(td, "preds.json")

            # save pkl/csv/json
            self.po.save(pkl, format="pkl")
            self.po.save(csvp, format="csv")
            self.po.save(jsonp, format="json")

            self.assertTrue(os.path.exists(pkl))
            self.assertTrue(os.path.exists(csvp))
            self.assertTrue(os.path.exists(jsonp))

            # CSV has same number of rows as predictions
            with open(csvp, newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), len(self.po))

            # Load pkl roundtrip
            loaded = PredictionOutput.load(pkl, format="pkl")
            self.assertEqual(len(loaded), len(self.po))
            self.assertTrue(torch.allclose(loaded.logits, self.po.logits))
            np.testing.assert_array_equal(loaded.positions, self.po.positions)
            np.testing.assert_array_equal(loaded.sequence_ids, self.po.sequence_ids)
            np.testing.assert_array_equal(loaded.strands, self.po.strands)
            np.testing.assert_array_equal(loaded.frames, self.po.frames)
            self.assertEqual(loaded.config, self.po.config)

    def test_filter_most_probable_by_stop_behavior(self):
        po = PredictionOutputFixture.make_with_duplicate_stops()
        filtered = po.filter_most_probable_by_stop()

        # For (seq0, stop=100) keep index 0 (higher prob) -> index 1 should be -inf on class 1
        self.assertTrue(torch.isfinite(filtered.logits[0, 1]))
        self.assertTrue(torch.isneginf(filtered.logits[1, 1]))

        # seq1: rows 2 (- strand) and 3 (+ strand) are different groups, independently kept
        self.assertTrue(torch.isfinite(filtered.logits[2, 1]))
        self.assertTrue(torch.isfinite(filtered.logits[3, 1]))
        # The negative sample (index 4) is not selected -> becomes -inf on class 1 as well
        self.assertTrue(torch.isneginf(filtered.logits[4, 1]))

    def test_filter_most_probable_by_stop_compact_drops_losers(self):
        """compact=True removes the non-winners instead of masking them (C++ parity).

        The masking form is not durable: the GBM re-ranker rewrites every row's class-1 logit,
        so a masked loser would come back with a real score. The pipeline therefore compacts.
        """
        po = PredictionOutputFixture.make_with_duplicate_stops()
        compact = po.filter_most_probable_by_stop(compact=True)

        # 5 candidates -> 3 winners: (seq0+, stop=100), (seq1-, stop=5), (seq1+, stop=150).
        # The 5th row is a negative (pred == 0) and is never a candidate for the argmax.
        self.assertEqual(len(compact), 3)
        self.assertTrue(torch.all(torch.isfinite(compact.logits[:, 1])))

        # The surviving row for the contested stop is the higher-probability one (start=10).
        kept = {(int(a), int(b)) for a, b in compact.positions}
        self.assertIn((10, 100), kept)
        self.assertNotIn((40, 100), kept)

        # One row per biological stop: forward_stop on +, forward_start on -.
        bio_stops = [
            (int(sid), int(st), int(b) if st == 1 else int(a))
            for (a, b), sid, st in zip(compact.positions, compact.sequence_ids, compact.strands)
        ]
        self.assertEqual(len(bio_stops), len(set(bio_stops)))

        # Masking and compacting agree on which rows survive.
        masked = po.filter_most_probable_by_stop()
        survivors = {(int(a), int(b)) for (a, b), lg in zip(masked.positions, masked.logits) if torch.isfinite(lg[1])}
        self.assertEqual(kept, survivors)

    def test_filter_most_probable_by_stop_compact_empty_input(self):
        """compact=True on an all-negative input yields an empty output, not a crash."""
        po = PredictionOutput(
            logits=torch.tensor([[3.0, 0.0], [2.0, 0.1]], dtype=torch.float32),
            positions=[(10, 100), (40, 100)],
            sequence_ids=[0, 0],
            strands=[1, 1],
            frames=[0, 0],
            confidence_threshold=0.5,
        )
        self.assertEqual(len(po.filter_most_probable_by_stop(compact=True)), 0)

    def test_filter_most_probable_by_stop_picks_argmax(self):
        """Strict per-group argmax: the highest-prob start wins, no tie-break."""
        logits = torch.tensor(
            [
                [0.0, 3.0],  # long ORF  (start=300, stop=900): higher prob
                [0.0, 0.5],  # short ORF (start=600, stop=900): lower prob
            ],
            dtype=torch.float32,
        )
        po = PredictionOutput(
            logits=logits,
            positions=[(300, 900), (600, 900)],
            sequence_ids=[0, 0],
            strands=[1, 1],
            frames=[0, 0],
            confidence_threshold=0.5,
        )
        filtered = po.filter_most_probable_by_stop()
        self.assertTrue(torch.isfinite(filtered.logits[0, 1]))
        self.assertTrue(torch.isneginf(filtered.logits[1, 1]))

    def test_filter_most_probable_by_stop_groups_reverse_strand_correctly(self):
        """Reverse-strand competing starts share forward_start, not forward_stop.

        On reverse strand, the biological stop codon sits at the low
        (forward_start) end of the half-open forward range, so grouping by
        forward_stop would fail to dedup competing starts. This test verifies
        the group key uses biological_stop = forward_start for strand=-1.
        """
        # Two reverse-strand ORFs sharing biological stop (forward_start=300),
        # differing in biological start (forward_stop 900 vs 897, same frame).
        logits = torch.tensor(
            [
                [0.0, 3.0],  # prob ~0.95: the winner
                [0.0, 0.5],  # prob ~0.62: loser
            ],
            dtype=torch.float32,
        )
        po = PredictionOutput(
            logits=logits,
            positions=[(300, 900), (300, 897)],
            sequence_ids=[0, 0],
            strands=[-1, -1],
            frames=[3, 3],
            confidence_threshold=0.5,
        )
        filtered = po.filter_most_probable_by_stop()
        # Same biological-stop group => only the argmax survives.
        self.assertTrue(torch.isfinite(filtered.logits[0, 1]))
        self.assertTrue(torch.isneginf(filtered.logits[1, 1]))


class CachedPropertyInvalidationTests(unittest.TestCase):
    def test_cached_property_invalidated_on_threshold_change(self):
        """Changing confidence_threshold invalidates cached predictions."""
        output = PredictionOutput(logits=torch.tensor([[0.1, 0.9], [0.8, 0.2]]))
        _ = output.predictions  # populate cache
        output.confidence_threshold = 0.95  # invalidate cache
        # At threshold 0.95, class-1 prob ~0.69 and ~0.35 are both below 0.95
        self.assertTrue((output.predictions == 0).all())

    def test_cached_property_invalidated_on_logits_change(self):
        """Changing logits invalidates cached probabilities and predictions."""
        output = PredictionOutput(logits=torch.tensor([[0.1, 0.9], [0.8, 0.2]]))
        _ = output.probabilities  # populate cache
        output.logits = torch.tensor([[5.0, -5.0], [5.0, -5.0]])
        # After replacing logits, both should be predicted as class 0
        self.assertTrue((output.predictions == 0).all())


class GetitemTests(unittest.TestCase):
    def setUp(self):
        self.po = PredictionOutputFixture.make_basic()

    def test_getitem_bool_mask_preserves_all_fields(self):
        """Verify __getitem__ with bool mask preserves all fields including frames."""
        mask = torch.tensor([True, False, True, False, True])
        result = self.po[mask]
        self.assertEqual(len(result), 3)
        np.testing.assert_array_equal(result.positions, self.po.positions[[0, 2, 4]])
        np.testing.assert_array_equal(result.sequence_ids, self.po.sequence_ids[[0, 2, 4]])
        np.testing.assert_array_equal(result.strands, self.po.strands[[0, 2, 4]])
        np.testing.assert_array_equal(result.frames, self.po.frames[[0, 2, 4]])
        self.assertTrue(torch.equal(result.logits, self.po.logits[mask]))
        self.assertEqual(result.config, self.po.config)
        self.assertEqual(result.confidence_threshold, self.po.confidence_threshold)

    def test_getitem_numpy_bool_mask(self):
        """Verify __getitem__ with numpy bool mask."""
        mask = np.array([False, True, False, True, False])
        result = self.po[mask]
        self.assertEqual(len(result), 2)
        np.testing.assert_array_equal(result.sequence_ids, self.po.sequence_ids[[1, 3]])

    def test_getitem_integer_index(self):
        """Verify __getitem__ with integer returns single-element PredictionOutput."""
        result = self.po[2]
        self.assertEqual(len(result), 1)
        self.assertEqual(result.logits.shape, (1, 2))
        self.assertEqual(result.positions.shape, (1, 2))
        np.testing.assert_array_equal(result.positions[0], self.po.positions[2])

    def test_getitem_slice(self):
        """Verify __getitem__ with slice."""
        result = self.po[1:4]
        self.assertEqual(len(result), 3)
        np.testing.assert_array_equal(result.positions, self.po.positions[1:4])


class FilteringAndSummaryTests(unittest.TestCase):
    def setUp(self):
        self.po = PredictionOutputFixture.make_basic()

    def test_summary_and_str(self):
        summ = self.po.summary()
        self.assertEqual(summ["total_predictions"], len(self.po))
        self.assertEqual(summ["positive_predictions"], self.po.num_positive)
        self.assertEqual(summ["unique_sequences"], self.po.num_sequences)
        # __str__ should contain a few key lines
        s = str(self.po)
        self.assertIn("Total predictions:", s)
        self.assertIn("Positive predictions:", s)
        self.assertIn("Unique sequences:", s)

    def test_repr_contains_key_fields(self):
        r = repr(self.po)
        self.assertIn("PredictionOutput(", r)
        self.assertIn("n_predictions=", r)
        self.assertIn("n_positive=", r)
        self.assertIn("n_sequences=", r)

    def test_is_empty_with_no_data(self):
        """Empty PredictionOutput should report is_empty=True."""
        po = PredictionOutput()
        self.assertTrue(po.is_empty())

    def test_is_empty_with_data(self):
        """PredictionOutput with data should report is_empty=False."""
        self.assertFalse(self.po.is_empty())

    def test_list_construction(self):
        """Constructing with plain lists produces numpy arrays."""
        po = PredictionOutput(
            logits=torch.tensor([[1.0, 2.0]]),
            positions=[(10, 20)],
            sequence_ids=[0],
            strands=[1],
            frames=[0],
        )
        self.assertIsInstance(po.positions, np.ndarray)
        self.assertIsInstance(po.sequence_ids, np.ndarray)
        self.assertIsInstance(po.strands, np.ndarray)
        self.assertIsInstance(po.frames, np.ndarray)
        self.assertEqual(po.positions.shape, (1, 2))

    def test_empty_prediction_output(self):
        """Empty PredictionOutput should have sensible defaults."""
        po = PredictionOutput()
        self.assertEqual(len(po), 0)
        self.assertFalse(bool(po))
        self.assertEqual(po.positions.shape, (0, 2))
        self.assertEqual(len(po.sequence_ids), 0)
        self.assertEqual(po.mean_orf_length, 0.0)
        self.assertEqual(po.num_sequences, 0)
        self.assertEqual(po.predictions_per_sequence(), {})

    def test_equality(self):
        """Two PredictionOutputs with same data should be equal."""
        po2 = PredictionOutputFixture.make_basic()
        self.assertEqual(self.po, po2)

    def test_iter(self):
        """__iter__ yields (logit_tensor, (start, stop)) tuples."""
        items = list(self.po)
        self.assertEqual(len(items), 5)
        logit, pos = items[0]
        self.assertIsInstance(pos, tuple)
        self.assertEqual(len(pos), 2)
        self.assertTrue(torch.is_tensor(logit))


class TestToNpArray(unittest.TestCase):
    """_to_np_array on empty inputs: the result shape follows ndim / empty_shape."""

    def test_empty_list_ndim2_custom_shape(self):
        from gene_finder.inference.prediction_output import _to_np_array

        result = _to_np_array([], np.float64, ndim=2, empty_shape=(0, 3))
        self.assertEqual(result.shape, (0, 3))

    def test_empty_list_ndim2_default_shape(self):
        from gene_finder.inference.prediction_output import _to_np_array

        result = _to_np_array([], np.float64, ndim=2)
        self.assertEqual(result.shape, (0, 2))

    def test_empty_list_ndim1_default_shape(self):
        from gene_finder.inference.prediction_output import _to_np_array

        result = _to_np_array([], np.float64, ndim=1)
        self.assertEqual(result.shape, (0,))


class TestJsonAndNumpyIndex(unittest.TestCase):
    """to_json with the pipeline's InferenceConfig; NumPy integer indexing."""

    def _out(self):
        from gene_finder.inference.inference_config import InferenceConfig

        return PredictionOutput(
            logits=torch.tensor([[0.1, 0.9], [0.8, 0.2]]),
            positions=np.array([[0, 90], [100, 400]]),
            sequence_ids=np.array([0, 0]),
            strands=np.array([1, -1]),
            frames=np.array([0, 4]),
            config=InferenceConfig(ckpt_path="/m.pt"),
        )

    def test_to_json_with_config(self):
        d = json.loads(self._out().to_json())
        self.assertEqual(d["config"]["ckpt_path"], "/m.pt")
        self.assertEqual(d["num_predictions"], 2)

    def test_numpy_int_index_equals_int_index(self):
        out = self._out()
        a, b = out[1], out[np.int64(1)]
        self.assertEqual(b.positions.shape, (1, 2))
        self.assertTrue((a.positions == b.positions).all())
        self.assertEqual(len(b), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
