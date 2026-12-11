"""Cross-language parity: Python vs C++ post-processing on identical inputs.

This is the gate for the Python/C++ parity invariant (the two inference
paths must stay at parity). If either side drifts, the parity
test fails before downstream output diffs do.
"""

import unittest

import numpy as np

from gene_finder.inference.post_processing import (
    apply_length_conditional_threshold,
    apply_wis,
)

try:
    import dgf_cpp  # type: ignore

    HAS_DGF_CPP = True
except ImportError:
    HAS_DGF_CPP = False


@unittest.skipUnless(HAS_DGF_CPP, "dgf_cpp not built")
class TestLengthConditionalParity(unittest.TestCase):
    def test_synthetic_filtering_matches(self):
        rng = np.random.default_rng(seed=7)
        n = 1000
        scores = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
        lengths = rng.integers(60, 3000, size=n).astype(np.int32)
        bins = [(150, 0.80), (300, 0.60), (None, 0.20)]

        # Python side in float64 / int64.
        keep_py = apply_length_conditional_threshold(
            scores.astype(np.float64),
            lengths.astype(np.int64),
            bins,
        )

        # C++ binding accepts the same (max_length, threshold) tuple form.
        keep_cpp = dgf_cpp.apply_length_conditional_threshold(scores, lengths, bins)

        np.testing.assert_array_equal(keep_py, keep_cpp)

    def test_finite_last_bin_is_the_catch_all(self):
        # predict --length-bins '[[150,0.8],[300,0.6]]': ORFs >= 300 bp fall in the last bin in both backends
        rng = np.random.default_rng(seed=11)
        scores = rng.uniform(0.0, 1.0, size=500).astype(np.float32)
        lengths = rng.integers(60, 3000, size=500).astype(np.int32)
        lengths[:3] = (299, 300, 301)
        bins = [(150, 0.80), (300, 0.60)]
        keep_py = apply_length_conditional_threshold(scores.astype(np.float64), lengths.astype(np.int64), bins)
        keep_cpp = dgf_cpp.apply_length_conditional_threshold(scores, lengths, bins)
        np.testing.assert_array_equal(keep_py, keep_cpp)


@unittest.skipUnless(HAS_DGF_CPP, "dgf_cpp not built")
class TestWISParity(unittest.TestCase):
    def _run(self, n_per_seq, n_contigs, budget, weight_fn, cross_strand, seed):
        rng = np.random.default_rng(seed=seed)
        n = n_per_seq * n_contigs

        starts = rng.integers(0, 8000, size=n).astype(np.int32)
        lengths = rng.integers(150, 1500, size=n).astype(np.int32)
        stops = (starts + lengths).astype(np.int32)
        scores = rng.uniform(0.2, 0.99, size=n).astype(np.float32)
        seq_ids = np.repeat(np.arange(n_contigs, dtype=np.int32), n_per_seq)
        strands = rng.choice([1, -1], size=n).astype(np.int8)

        keep_py = apply_wis(
            starts.astype(np.int64),
            stops.astype(np.int64),
            scores.astype(np.float64),
            seq_ids,
            strands=strands,
            overlap_budget=budget,
            weight_fn=weight_fn,
            cross_strand=cross_strand,
        )
        keep_cpp = dgf_cpp.apply_wis(
            starts,
            stops,
            scores,
            seq_ids,
            strands=strands,
            overlap_budget=budget,
            weight_fn=weight_fn,
            cross_strand=cross_strand,
        )
        np.testing.assert_array_equal(keep_py, keep_cpp)

    def test_cross_strand_default_settings(self):
        self._run(50, 2, budget=30, weight_fn="score_x_length", cross_strand=True, seed=42)

    def test_per_strand_partitions(self):
        self._run(40, 3, budget=30, weight_fn="score_x_length", cross_strand=False, seed=99)

    def test_score_only_weight(self):
        self._run(60, 2, budget=0, weight_fn="score", cross_strand=True, seed=11)

    def test_length_only_weight(self):
        self._run(60, 2, budget=15, weight_fn="length", cross_strand=True, seed=23)


@unittest.skipUnless(HAS_DGF_CPP, "dgf_cpp not built")
class TestApplyPostProcessingParity(unittest.TestCase):
    """End-to-end: compare filtered prediction sets when chaining both filters."""

    def test_full_chain_matches(self):
        import torch

        from gene_finder.inference.prediction_output import PredictionOutput

        rng = np.random.default_rng(seed=2026)
        n = 200
        starts = rng.integers(0, 5000, size=n).astype(np.int32)
        lengths = rng.integers(60, 2000, size=n).astype(np.int32)
        stops = (starts + lengths).astype(np.int32)
        # All-positive scores (>0.5) so PredictionOutput.predictions==1 for
        # every entry; matches the C++ post-processing semantics, which
        # operates on the full input set.
        scores = rng.uniform(0.51, 0.99, size=n).astype(np.float32)
        seq_ids = rng.integers(0, 3, size=n).astype(np.int32)
        strands = rng.choice([1, -1], size=n).astype(np.int8)

        # PredictionOutput stores logits -> softmax-derived probabilities. We
        # synthesize logits whose softmax(class=1) equals ``scores`` exactly:
        # logits = [0, logit(score)].
        eps = 1e-6
        clipped = np.clip(scores, eps, 1 - eps)
        class1_logit = np.log(clipped / (1.0 - clipped))
        logits = torch.tensor(
            np.stack([np.zeros_like(class1_logit), class1_logit], axis=1),
            dtype=torch.float32,
        )
        positions = np.stack([starts, stops], axis=1).astype(np.int64)
        output = PredictionOutput(
            logits=logits,
            positions=positions,
            sequence_ids=seq_ids.astype(np.int64),
            strands=strands.astype(np.int8),
            frames=np.zeros(n, dtype=np.int8),
        )

        bins = [(150, 0.80), (300, 0.60), (None, 0.20)]
        # Production order (pipeline.predict and the C++ post_processing_keep_mask): WIS, then the length threshold.
        py_filtered = output.filter_by_wis(
            overlap_budget=30, weight_fn="score_x_length", cross_strand=True
        ).filter_by_length_conditional(bins)

        # Use class-1 probabilities derived from the same logits the Python
        # side uses, so float comparisons round identically.
        py_probs = output.probabilities[:, 1].numpy().astype(np.float32)
        py_kept_set = {
            (int(s), int(e), int(st))
            for s, e, st in zip(
                py_filtered.positions[:, 0],
                py_filtered.positions[:, 1],
                py_filtered.strands,
            )
        }

        # C++ side, chained via the SoA bindings in the same order as the C++ post-processing: WIS over every
        # candidate, then the length threshold on the WIS survivors (same probabilities as Python, so no
        # float64-vs-float32 drift at decision boundaries).
        keep_wis = np.asarray(
            dgf_cpp.apply_wis(
                starts,
                stops,
                py_probs,
                seq_ids,
                strands=strands,
                overlap_budget=30,
                weight_fn="score_x_length",
                cross_strand=True,
            ),
            dtype=bool,
        )
        idx_wis = np.where(keep_wis)[0]
        if idx_wis.size > 0:
            keep_len = np.asarray(
                dgf_cpp.apply_length_conditional_threshold(py_probs[idx_wis], lengths[idx_wis], bins), dtype=bool
            )
            cpp_kept_global = idx_wis[keep_len]
        else:
            cpp_kept_global = np.array([], dtype=np.int64)

        cpp_kept_set = {(int(starts[i]), int(stops[i]), int(strands[i])) for i in cpp_kept_global}
        self.assertEqual(py_kept_set, cpp_kept_set)


if __name__ == "__main__":
    unittest.main()
