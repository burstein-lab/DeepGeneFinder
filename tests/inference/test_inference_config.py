"""
Tests for gene_finder.inference.inference_config.InferenceConfig validation.

Covers:
- Default config creation
- WIS / per-stop argmax / re-ranker flag interplay (keep_argmax_with_wis)
- ORF valid length validation (non-positive min, max <= min, None)
- Custom ORF length window
- Precision validation
"""

import unittest

from gene_finder.inference import run
from gene_finder.inference.inference_config import InferenceConfig


class TestInferenceConfigValidation(unittest.TestCase):
    def test_genetic_code_auto_names_file(self):
        # "auto" was renamed "file" in 0.3.0: an older command line or inference_config.json says which to use
        with self.assertRaisesRegex(ValueError, "renamed.*use 'file'"):
            InferenceConfig(genetic_code="auto")
        parser = run.build_parser()
        self.assertEqual(parser.parse_args(["x.fa", "--genetic-code", "file"]).genetic_code, "file")
        with self.assertRaises(SystemExit):
            parser.parse_args(["x.fa", "--genetic-code", "auto"])

    def test_default_config_valid(self):
        cfg = InferenceConfig()
        self.assertIsInstance(cfg, InferenceConfig)

    def test_wis_disables_argmax_only_without_keep_flag(self):
        # WIS force-disables the per-stop argmax only when keep_argmax_with_wis is off.
        cfg = InferenceConfig(
            wis_enabled=True, max_score_per_stop_frame=True, keep_argmax_with_wis=False, gbm_reranker_enabled=False
        )
        self.assertFalse(cfg.max_score_per_stop_frame)

    def test_keep_argmax_false_honoured_with_gbm_enabled(self):
        # gbm_reranker_enabled (the default) does not force keep_argmax_with_wis at config time; the
        # pipeline forces it only once a re-ranker sidecar is actually loaded.
        cfg = InferenceConfig(wis_enabled=True, max_score_per_stop_frame=True, keep_argmax_with_wis=False)
        self.assertTrue(cfg.gbm_reranker_enabled)
        self.assertFalse(cfg.keep_argmax_with_wis)
        self.assertFalse(cfg.max_score_per_stop_frame)

    def test_loaded_reranker_forces_argmax(self):
        import tempfile
        from unittest.mock import patch

        from gene_finder.inference.pipeline import GenePredictionPipeline

        with tempfile.NamedTemporaryFile(suffix=".reranker.bin") as f:
            p = object.__new__(GenePredictionPipeline)
            p.cfg = InferenceConfig(keep_argmax_with_wis=False, gbm_reranker_path=f.name)
            with patch("gene_finder.inference.reranker.Reranker.load", return_value=object()):
                p._load_reranker()
        self.assertTrue(p.cfg.keep_argmax_with_wis)
        self.assertTrue(p.cfg.max_score_per_stop_frame)

    def test_keep_argmax_with_wis_preserves_argmax(self):
        # keep_argmax_with_wis keeps the argmax active alongside WIS (argmax -> [re-ranker] -> WIS -> length threshold).
        cfg = InferenceConfig(wis_enabled=True, max_score_per_stop_frame=True, keep_argmax_with_wis=True)
        self.assertTrue(cfg.max_score_per_stop_frame)
        self.assertTrue(cfg.keep_argmax_with_wis)

    def test_keep_argmax_with_wis_defaults_on(self):
        # Production default: argmax is kept under WIS (required by the GBM re-ranker path).
        self.assertTrue(InferenceConfig().keep_argmax_with_wis)

    def test_orf_valid_length_negative_min_raises(self):
        with self.assertRaises(ValueError) as ctx:
            InferenceConfig(orf_valid_length=(-1, 100))
        self.assertIn("positive", str(ctx.exception))

    def test_orf_valid_length_zero_min_raises(self):
        with self.assertRaises(ValueError):
            InferenceConfig(orf_valid_length=(0, 100))

    def test_orf_valid_length_max_less_than_min_raises(self):
        with self.assertRaises(ValueError) as ctx:
            InferenceConfig(orf_valid_length=(200, 100))
        self.assertIn("greater than", str(ctx.exception))

    def test_orf_valid_length_max_equal_min_raises(self):
        with self.assertRaises(ValueError):
            InferenceConfig(orf_valid_length=(100, 100))

    def test_orf_valid_length_none_valid(self):
        cfg = InferenceConfig(orf_valid_length=None)
        self.assertIsNone(cfg.orf_valid_length)

    def test_valid_orf_length_tuple(self):
        cfg = InferenceConfig(orf_valid_length=(120, 2049))
        self.assertEqual(cfg.orf_valid_length, (120, 2049))

    def test_unknown_precision_rejected(self):
        with self.assertRaises(ValueError):
            InferenceConfig(precision="fp8")


if __name__ == "__main__":
    unittest.main(verbosity=2)
