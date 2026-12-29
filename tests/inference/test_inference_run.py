"""
Unit tests for gene_finder.inference.run module.

Tests cover:
- _filter_cfg_keys: filtering dict keys to valid InferenceConfig fields, type coercion
- _load_json_overrides: loading JSON files, flat vs nested format, invalid formats
- Argument parsing setup (via main() with mocked dependencies)
"""

import json
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from gene_finder.inference.inference_config import InferenceConfig
from gene_finder.inference.run import OUT_FORMATS, _filter_cfg_keys, _load_json_overrides, parse_out_formats


class TestCliExit(unittest.TestCase):
    """``gene-finder predict`` ends at once after a C++ engine run, normally after a Python one."""

    def test_after_the_cpp_engine(self):
        from gene_finder.inference import run

        with (
            patch.object(run, "main", return_value="cpp"),
            patch.object(run.logging, "shutdown") as shutdown,
            patch.object(run.os, "_exit", side_effect=SystemExit) as exit_,
        ):
            with self.assertRaises(SystemExit):
                run.cli()
        shutdown.assert_called_once()
        exit_.assert_called_once_with(0)

    def test_after_the_python_backend(self):
        from gene_finder.inference import run

        with patch.object(run, "main", return_value="python"), patch.object(run.os, "_exit") as exit_:
            self.assertIsNone(run.cli())
        exit_.assert_not_called()


class TestFilterCfgKeys(unittest.TestCase):
    """Test _filter_cfg_keys keeps only valid InferenceConfig fields."""

    def test_valid_keys_kept(self):
        """Known InferenceConfig fields pass through."""
        d = {"ckpt_path": "/some/path.ckpt", "device": "cpu"}
        result = _filter_cfg_keys(d)
        self.assertEqual(result, {"ckpt_path": "/some/path.ckpt", "device": "cpu"})

    def test_unknown_keys_raise(self):
        """Unknown keys raise ValueError so config typos fail loudly."""
        d = {"ckpt_path": "/path.ckpt", "not_a_real_key": 42, "another_fake": "val"}
        with self.assertRaises(ValueError):
            _filter_cfg_keys(d)

    def test_empty_dict(self):
        result = _filter_cfg_keys({})
        self.assertEqual(result, {})

    def test_orf_valid_length_coercion_list(self):
        """orf_valid_length list of 2 elements is coerced to tuple of ints."""
        d = {"orf_valid_length": [100, 2000]}
        result = _filter_cfg_keys(d)
        self.assertEqual(result["orf_valid_length"], (100, 2000))

    def test_orf_valid_length_coercion_tuple(self):
        """orf_valid_length tuple of 2 elements is coerced to tuple of ints."""
        d = {"orf_valid_length": (100.0, 2000.0)}
        result = _filter_cfg_keys(d)
        self.assertEqual(result["orf_valid_length"], (100, 2000))

    def test_orf_valid_length_wrong_length_not_coerced(self):
        """orf_valid_length with != 2 elements is not coerced."""
        d = {"orf_valid_length": [100, 200, 300]}
        result = _filter_cfg_keys(d)
        # Should pass through as-is since len != 2
        self.assertEqual(result["orf_valid_length"], [100, 200, 300])

    def test_orf_valid_length_not_list_not_coerced(self):
        """orf_valid_length that is not a list/tuple is not coerced."""
        d = {"orf_valid_length": None}
        result = _filter_cfg_keys(d)
        self.assertIsNone(result["orf_valid_length"])

    def test_mixed_valid_and_invalid_keys_raises(self):
        d = {"precision": "bf16", "bogus_key": 99, "device": "cpu", "xyz": "abc"}
        with self.assertRaises(ValueError):
            _filter_cfg_keys(d)

    def test_numeric_values_pass_through(self):
        d = {"batch_size": 2048, "wis_overlap_budget": 30}
        result = _filter_cfg_keys(d)
        self.assertEqual(result["batch_size"], 2048)
        self.assertEqual(result["wis_overlap_budget"], 30)

    def test_bool_values_pass_through(self):
        d = {"wis_enabled": True, "use_tensor_cores": False}
        result = _filter_cfg_keys(d)
        self.assertTrue(result["wis_enabled"])
        self.assertFalse(result["use_tensor_cores"])


class TestLoadJsonOverrides(unittest.TestCase):
    """Test _load_json_overrides with temp files."""

    def _write_json(self, data):
        """Write data to a temp JSON file and return the path."""
        fd, path = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w") as f:
            json.dump(data, f)
        return path

    def test_flat_config(self):
        """Flat JSON object with valid keys."""
        path = self._write_json({"ckpt_path": "/model.ckpt", "device": "cpu"})
        try:
            result = _load_json_overrides(path)
            self.assertEqual(result["ckpt_path"], "/model.ckpt")
            self.assertEqual(result["device"], "cpu")
        finally:
            os.unlink(path)

    def test_nested_inference_config(self):
        """JSON with 'inference_config' key is unwrapped."""
        path = self._write_json({"inference_config": {"ckpt_path": "/nested.ckpt"}})
        try:
            result = _load_json_overrides(path)
            self.assertEqual(result["ckpt_path"], "/nested.ckpt")
        finally:
            os.unlink(path)

    def test_invalid_json_not_object_raises(self):
        """JSON that is a list (not object) raises ValueError."""
        path = self._write_json([1, 2, 3])
        try:
            with self.assertRaisesRegex(ValueError, "must be an object"):
                _load_json_overrides(path)
        finally:
            os.unlink(path)

    def test_unknown_keys_raise(self):
        """Unknown keys in JSON raise so config typos fail loudly."""
        path = self._write_json({"ckpt_path": "/ok.ckpt", "unknown_key": True})
        try:
            with self.assertRaises(ValueError):
                _load_json_overrides(path)
        finally:
            os.unlink(path)

    def test_nonexistent_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            _load_json_overrides("/tmp/nonexistent_config_xyz_abc.json")

    def test_absolute_path_loads_correctly(self):
        """An absolute path should load JSON overrides successfully."""
        data = {"device": "cpu"}
        path = self._write_json(data)
        try:
            result = _load_json_overrides(path)
            self.assertEqual(result["device"], "cpu")
        finally:
            os.unlink(path)

    def test_orf_valid_length_from_json(self):
        """orf_valid_length from JSON is properly coerced."""
        path = self._write_json({"orf_valid_length": [120, 2049]})
        try:
            result = _load_json_overrides(path)
            self.assertEqual(result["orf_valid_length"], (120, 2049))
        finally:
            os.unlink(path)

    def test_nested_with_extra_keys_raises(self):
        """Nested format with unknown keys in the inner dict raises."""
        path = self._write_json(
            {
                "inference_config": {"ckpt_path": "/x.ckpt", "bogus": "val"},
                "other_stuff": 123,
            }
        )
        try:
            with self.assertRaises(ValueError):
                _load_json_overrides(path)
        finally:
            os.unlink(path)


def _no_calls():
    """The pipeline's result for an input without gene calls (main() then writes header-only output files)."""
    from gene_finder.inference.prediction_output import PredictionOutput

    out = MagicMock()
    out.__len__.return_value = 0
    out.to_dataframe.return_value = PredictionOutput.to_dataframe(out)
    return out


@patch("gene_finder.inference.run._resolve_fasta_paths", return_value=["test.fasta"])
class TestMainArgumentParsing(unittest.TestCase):
    """Test main() argument parsing and early validation."""

    def setUp(self):
        # main() writes to -o (default ``predictions/`` in the working directory): run in a scratch directory
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cwd = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, cwd)

    @patch("gene_finder.inference.pipeline.GenePredictionPipeline")
    @patch("sys.argv", ["prog", "test.fasta", "--ckpt", "/model.ckpt", "--device", "cpu", "-o", "dgf_test_out"])
    def test_main_creates_pipeline_with_ckpt(self, mock_pipeline_cls, mock_resolve):
        """main() with --ckpt creates a GenePredictionPipeline."""
        mock_pipeline = MagicMock()
        mock_pred_output = _no_calls()
        mock_pipeline.predict.return_value = mock_pred_output
        mock_pipeline.cfg = MagicMock()
        mock_pipeline.threshold = 0.5
        mock_pipeline_cls.return_value = mock_pipeline

        from gene_finder.inference.run import main

        with patch("gene_finder.inference.run.asdict", return_value={"device": "cpu"}):
            main()

        mock_pipeline_cls.assert_called_once()
        call_kwargs = mock_pipeline_cls.call_args[1]
        self.assertEqual(call_kwargs["ckpt_path"], "/model.ckpt")
        self.assertEqual(call_kwargs["device"], "cpu")

    @patch("gene_finder.inference.pipeline.GenePredictionPipeline")
    @patch("sys.argv", ["prog", "test.fasta", "--device", "cpu", "-o", "dgf_test_out"])
    def test_main_without_ckpt_uses_default_model(self, mock_pipeline_cls, mock_resolve):
        """main() without --ckpt or JSON ckpt_path uses the default model (DEFAULT_CKPT)."""
        from gene_finder.utils.default_paths import DEFAULT_CKPT

        mock_pipeline = MagicMock()
        mock_pipeline.predict.return_value = _no_calls()
        mock_pipeline.cfg = MagicMock()
        mock_pipeline.threshold = 0.5
        mock_pipeline_cls.return_value = mock_pipeline

        from gene_finder.inference.run import main

        with (
            patch("gene_finder.inference.run.asdict", return_value={"device": "cpu"}),
            patch("gene_finder.inference.run.os.path.isfile", return_value=True),
        ):
            main()

        self.assertEqual(mock_pipeline_cls.call_args[1]["ckpt_path"], DEFAULT_CKPT)

    @patch("gene_finder.utils.default_paths.DEFAULT_CKPT", "/nonexistent/lean_cl1_edge.pt")
    @patch("sys.argv", ["prog", "test.fasta"])
    def test_main_missing_ckpt_and_default_raises(self, mock_resolve):
        """main() without --ckpt raises SystemExit when the default model is missing too."""
        from gene_finder.inference.run import main

        with self.assertRaises(SystemExit):
            main()

    @patch("gene_finder.inference.pipeline.GenePredictionPipeline")
    @patch(
        "sys.argv",
        [
            "prog",
            "test.fasta",
            "--ckpt",
            "/model.ckpt",
            "--precision",
            "fp16",
            "--reranker",
            "off",
        ],
    )
    def test_main_performance_flags(self, mock_pipeline_cls, mock_resolve):
        """Performance flags are passed to the pipeline config."""
        mock_pipeline = MagicMock()
        mock_pred_output = _no_calls()
        mock_pipeline.predict.return_value = mock_pred_output
        mock_pipeline.cfg = MagicMock()
        mock_pipeline.threshold = 0.5
        mock_pipeline_cls.return_value = mock_pipeline

        from gene_finder.inference.run import main

        with patch("gene_finder.inference.run.asdict", return_value={}):
            main()

        call_kwargs = mock_pipeline_cls.call_args[1]
        self.assertEqual(call_kwargs["precision"], "fp16")
        self.assertIs(call_kwargs["gbm_reranker_enabled"], False)  # --reranker off

    @patch("gene_finder.inference.pipeline.GenePredictionPipeline")
    @patch("sys.argv", ["prog", "test.fasta", "--ckpt", "/model.ckpt", "--orf-min", "100", "--orf-max", "5000"])
    def test_main_orf_min_max(self, mock_pipeline_cls, mock_resolve):
        """--orf-min and --orf-max are combined into orf_valid_length tuple."""
        mock_pipeline = MagicMock()
        mock_pred_output = _no_calls()
        mock_pipeline.predict.return_value = mock_pred_output
        mock_pipeline.cfg = MagicMock()
        mock_pipeline.threshold = 0.5
        mock_pipeline_cls.return_value = mock_pipeline

        from gene_finder.inference.run import main

        with patch("gene_finder.inference.run.asdict", return_value={}):
            main()

        call_kwargs = mock_pipeline_cls.call_args[1]
        self.assertEqual(call_kwargs["orf_valid_length"], (100, 5000))

    @patch("gene_finder.inference.pipeline.GenePredictionPipeline")
    def test_main_json_config(self, mock_pipeline_cls, mock_resolve):
        """main() with --config loads JSON overrides."""
        mock_pipeline = MagicMock()
        mock_pred_output = _no_calls()
        mock_pipeline.predict.return_value = mock_pred_output
        mock_pipeline.cfg = MagicMock()
        mock_pipeline.threshold = 0.5
        mock_pipeline_cls.return_value = mock_pipeline

        # Write a config JSON
        fd, json_path = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w") as f:
            json.dump({"ckpt_path": "/from/json.ckpt", "device": "cpu"}, f)

        try:
            with patch.object(sys, "argv", ["prog", "test.fasta", "-c", json_path]):
                from gene_finder.inference.run import main

                with patch("gene_finder.inference.run.asdict", return_value={}):
                    main()

            call_kwargs = mock_pipeline_cls.call_args[1]
            self.assertEqual(call_kwargs["ckpt_path"], "/from/json.ckpt")
        finally:
            os.unlink(json_path)

    @patch("gene_finder.inference.pipeline.GenePredictionPipeline")
    @patch("sys.argv", ["prog", "test.fasta", "--ckpt", "/model.ckpt", "--orf-min", "100"])
    def test_main_orf_min_only(self, mock_pipeline_cls, mock_resolve):
        """--orf-min alone keeps the default maximum."""
        mock_pipeline = MagicMock()
        mock_pred_output = _no_calls()
        mock_pipeline.predict.return_value = mock_pred_output
        mock_pipeline.cfg = MagicMock()
        mock_pipeline.threshold = 0.5
        mock_pipeline_cls.return_value = mock_pipeline

        from gene_finder.inference.run import main

        with patch("gene_finder.inference.run.asdict", return_value={}):
            main()

        call_kwargs = mock_pipeline_cls.call_args[1]
        self.assertEqual(call_kwargs["orf_valid_length"], (100, InferenceConfig.orf_valid_length[1]))

    @patch("gene_finder.inference.pipeline.GenePredictionPipeline")
    @patch("sys.argv", ["prog", "test.fasta", "--ckpt", "/model.ckpt", "--orf-max", "5000"])
    def test_main_orf_max_only(self, mock_pipeline_cls, mock_resolve):
        """--orf-max alone keeps the default minimum (not 1 bp)."""
        mock_pipeline = MagicMock()
        mock_pipeline.cfg = MagicMock()
        mock_pipeline.predict.return_value = _no_calls()
        mock_pipeline.threshold = 0.5
        mock_pipeline_cls.return_value = mock_pipeline

        from gene_finder.inference.run import main

        with patch("gene_finder.inference.run.asdict", return_value={}):
            main()

        call_kwargs = mock_pipeline_cls.call_args[1]
        self.assertEqual(call_kwargs["orf_valid_length"], (InferenceConfig.orf_valid_length[0], 5000))


class TestParseOutFormats(unittest.TestCase):
    """--out-format accepts one name, a comma-separated list, or 'all'.

    Several formats in one invocation share a single scoring pass, so the files cannot disagree
    about the call set - which repeated CLI invocations can, if their flags drift apart.
    """

    def test_single_format_unchanged(self):
        for name in OUT_FORMATS:
            self.assertEqual(parse_out_formats(name), [name])

    def test_all_expands_to_every_format(self):
        self.assertEqual(parse_out_formats("all"), list(OUT_FORMATS))
        self.assertEqual(parse_out_formats(" ALL "), list(OUT_FORMATS))

    def test_comma_list_keeps_order_and_dedups(self):
        self.assertEqual(parse_out_formats("csv,gff3"), ["csv", "gff3"])
        self.assertEqual(parse_out_formats(" GFF3 , csv ,csv"), ["gff3", "csv"])

    def test_faa_ffn_are_selectable_like_any_other(self):
        self.assertEqual(parse_out_formats("faa,ffn"), ["faa", "ffn"])

    def test_invalid_name_is_rejected_by_name(self):
        for bad in ("json", "csv,nope"):
            with self.assertRaises(ValueError) as ctx:
                parse_out_formats(bad)
            self.assertIn("invalid output format", str(ctx.exception))

    def test_empty_is_rejected(self):
        for bad in ("", "   ", ",,"):
            with self.assertRaises(ValueError):
                parse_out_formats(bad)


class TestReloadOwnConfigSnapshot(unittest.TestCase):
    """``predict -c <the inference_config.json predict wrote>`` must be accepted."""

    def test_snapshot_with_null_threshold_reloads(self):
        from dataclasses import asdict

        from gene_finder.inference import run

        with tempfile.TemporaryDirectory() as d:
            snap = os.path.join(d, "inference_config.json")
            with open(snap, "w") as f:
                json.dump(asdict(InferenceConfig(ckpt_path="/m.pt")), f, default=str)
            self.assertIsNone(json.load(open(snap))["threshold"])
            fa = os.path.join(d, "x.fasta")  # predict resolves the input before it loads the model
            open(fa, "w").close()

            class _Stop(Exception):
                pass

            seen = {}

            def fake_pipeline(**kw):
                seen.update(kw)
                raise _Stop

            with patch("gene_finder.inference.pipeline.GenePredictionPipeline", side_effect=fake_pipeline):
                with self.assertRaises(_Stop):
                    run.main([fa, "-c", snap, "-o", d])
            self.assertNotIn("threshold", seen)
            self.assertTrue(seen["length_threshold_enabled"])
            # a CLI --threshold over that snapshot selects the scalar regime (no conflict error)
            seen.clear()
            with patch("gene_finder.inference.pipeline.GenePredictionPipeline", side_effect=fake_pipeline):
                with self.assertRaises(_Stop):
                    run.main([fa, "-c", snap, "--threshold", "0.7", "-o", d])
            self.assertEqual(seen["threshold"], 0.7)
            self.assertFalse(seen["length_threshold_enabled"])
            # a config that asks for both regimes at once is still refused
            both = os.path.join(d, "both.json")
            with open(both, "w") as f:
                json.dump({"threshold": 0.7, "length_threshold_enabled": True}, f)
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                run.main([fa, "-c", both, "-o", d])


class TestRerankerOption(unittest.TestCase):
    """--reranker auto|all|off says which contigs the coding-potential re-ranker scores."""

    def resolve(self, *argv):
        from gene_finder.inference import run

        p = run.build_parser()
        k = run.resolve_cfg_kwargs(p, p.parse_args(["g.fa", *argv]))
        return k.get("gbm_reranker_enabled"), k.get("auto_gbm")

    def test_each_value_sets_both_settings(self):
        """Not just the one it turns off: the option must mean the same thing whatever it is given with."""
        self.assertEqual(self.resolve("--reranker", "auto"), (True, True))
        self.assertEqual(self.resolve("--reranker", "all"), (True, False))
        self.assertEqual(self.resolve("--reranker", "off")[0], False)

    def test_unset_leaves_the_config_alone(self):
        self.assertEqual(self.resolve(), (None, None))

    def test_it_overrides_a_config_that_turned_the_reranker_off(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = os.path.join(d, "c.json")
            with open(cfg, "w") as f:
                json.dump({"gbm_reranker_enabled": False, "auto_gbm": False}, f)
            self.assertEqual(self.resolve("-c", cfg, "--reranker", "auto"), (True, True))
            self.assertEqual(self.resolve("-c", cfg, "--reranker", "all"), (True, False))

    def test_the_last_one_wins(self):
        self.assertEqual(self.resolve("--reranker", "all", "--reranker", "auto"), (True, True))
        self.assertEqual(self.resolve("--reranker", "off", "--reranker", "all"), (True, False))


class TestModelOption(unittest.TestCase):
    """predict --model NAME: a shipped model by name, exclusive with --ckpt, over a JSON config's ckpt_path."""

    def setUp(self):
        """Stand-in model files: the speed presets are not in a clone (Zenodo download)."""
        self.models = tempfile.TemporaryDirectory()
        self.addCleanup(self.models.cleanup)
        for name in ("lean_cl1_edge", "lean_cl1_edge_fast_c016w24", "lean_cl1_edge_fast_c048"):
            open(os.path.join(self.models.name, name + ".pt"), "w").close()
        p = patch("gene_finder.utils.default_paths.DEFAULT_CKPT", os.path.join(self.models.name, "lean_cl1_edge.pt"))
        p.start()
        self.addCleanup(p.stop)

    def _cfg(self, *argv):
        from gene_finder.inference import run

        p = run.build_parser()
        return run.resolve_cfg_kwargs(p, p.parse_args(["x.fa", *argv]))

    def test_preset_short_and_full_name(self):
        want = os.path.join(self.models.name, "lean_cl1_edge_fast_c016w24.pt")
        self.assertEqual(self._cfg("--model", "c016w24")["ckpt_path"], want)
        self.assertEqual(self._cfg("--model", "lean_cl1_edge_fast_c016w24")["ckpt_path"], want)

    def test_over_the_config_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = os.path.join(d, "c.json")
            with open(cfg, "w") as f:
                json.dump({"ckpt_path": "/other/model.pt"}, f)
            want = os.path.join(self.models.name, "lean_cl1_edge_fast_c048.pt")
            self.assertEqual(self._cfg("-c", cfg, "--model", "c048")["ckpt_path"], want)

    def test_unknown_name_and_exclusive(self):
        with self.assertRaises(SystemExit) as cm:
            self._cfg("--model", "c064")
        self.assertIn("unknown model", str(cm.exception.code))
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            self._cfg("--model", "c032", "--ckpt", "y.pt")


if __name__ == "__main__":
    unittest.main()
