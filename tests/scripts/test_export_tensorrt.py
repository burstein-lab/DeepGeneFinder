"""Tests for the TensorRT exporter (``gene_finder.inference.export.export_tensorrt``): argument parsing and the
staged single-pass export."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gene_finder.inference.export import export_tensorrt as et_pkg
from gene_finder.inference.export.export_tensorrt import parse_args

REPO = Path(__file__).resolve().parents[2]
_DEFAULT_CKPT = REPO / "models" / "genemodel" / "lean_cl1_edge.pt"


class TestDeployUsesPackageExporter(unittest.TestCase):
    def test_deploy_imports_exporter_from_package(self):
        from gene_finder.inference import deploy

        self.assertIs(deploy._load_exporter(), et_pkg)
        self.assertEqual(deploy.EXPORTER_MODULE, et_pkg.__name__)


class TestParseArgs(unittest.TestCase):
    def test_required_args(self):
        args = parse_args(["--ckpt", "model.pt", "--output", "model.engine"])
        self.assertEqual(args.checkpoint, "model.pt")
        self.assertEqual(args.output, "model.engine")

    def test_default_values(self):
        args = parse_args(["--ckpt", "m.pt", "-o", "m.engine"])
        self.assertEqual(args.batch_size, 1024)
        self.assertEqual(args.precision, "fp16")
        self.assertEqual(args.workspace, 4)
        self.assertFalse(args.verbose)
        self.assertFalse(args.keep_onnx)

    def test_custom_batch_size_and_precision(self):
        args = parse_args(["--ckpt", "m.pt", "-o", "m.engine", "-b", "512", "--precision", "bf16"])
        self.assertEqual(args.batch_size, 512)
        self.assertEqual(args.precision, "bf16")

    def test_missing_required_raises(self):
        with patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit):
            parse_args([])

    def test_unknown_precision_refused(self):
        with patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit):
            parse_args(["--ckpt", "m.pt", "-o", "m.engine", "--precision", "int8"])


@unittest.skipUnless(_DEFAULT_CKPT.exists(), f"default model missing: {_DEFAULT_CKPT}")
class TestSinglePassExportStaging(unittest.TestCase):
    """A failed fidelity check must leave nothing at the output path (and not touch an existing deployment);
    a passing one installs the engines + sidecar there. TensorRT builds are faked: only the file handling
    is under test."""

    CKPT = _DEFAULT_CKPT

    def _export(self, out_dir, ok, **kw):
        et = et_pkg

        from gene_finder.utils.model_utils import get_model_class

        def touch(path, *a, **k):
            Path(path).write_bytes(b"x")

        model = get_model_class("GeneModel").from_checkpoint(str(self.CKPT), device="cpu")
        fid = {"n": 10, "corr": 1.0, "mean_abs": 0.0, "max_abs": 0.0, "flips_at_0.5": 0, "ok": ok}
        with (
            patch.multiple(
                et,
                export_encoder_onnx=lambda m, path, *a, **k: touch(path),
                build_encoder_engine=lambda onnx, engine, *a, **k: touch(engine),
                export_fused_fusion_onnx=lambda m, path, b: touch(path),
                export_fusion_onnx=lambda m, path, b: touch(path) or 32,
                build_tensorrt_engine=lambda onnx, engine, *a, **k: touch(engine),
                dump_pool_constants=lambda m, path: touch(path),
            ),
            patch("gene_finder.inference.export.cpp_fidelity.check_engine", return_value=fid),
            patch(
                "os.path.exists", side_effect=lambda p, _e=__import__("os").path.exists: True if p == "dgf" else _e(p)
            ),
            patch.object(model, "to", return_value=model),
        ):
            kw.setdefault("masked_encoder", False)  # its build + equality check needs real engines
            return et.export_single_pass(
                model, "GeneModel", 0.5, str(Path(out_dir) / "m"), "m.pt", dgf_infer="dgf", **kw
            )

    def test_failed_fidelity_leaves_no_engines(self):

        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "m.singlepass.json").write_text("{}")  # an existing deployment
            with self.assertRaises(SystemExit):
                self._export(d, ok=False)
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()), ["m.singlepass.json"])
            self.assertEqual((Path(d) / "m.singlepass.json").read_text(), "{}")

    def test_passing_export_installs_files(self):
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            enc, fus = self._export(d, ok=True)
            names = sorted(p.name for p in Path(d).iterdir())
            self.assertIn("m.encoder.engine", names)
            self.assertIn("m.fusion.engine", names)
            self.assertNotIn("m.encoder.onnx", names)
            self.assertFalse(any(n.startswith(".") for n in names))  # staging dir removed
            self.assertEqual(enc, str(Path(d) / "m.encoder.engine"))
            self.assertTrue(json.loads((Path(d) / "m.singlepass.json").read_text())["cpp_fidelity"]["ok"])
            self.assertNotIn("gbm_tuning", json.loads((Path(d) / "m.singlepass.json").read_text()))

    def test_sidecar_carries_gbm_tuning_rule(self):
        """The GBM bins' tuning rule reaches the C++ sidecar (from_engine -> gbm_tuned_min_len)."""
        import tempfile

        rule = {"auto_gbm_min_len": 100000, "min_contig": 20000, "coding_reverse_offset": 0}
        bins = [[None, 0.1]]
        with tempfile.TemporaryDirectory() as d:
            self._export(d, ok=True, length_threshold_bins=bins, length_threshold_bins_gbm=bins, gbm_tuning=rule)
            sc = json.loads((Path(d) / "m.singlepass.json").read_text())
            self.assertEqual(sc["gbm_tuning"], rule)


if __name__ == "__main__":
    unittest.main()
