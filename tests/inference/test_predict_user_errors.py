"""``predict`` reports user errors as one ``Error: ...`` line (exit status 1) instead of a traceback, and keeps the
traceback for anything else."""

import gzip
import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from gene_finder.inference import cpp_backend, run
from gene_finder.inference.inference_config import InferenceConfig
from gene_finder.inference.parquet_schema import apply_coord_convention
from gene_finder.preprocess.fasta import FastaFormatError, iter_fasta_records

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CKPT = REPO / "models" / "genemodel" / "lean_cl1_edge.pt"
CONTIGS = REPO / "tests" / "inference" / "data" / "partial_genes" / "contigs.fa"


class _ReadingPipeline:
    """Stands in for the model: reads the FASTA like the real pipeline, predicts nothing."""

    threshold = 0.5

    def __init__(self, **kw):
        self.cfg = InferenceConfig(device="cpu")

    def predict(self, fasta):
        from gene_finder.inference.fasta_io import load_sequences_from_fasta

        load_sequences_from_fasta(fasta)
        raise AssertionError("not reached for a malformed FASTA")


class _Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = tmp.name

    def _write(self, name, data, mode="w"):
        path = os.path.join(self.d, name)
        with open(path, mode) as f:
            f.write(data)
        return path

    def assertUserError(self, argv, *needles, pipeline=None):
        with patch("gene_finder.inference.pipeline.GenePredictionPipeline", pipeline or _ReadingPipeline):
            with self.assertRaises(SystemExit) as cm:
                run.main(argv)
        msg = str(cm.exception.code)
        self.assertTrue(msg.startswith("Error: "), msg)
        self.assertNotIn("\n", msg)
        for needle in needles:
            self.assertIn(needle, msg)
        return msg


class TestPredictUserErrors(_Base):
    def test_unknown_config_json_key(self):
        cfg = self._write("c.json", '{"ckpt_path": "/m.pt", "bogus_key": 1}')
        self.assertUserError(["x.fa", "-c", cfg, "-o", self.d], "bogus_key", "--config")

    def test_unreadable_config_json(self):
        cfg = self._write("c.json", "{not json")
        self.assertUserError(["x.fa", "-c", cfg, "-o", self.d], "--config")
        self.assertUserError(["x.fa", "-c", os.path.join(self.d, "missing.json"), "-o", self.d], "missing.json")

    def test_cuda_device_without_gpu(self):
        fa = self._write("a.fa", ">a\nACGT\n")
        with patch("torch.cuda.is_available", return_value=False):
            self.assertUserError([fa, "--ckpt", "/m.pt", "--device", "cuda:0", "-o", self.d], "no CUDA GPU")

    def test_invalid_setting_before_the_backend_is_chosen(self):
        fa = self._write("a.fa", ">a\nACGT\n")
        with patch.object(cpp_backend, "choose", side_effect=AssertionError("not reached")):
            self.assertUserError([fa, "--ckpt", "/m.pt", "--threshold", "1.5", "-o", self.d], "threshold must be in")
            self.assertUserError([fa, "--ckpt", "/m.pt", "--orf-min", "0", "-o", self.d], "orf_valid_length")

    def test_partial_genes_null_with_a_bundle(self):
        cfg = self._write("c.json", '{"partial_genes": null, "partial_genes_bundle": "/dir"}')
        p = run.build_parser()
        self.assertIs(run.resolve_cfg_kwargs(p, p.parse_args(["x.fa", "-c", cfg]))["partial_genes"], True)

    def test_cuda_device_index_out_of_range(self):
        fa = self._write("a.fa", ">a\nACGT\n")
        with patch("torch.cuda.is_available", return_value=True), patch("torch.cuda.device_count", return_value=1):
            self.assertUserError([fa, "--ckpt", "/m.pt", "--device", "cuda:3", "-o", self.d], "only 1 CUDA device")

    def test_invalid_device_string(self):
        fa = self._write("a.fa", ">a\nACGT\n")
        self.assertUserError([fa, "--ckpt", "/m.pt", "--device", "gpu0", "-o", self.d], "not a valid device")

    def test_headerless_fasta(self):
        fa = self._write("a.fa", "ACGTACGT\n>a\nACGT\n")
        self.assertUserError([fa, "--ckpt", "/m.pt", "--device", "cpu", "-o", self.d], "FASTA header")

    def test_binary_and_corrupt_gzip_fasta(self):
        binary = self._write("b.fa", b">a\nAC\xff\xfeGT\n", mode="wb")
        self.assertUserError([binary, "--ckpt", "/m.pt", "--device", "cpu", "-o", self.d], "not a readable FASTA")
        truncated = self._write("t.fa.gz", gzip.compress(b">a\nACGTACGT\n" * 50)[:-12], mode="wb")
        not_gzip = self._write("n.fa.gz", b">a\nACGT\n", mode="wb")
        for path in (truncated, not_gzip):
            with self.subTest(path=os.path.basename(path)):
                self.assertUserError([path, "--ckpt", "/m.pt", "--device", "cpu", "-o", self.d], "not a readable FASTA")

    def test_non_fasta_input_on_the_cpp_engine(self):
        """The C++ path checks each input's first line before the engine reads it: the Python path's errors."""
        binary = self._write("b.fa", b"\x89PNG\r\n\x1a\n", mode="wb")
        not_gzip = self._write("n.fa.gz", b">a\nACGT\n", mode="wb")
        headerless = self._write("h.fa", "ACGTACGT\n>a\nACGT\n")
        cpp = cpp_backend.Choice("cpp", dgf_infer="/nonexistent/dgf_infer")
        with patch.object(cpp_backend, "choose", return_value=cpp):
            for path, needle in (
                (binary, "readable FASTA"),
                (not_gzip, "readable FASTA"),
                (headerless, "FASTA header"),
            ):
                with self.subTest(os.path.basename(path)):
                    self.assertUserError([path, "--ckpt", "/m.pt", "-o", self.d], needle)

    def test_says_why_the_cpp_engine_is_not_used(self):
        """Unless quiet, a Python backend run names the reason (the stand-in pipeline stops it at the prediction)."""
        fa = self._write("a.fa", ">a\nACGT\n")
        for quiet in (False, True):
            err = io.StringIO()
            python = cpp_backend.Choice("python", reason="not deployed for m on this GPU", quiet=quiet)
            with patch.object(cpp_backend, "choose", return_value=python), redirect_stderr(err):
                with patch("gene_finder.inference.pipeline.GenePredictionPipeline", _ReadingPipeline):
                    with self.assertRaises(AssertionError):
                        run.main([fa, "--ckpt", "/m.pt", "--device", "cpu", "-o", self.d, "--progress", "blank"])
            shown = "C++ engine not used: not deployed for m on this GPU\n" in err.getvalue()
            self.assertEqual(shown, not quiet)

    def test_other_errors_keep_their_traceback(self):
        class _Broken(_ReadingPipeline):
            def __init__(self, **kw):
                raise RuntimeError("a real bug")

        fa = self._write("a.fa", ">a\nACGT\n")
        with patch("gene_finder.inference.pipeline.GenePredictionPipeline", _Broken):
            with self.assertRaises(RuntimeError):
                run.main([fa, "--ckpt", "/m.pt", "--device", "cpu", "-o", self.d])

    def test_setting_out_of_range(self):
        fa = self._write("a.fa", ">a\nACGT\n")
        argv = [fa, "--ckpt", "/m.pt", "--threshold", "1.5", "--device", "cpu", "-o", self.d]
        self.assertUserError(argv, "threshold must be in [0, 1], got 1.5")

    @unittest.skipUnless(DEFAULT_CKPT.exists(), f"default model missing: {DEFAULT_CKPT}")
    def test_missing_gbm_model(self):
        from gene_finder.inference.pipeline import GenePredictionPipeline

        fa = self._write("a.fa", ">a\nACGT\n")
        rr = os.path.join(self.d, "nosuch.reranker.bin")
        argv = [fa, "--ckpt", str(DEFAULT_CKPT), "--reranker-model", rr, "--device", "cpu", "-o", self.d]
        self.assertUserError(argv, f"--reranker-model not found: {rr}", pipeline=GenePredictionPipeline)

    def test_missing_checkpoint(self):
        from gene_finder.inference.pipeline import GenePredictionPipeline

        fa = self._write("a.fa", ">a\nACGT\n")
        ckpt = os.path.join(self.d, "nosuch.pt")
        argv = [fa, "--ckpt", ckpt, "--device", "cpu", "-o", self.d]
        self.assertUserError(argv, f"checkpoint not found: {ckpt}", pipeline=GenePredictionPipeline)


@unittest.skipUnless(DEFAULT_CKPT.exists(), f"default model missing: {DEFAULT_CKPT}")
class TestPartialGenesUserErrors(_Base):
    """The real pipeline (default model on the CPU) refuses a bad ``--partial-genes`` setup before scoring."""

    def _main(self, *extra):
        argv = [str(CONTIGS), "--ckpt", str(DEFAULT_CKPT), "--device", "cpu", "-o", self.d, "--partial-genes"]
        with self.assertRaises(SystemExit) as cm:
            run.main(argv + list(extra))
        msg = str(cm.exception.code)
        self.assertTrue(msg.startswith("Error: "), msg)
        return msg

    def test_missing_bundle_names_the_flag(self):
        msg = self._main("--partial-genes-bundle", os.path.join(self.d, "nowhere"))
        self.assertIn("--partial-genes-bundle", msg)

    def test_incompatible_config(self):
        """A setting the partial-gene assets were not fitted under, named through the option that set it."""
        self.assertIn("incompatible inference configuration", self._main("--orf-min", "120"))


class TestFastaFormatError(_Base):
    def test_is_a_value_error(self):
        path = self._write("a.fa", "text\n>a\nACGT\n")
        with self.assertRaises(ValueError):
            list(iter_fasta_records(path))
        with self.assertRaises(FastaFormatError):
            list(iter_fasta_records(path))


class TestCoordsAlias(unittest.TestCase):
    def test_half_open_spellings(self):
        df = pd.DataFrame({"start": [0], "stop": [9], "length": [9]})
        self.assertIs(apply_coord_convention(df, "half-open"), df)
        self.assertIs(apply_coord_convention(df, "half_open"), df)
        self.assertEqual(int(apply_coord_convention(df, "closed")["start"][0]), 1)
        with self.assertRaises(ValueError):
            apply_coord_convention(df, "one-based")


if __name__ == "__main__":
    unittest.main()
