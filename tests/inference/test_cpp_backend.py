"""``predict --backend``: the backend choice, the ``dgf_infer`` flags of predict's settings, and the C++ path's output
folder, checked against a stand-in ``dgf_infer`` (CPU only) that writes its files with the Python writers: the pooled
files must be what the Python backend writes for the same calls. On a machine with a deployed engine, the real
engine's files are compared with a direct ``dgf_infer`` run."""

import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd

from gene_finder.inference import cpp_backend, deploy, run
from gene_finder.utils import default_paths
from gene_finder.utils.hashing import sha256_file

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CKPT = REPO / "models" / "genemodel" / "lean_cl1_edge.pt"
CONTIGS = REPO / "tests" / "inference" / "data" / "partial_genes" / "contigs.fa"


def _engine_doc(ckpt=DEFAULT_CKPT):
    """The post-processing fields ``deploy`` writes into an engine sidecar for ``ckpt``."""
    sc = {}
    deploy._refresh_post_process(sc, str(ckpt))
    return sc


@unittest.skipUnless(DEFAULT_CKPT.exists(), "default model missing")
class EngineFlagsTest(unittest.TestCase):
    def setUp(self):
        self.engine = _engine_doc()

    def flags(self, **cfg):
        return cpp_backend.engine_flags({"ckpt_path": str(DEFAULT_CKPT), **cfg}, self.engine)

    def test_defaults_need_no_flag(self):
        self.assertEqual(self.flags(), ([], ""))
        self.assertEqual(self.flags(device="cuda:0", tqdm_bar=False, genetic_code="contig", wis_enabled=True), ([], ""))

    def test_each_setting_maps_to_its_flag(self):
        cases = {
            "--genetic-code 4": dict(genetic_code=4),
            "--genetic-code file": dict(genetic_code="file"),  # the same word on both sides since 0.3.0
            "--two-table-scoring": dict(genetic_code="contig", two_table_scoring=True),
            "-m 120 -M 5000": dict(orf_valid_length=(120, 5000)),
            "-t 0.4 --no-length-threshold": dict(threshold=0.4, length_threshold_enabled=False),
            "--no-wis --overlap-budget 30 --wis-weight score --wis-per-strand": dict(
                wis_enabled=False, wis_overlap_budget=30, wis_weight_fn="score", wis_cross_strand=False
            ),
            "--no-keep-argmax-with-wis --no-gbm": dict(keep_argmax_with_wis=False, gbm_reranker_enabled=False),
            "-K 3 --partial-genes": dict(top_k_per_stop_frame=3, partial_genes=True),
            "--length-bins [[300, 0.6], [null, 0.4]]": dict(length_threshold_bins=[(300, 0.6), (None, 0.4)]),
        }
        for want, cfg in cases.items():
            with self.subTest(want):
                flags, why = self.flags(**cfg)
                self.assertEqual(why, "")
                self.assertEqual(" ".join(flags), want)

    def test_reranker_options_ignored_without_reranker(self):
        off = dict(gbm_reranker_enabled=False, gbm_reranker_path="/x/rr.bin", auto_gbm=False, auto_gbm_min_len=5)
        self.assertEqual(self.flags(**off), (["--no-gbm"], ""))
        self.assertEqual(
            self.flags(gbm_reranker_path="/x/rr.bin")[1], "--reranker-model is not supported by the C++ engine"
        )

    def test_argmax_derived_from_the_wis_settings(self):
        """A -c snapshot of --no-keep-argmax-with-wis records the argmax InferenceConfig derives: no Python-only option."""
        derived = dict(max_score_per_stop_frame=False, keep_argmax_with_wis=False)
        self.assertEqual(self.flags(**derived), (["--no-keep-argmax-with-wis"], ""))
        self.assertIn("not supported by the C++ engine", self.flags(max_score_per_stop_frame=False)[1])

    def test_missing_partial_assets_named(self):
        on = dict(partial_genes=True, partial_genes_bundle="/no/such/dir")
        self.assertEqual(self.flags(**on), ([], "--partial-genes-bundle /no/such/dir not found"))

    def test_partial_assets_dir(self):
        with tempfile.TemporaryDirectory() as d:
            bundle = os.path.join(d, "v3_bundle.json")
            for name in ("v3_bundle.json", "mine.json"):
                Path(d, name).write_text("{}")
            on = dict(partial_genes=True)
            self.assertEqual(
                self.flags(**on, partial_genes_bundle=bundle)[0], ["--partial-genes", "--partial-assets", d]
            )
            self.assertEqual(self.flags(**on, partial_genes_bundle=d)[0], ["--partial-genes", "--partial-assets", d])
            self.assertEqual(self.flags(partial_genes_bundle=d), ([], ""))  # ignored without --partial-genes
            flags, why = self.flags(partial_genes_bundle=os.path.join(d, "mine.json"), **on)
            self.assertIn("file not named v3_bundle.json is not supported", why)

    def test_settings_without_a_flag_name_the_option(self):
        for cfg, option in (
            (dict(precision="fp32"), "--precision"),
            (dict(batch_size=4096), "--batch-size"),
            (dict(auto_gbm_min_len=5000), "--reranker-min-len"),
            (dict(gbm_reranker_path="/x/other.reranker.bin"), "--reranker-model"),
            (dict(max_score_per_stop_frame=False), "max_score_per_stop_frame"),
            (dict(length_threshold_bins_gbm=[(None, 0.1)]), "length_threshold_bins_gbm"),
        ):
            with self.subTest(option):
                flags, why = self.flags(**cfg)
                self.assertEqual(flags, [])
                self.assertEqual(why, f"{option} is not supported by the C++ engine")

    def test_the_reason_reads_as_a_sentence(self):
        """--reranker all is one value of an option, so it is not printed as a flag; --no-tensor-cores is one."""
        for cfg, why in (
            (dict(auto_gbm=False), "the C++ engine cannot re-rank every contig (--reranker all)"),
            (dict(use_tensor_cores=False), "--no-tensor-cores is not supported by the C++ engine"),
        ):
            with self.subTest(why):
                flags, said = self.flags(**cfg)
                self.assertEqual(flags, [])
                self.assertEqual(said, why)

    def test_thresholds_off_without_bins(self):
        choice = cpp_backend.Choice("cpp", device=0, engine=self.engine)
        for bins in (None, []):
            with self.subTest(bins=bins):
                cfg = dict(length_threshold_enabled=False, length_threshold_bins=bins)
                self.assertEqual(self.flags(**cfg), (["--no-length-threshold"], ""))
                snapshot = cpp_backend.config_snapshot(choice, {"ckpt_path": str(DEFAULT_CKPT), **cfg}, False)
                self.assertFalse(snapshot["length_threshold_enabled"])

    def test_partial_genes_always_said(self):
        # the engine's own default is on, so off needs its flag (also from the snapshot of an earlier run)
        self.assertEqual(self.flags(partial_genes=True), (["--partial-genes"], ""))
        self.assertEqual(self.flags(partial_genes=False), (["--no-partial-genes"], ""))

    def test_partial_genes_unless_told_otherwise(self):
        ckpt = {"ckpt_path": str(DEFAULT_CKPT), "partial_genes": None}
        sidecar = str(DEFAULT_CKPT.with_suffix(".singlepass.json"))
        engine = {**self.engine, "partial_genes": {"dir": DEFAULT_CKPT.stem + ".partial"}}

        def off(engine=engine, **cfg):
            return cpp_backend._partial_unavailable({**ckpt, **cfg}, engine, sidecar)

        self.assertEqual(off(), "")
        self.assertEqual(off(genetic_code=4, orf_valid_length=(90, 200000)), "")
        self.assertIn("orf_valid_length", off(orf_valid_length=(60, 100000)))
        self.assertIn("length-conditional thresholds", off(threshold=0.4, length_threshold_enabled=False))
        self.assertEqual(off(engine={**engine, "reranker": "m.reranker.bin"}, keep_argmax_with_wis=False), "")
        self.assertIn("per-stop argmax", off(keep_argmax_with_wis=False, gbm_reranker_enabled=False))
        damaged = {**engine["partial_genes"], "files": {"v3_hexamer.bin": "0" * 64}}
        self.assertIn("v3_hexamer.bin is not the file it was", off(engine={**self.engine, "partial_genes": damaged}))
        self.assertIn("no partial-gene assets", off(engine={**self.engine, "partial_genes": None}))
        self.assertIn("v3_bundle.json is missing", off(engine={**self.engine, "partial_genes": {"dir": "gone"}}))

    def test_a_run_snapshot_needs_no_flag(self):
        # -c inference_config.json of an earlier run: every key present, the thresholds the engine's own
        choice = cpp_backend.Choice("cpp", device=0, engine=self.engine)
        snapshot = cpp_backend.config_snapshot(choice, {"ckpt_path": str(DEFAULT_CKPT)}, True)
        snapshot["threshold"] = None  # (resolve_cfg_kwargs drops a null threshold)
        cfg = {k: v for k, v in snapshot.items() if k != "threshold"}
        self.assertEqual(cpp_backend.engine_flags(cfg, self.engine), (["--no-partial-genes"], ""))


@unittest.skipUnless(DEFAULT_CKPT.exists(), "default model missing")
class ConfigSnapshotTest(unittest.TestCase):
    def test_same_as_the_python_backend(self):
        """inference_config.json of a C++ run is the one the Python backend writes for the same settings."""
        from gene_finder.inference.pipeline import GenePredictionPipeline

        for cfg in ({}, {"gbm_reranker_enabled": False}, {"threshold": 0.4, "length_threshold_enabled": False}):
            with self.subTest(cfg=cfg):
                cfg_kwargs = {"ckpt_path": str(DEFAULT_CKPT), **cfg}
                pipeline = GenePredictionPipeline(**cfg_kwargs, device="cpu", tqdm_bar=False)
                python = asdict(pipeline.cfg)
                choice = cpp_backend.Choice("cpp", device=0, engine=_engine_doc())
                cpp = cpp_backend.config_snapshot(choice, cfg_kwargs, False)
                python["device"] = cpp["device"]
                self.assertEqual(json.dumps(cpp, default=str), json.dumps(python, default=str))


class ChooseTest(unittest.TestCase):
    """cpp_backend.choose with the machine mocked: dgf_infer, the GPU, the deployed engine."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.tmp.name
        self.exe = os.path.join(d, "dgf_infer")
        Path(self.exe).write_text("#!/bin/sh\n")
        os.chmod(self.exe, 0o755)
        self.ckpt = os.path.join(d, "lean_cl1_edge.pt")
        Path(self.ckpt).write_bytes(b"weights")
        engine_dir = os.path.join(d, "engines", "GPU_X_sm86_trt10.16.1.11", "lean_cl1_edge")
        os.makedirs(engine_dir)
        self.sidecar = os.path.join(engine_dir, "lean_cl1_edge.singlepass.json")
        Path(self.sidecar).write_text(json.dumps({"score_threshold": 0.5}))
        self.log = os.path.join(engine_dir, "deploy.json")
        Path(self.log).write_text(json.dumps({"checkpoint": self.ckpt, "checkpoint_sha256": sha256_file(self.ckpt)}))
        self.patches = [
            mock.patch.object(default_paths, "default_dgf_infer", lambda: self.exe),
            mock.patch.object(deploy, "driver_gpu_name", lambda device=0: None),
            mock.patch.object(deploy, "gpu_identity", lambda device=0: ("GPU X", "GPU_X_sm86")),
            mock.patch.object(deploy, "gpu_listed", lambda device=0: True),
            mock.patch.object(deploy, "installed_trt_version", lambda: "10.16.1.11"),
            mock.patch.object(deploy, "default_out_root", lambda: os.path.join(d, "engines")),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def choose(self, requested="auto", stems=None, **cfg):
        return cpp_backend.choose(requested, {"ckpt_path": self.ckpt, **cfg}, ["/g/a.fa"], stems)

    def test_cpp_when_installed_and_deployed(self):
        c = self.choose()
        self.assertEqual((c.backend, c.dgf_infer, c.sidecar, c.device, c.gpu, c.trt), (
            "cpp", self.exe, self.sidecar, 0, "GPU X", "10.16.1.11"))  # fmt: skip
        self.assertEqual(self.choose(device="cuda:1").device, 1)
        self.assertEqual(self.choose(genetic_code=4).flags, ["--genetic-code", "4"])
        self.assertEqual(
            cpp_backend.backend_line(c, "lean_cl1_edge"),
            "Backend: C++ engine (TensorRT 10.16.1.11, model lean_cl1_edge) on GPU X",
        )

    def test_gpu_named_by_the_driver_needs_no_nvidia_smi(self):
        with (
            mock.patch.object(deploy, "driver_gpu_name", lambda device=0: "GPU X"),
            mock.patch.object(deploy, "gpu_identity", side_effect=AssertionError("nvidia-smi called")),
        ):
            c = self.choose()
        self.assertEqual((c.backend, c.sidecar, c.gpu), ("cpp", self.sidecar, "GPU X"))
        with mock.patch.object(deploy, "driver_gpu_name", lambda device=0: "GPU Y"):  # no engine under that name
            c = self.choose()
        self.assertEqual((c.backend, c.sidecar, c.gpu), ("cpp", self.sidecar, "GPU X"))

    def test_nothing_deployed_needs_no_nvidia_smi(self):
        os.remove(self.sidecar)
        with (
            mock.patch.object(deploy, "driver_gpu_name", lambda device=0: "GPU X"),
            mock.patch.object(deploy, "gpu_identity", side_effect=AssertionError("nvidia-smi called")),
        ):
            c = self.choose()
        self.assertEqual(c.backend, "python")
        self.assertIn("not deployed for lean_cl1_edge on this GPU and TensorRT 10.16.1.11", c.reason)

    def test_missing_checkpoint_left_to_python(self):
        """A deployed engine of that name, but no checkpoint file: the Python backend reports it as a user error."""
        os.remove(self.ckpt)
        c = self.choose()
        self.assertEqual((c.backend, c.reason, c.quiet), ("python", f"checkpoint not found: {self.ckpt}", True))

    def test_python_says_why(self):
        self.assertEqual((self.choose("python").backend, self.choose("python").quiet), ("python", True))
        c = self.choose(device="cpu")
        self.assertEqual((c.backend, c.quiet), ("python", True))
        c = self.choose(precision="fp32")
        self.assertEqual(
            (c.backend, c.reason, c.quiet), ("python", "--precision is not supported by the C++ engine", False)
        )
        c = self.choose(stems=["a", "b", "a"])
        self.assertIn("two inputs share the file name a", c.reason)
        Path(self.log).write_text(json.dumps({"checkpoint_sha256": "0" * 64}))  # deployed from other weights
        self.assertIn("built from another checkpoint", self.choose().reason)

    def test_partial_genes_off_on_an_older_engine(self):
        # before 0.3.0: no --no-partial-genes, and off without it
        Path(self.exe).write_text("#!/bin/sh\necho '  --partial-genes  Also call'\n")
        self.assertEqual(self.choose(partial_genes=False).flags, [])
        Path(self.exe).write_text("#!/bin/sh\necho '  --no-partial-genes  --partial-genes'\n")
        self.assertEqual(self.choose(partial_genes=False).flags, ["--no-partial-genes"])

    def test_odd_paths_run_on_python(self):
        c = cpp_backend.choose("auto", {"ckpt_path": self.ckpt}, ["/g/a.fa "], None)
        self.assertIn("has a tab, a line break, a trailing space or a non-UTF-8 byte", c.reason)
        c = cpp_backend.choose("auto", {"ckpt_path": self.ckpt}, ["/g/a\udce9.fa"], None)  # a Latin-1 file name
        self.assertIn("non-UTF-8 byte", c.reason)
        with mock.patch("os.getcwd", return_value="/data"):
            c = cpp_backend.choose("auto", {"ckpt_path": self.ckpt}, ["/g/a.fa"], None, "run\t1")
            self.assertIn("the output path '/data/run\\t1' has a tab, a line break or a non-UTF-8 byte", c.reason)
            self.assertEqual(
                cpp_backend.choose("auto", {"ckpt_path": self.ckpt}, ["/g/a.fa"], None, " out").backend, "cpp"
            )
        with mock.patch("os.getcwd", return_value="/data/proj\udce9"):
            c = cpp_backend.choose("auto", {"ckpt_path": self.ckpt}, ["a.fa"], None, "/out")
            self.assertIn("the input path '/data/proj\\udce9/a.fa' has", c.reason)
            c = cpp_backend.choose("auto", {"ckpt_path": self.ckpt}, ["/g/a.fa"], None, "out")
            self.assertIn("the output path '/data/proj\\udce9/out' has", c.reason)
        with mock.patch.object(deploy, "gpu_identity", lambda device=0: None):  # no GPU: that is the reason
            c = self.choose(stems=["a", "a"])
        self.assertEqual((c.reason, c.quiet), ("no NVIDIA GPU found", True))

    def test_files_changed_since_the_deploy_run_on_python(self):
        base = os.path.splitext(self.ckpt)[0]
        Path(base + ".thresholds.json").write_text(Path(str(DEFAULT_CKPT)[:-3] + ".thresholds.json").read_text())
        Path(base + ".reranker.bin").write_bytes(b"trees")
        os.makedirs(base + ".partial")
        Path(base + ".partial", "v3_bundle.json").write_text("{}")
        engine = deploy._refresh_post_process({"score_threshold": 0.5}, self.ckpt)
        deploy.install_reranker(engine, os.path.dirname(self.sidecar), "lean_cl1_edge")
        engine["partial_genes"] = {"dir": "lean_cl1_edge.partial", "files": {"v3_bundle.json": sha256_file(base + ".partial/v3_bundle.json")}}  # fmt: skip
        Path(self.sidecar).write_text(json.dumps(engine))
        self.assertEqual(self.choose(partial_genes=True).backend, "cpp")

        Path(base + ".partial", "v3_bundle.json").write_text('{"retuned": true}')
        self.assertIn("lean_cl1_edge partial-gene assets changed", self.choose(partial_genes=True).reason)
        self.assertEqual(self.choose().backend, "cpp")  # the engine's own assets are not used without them
        elsewhere = os.path.join(self.tmp.name, "assets")  # deployed with --partial-assets: compared with those
        os.makedirs(elsewhere)
        Path(elsewhere, "v3_bundle.json").write_text("{}")
        engine["partial_genes"]["source"] = elsewhere
        Path(self.sidecar).write_text(json.dumps(engine))
        self.assertEqual(self.choose(partial_genes=True).backend, "cpp")
        del engine["partial_genes"]  # deployed without them (their check failed, or tune-partial ran after)
        Path(self.sidecar).write_text(json.dumps(engine))
        with self.assertLogs(cpp_backend.logger, "WARNING") as log:  # not asked for: the engine runs without them
            c = self.choose(partial_genes=None)
        self.assertEqual((c.backend, "--no-partial-genes" in c.flags), ("cpp", True))
        self.assertIn("Partial genes are off", log.output[0])
        c = self.choose(partial_genes=True)
        self.assertIn("the deployed lean_cl1_edge engine has no partial-gene assets (run 'gene-finder deploy", c.reason)
        Path(base + ".reranker.bin").write_bytes(b"retuned trees")
        c = self.choose()
        self.assertEqual(c.backend, "python")
        self.assertIn(
            "lean_cl1_edge re-ranker changed since its engine was deployed (run 'gene-finder deploy", c.reason
        )
        self.assertEqual(self.choose(gbm_reranker_enabled=False).backend, "cpp")
        thresholds = json.loads(Path(base + ".thresholds.json").read_text())
        thresholds["length_threshold_bins"][0][1] = 0.7
        Path(base + ".thresholds.json").write_text(json.dumps(thresholds))
        self.assertIn("length thresholds changed", self.choose(gbm_reranker_enabled=False).reason)

    def test_not_deployed_or_not_installed(self):
        with mock.patch.object(deploy, "installed_trt_version", lambda: "10.17.0.1"):
            c = self.choose()
        self.assertEqual(c.backend, "python")
        self.assertIn("not deployed for lean_cl1_edge on this GPU and TensorRT 10.17.0.1", c.reason)
        self.assertIn(f"gene-finder deploy --ckpt {self.ckpt}", c.reason)  # not a shipped model
        os.remove(self.exe)
        c = self.choose()
        self.assertEqual((c.backend, c.quiet), ("python", False))
        self.assertIn('pip install "deepgenefinder[cuda13]"', c.reason)
        with mock.patch.object(deploy, "gpu_listed", lambda device=0: False):  # and no GPU: nothing to suggest
            self.assertTrue(self.choose().quiet)

    def test_no_gpu(self):
        with mock.patch.object(deploy, "gpu_identity", lambda device=0: None):
            c = self.choose()
        self.assertEqual((c.backend, c.quiet), ("python", True))

    def test_backend_cpp_exits_with_the_reason(self):
        with self.assertRaises(SystemExit) as e:
            self.choose("cpp", device="cpu")
        self.assertEqual(str(e.exception), "Error: --backend cpp: it runs on a CUDA GPU, not --device cpu")
        with mock.patch.object(deploy, "gpu_identity", lambda device=0: None), self.assertRaises(SystemExit) as e:
            self.choose("cpp")
        self.assertIn("no NVIDIA GPU found", str(e.exception))

    def test_deploy_hint(self):
        shipped = os.path.dirname(default_paths.DEFAULT_CKPT)
        self.assertEqual(cpp_backend._deploy_hint(os.path.join(shipped, "lean_cl1_edge.pt")), "gene-finder deploy")
        self.assertEqual(
            cpp_backend._deploy_hint(os.path.join(shipped, "lean_cl1_edge_fast_c032.pt")),
            "gene-finder deploy --model c032",
        )
        self.assertEqual(cpp_backend._deploy_hint("/x/my.pt"), "gene-finder deploy --ckpt /x/my.pt")

    def test_unchanged_checkpoint_is_not_hashed_again(self):
        log = json.loads(Path(self.log).read_text())
        Path(self.log).write_text(json.dumps({**log, "checkpoint_stat": deploy.checkpoint_stat(self.ckpt)}))
        with mock.patch("gene_finder.utils.hashing.sha256_file", side_effect=AssertionError("hashed")):
            self.assertEqual(self.choose().backend, "cpp")
        Path(self.ckpt).write_bytes(b"retrained")
        self.assertIn("built from another checkpoint", self.choose().reason)

    def test_engines_deployed_before_the_checkpoint_hash(self):
        Path(self.log).write_text(json.dumps({"checkpoint": self.ckpt}))  # the same file
        self.assertTrue(cpp_backend._same_checkpoint(self.sidecar, self.ckpt))
        other = os.path.join(self.tmp.name, "other.pt")
        Path(other).write_bytes(b"other weights")
        self.assertFalse(cpp_backend._same_checkpoint(self.sidecar, other))
        Path(self.log).write_text(json.dumps({"checkpoint": "/gone/lean_cl1_edge.pt"}))  # nothing to compare
        self.assertTrue(cpp_backend._same_checkpoint(self.sidecar, other))

    def test_unfinished_deploy_runs_on_python(self):
        Path(self.log).write_text('{"checkpoint_sha')
        self.assertIn("its deploy did not finish", self.choose().reason)
        os.remove(self.log)
        self.assertIn("its deploy did not finish", self.choose().reason)


class StopOnSignalsTest(unittest.TestCase):
    def test_sigterm_ends_the_run_and_the_handler_is_restored(self):
        before = signal.signal(signal.SIGTERM, signal.SIG_DFL)
        try:
            with self.assertRaises(SystemExit) as e, cpp_backend._stop_on_signals():
                signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
            self.assertEqual(e.exception.code, 128 + signal.SIGTERM)
            self.assertIs(signal.getsignal(signal.SIGTERM), signal.SIG_DFL)
        finally:
            signal.signal(signal.SIGTERM, before)

    def test_an_ignored_signal_stays_ignored(self):
        old = signal.signal(signal.SIGHUP, signal.SIG_IGN)
        try:
            with cpp_backend._stop_on_signals():
                self.assertIs(signal.getsignal(signal.SIGHUP), signal.SIG_IGN)
        finally:
            signal.signal(signal.SIGHUP, old)


class HelpersTest(unittest.TestCase):
    def test_parse_stats(self):
        line = "STATS\tfasta=/g/a=b.fa\toutput=/o/0/p.gff3\tcontigs=3\tbp=1200\tgenetic_code=11\tgenes=7\tpartial_genes=2\tms=12.5\n"
        self.assertEqual(
            cpp_backend.parse_stats(line),
            {"fasta": "/g/a=b.fa", "output": "/o/0/p.gff3", "contigs": 3, "bp": 1200, "genetic_code": 11, "genes": 7,
             "partial_genes": 2, "ms": 12.5},
        )  # fmt: skip

    def test_renumber(self):
        data = b"h\n" + b"".join(b"c\tID=gene_%d;score=1\n" % k for k in range(1, 12))
        self.assertIs(cpp_backend.renumber(data, b"\tID=gene_", 0), data)
        got = cpp_backend.renumber(data, b"\tID=gene_", 95)
        self.assertEqual(got, b"h\n" + b"".join(b"c\tID=gene_%d;score=1\n" % (k + 95) for k in range(1, 12)))
        with self.assertRaises(RuntimeError):
            cpp_backend.renumber(b"c\tID=gene_2;\n", b"\tID=gene_", 5)

    def test_summary_row(self):
        rec = {"contigs": 2, "bp": 900, "genes": 4, "partial_genes": 1, "genetic_code": 4, "ms": 1234.5678}
        row = cpp_backend.summary_row("a.fa", rec, partial_on=True)
        self.assertEqual(row, {"file": "a.fa", "contigs": 2, "bp": 900, "genes": 4, "partial_genes": 1,
                               "genetic_code": 4, "seconds": 1.235, "contig_tables": None})  # fmt: skip
        row = cpp_backend.summary_row("a.fa", {**rec, "contig_tables": "4:1,11:1"}, partial_on=True)
        self.assertEqual(row["contig_tables"], "4:1,11:1")
        self.assertIsNone(cpp_backend.summary_row("a.fa", rec, partial_on=False)["partial_genes"])
        self.assertIsNone(cpp_backend.summary_row("e.fa", {**rec, "contigs": 0}, True)["genetic_code"])


# A stand-in dgf_infer: reads the manifest, writes each genome's requested files with the Python writers (byte-
# identical to the engine's), then prints the --stats lines in reverse order (as genomes on several pipelines can
# finish). Calls: one 90 bp "gene" per 300 bp of each record.
FAKE_ENGINE = textwrap.dedent("""\
    import os, sys
    sys.path.insert(0, {repo!r})
    from tests.inference.test_cpp_backend import fake_calls, write_genome
    args = sys.argv[1:]
    if os.environ.get("FAKE_ENGINE_FAIL"):
        sys.stderr.write("[DGF] loading\\nError: boom\\n")
        sys.exit(1)
    fmts = args[args.index("-f") + 1].split(",")
    coords = args[args.index("--coords") + 1].replace("-", "_")
    stats = []
    for line in open(args[args.index("--manifest") + 1]):
        fasta, out = line.rstrip("\\n").split("\\t")
        df, names = fake_calls(fasta)
        write_genome(df, names, out, fmts, "--faa" in args, "--ffn" in args, coords)
        bp = sum(len(s) for _, s in __import__("gene_finder.preprocess.fasta", fromlist=["x"]).iter_fasta_records(fasta))
        stats.append(f"STATS\\tfasta={{fasta}}\\toutput={{out}}\\tcontigs={{len(names)}}\\tbp={{bp}}\\tgenetic_code=11\\t"
                     f"genes={{len(df)}}\\tpartial_genes=0\\tms=1.5"
                     + ("" if os.environ.get("FAKE_ENGINE_OLD") else f"\\tcontig_tables=11:{{len(names)}}"))
    sys.stderr.write("[DGF] Loaded re-ranker\\nWarning: something to know\\n")
    sys.stderr.write("[DGF] device order " + os.environ.get("CUDA_DEVICE_ORDER", "-") + "\\n")
    for s in reversed(stats):
        print(s, flush=True)
        __import__("time").sleep(float(os.environ.get("FAKE_ENGINE_GAP", 0)))
    if os.environ.get("FAKE_ENGINE_DONE"):
        open(os.environ["FAKE_ENGINE_DONE"], "w").close()
    """)


def fake_calls(fasta):
    """The stand-in engine's calls for ``fasta`` (a predictions frame, 0-based) and its record names."""
    from gene_finder.preprocess.fasta import iter_fasta_records

    rows, names = [], []
    for name, seq in iter_fasta_records(fasta):
        names.append(name)
        for k in range(len(seq) // 300):
            rows.append((name, k * 300, k * 300 + 90, "+-"[k % 2], k % 3, round(0.5 + (k % 49) / 100, 6), 90))
    cols = ["sequence_id", "start", "stop", "strand", "frame", "score", "length"]
    return pd.DataFrame(rows, columns=cols), names


def _fasta_args(df, labels):
    n = len(df)
    return dict(proteins=["M" + "A" * 29] * n, tables=[11] * n, labels=labels), dict(
        cds=["ATG" + "GCA" * 29] * n, labels=labels
    )


def write_genome(df, names, out, fmts, faa, ffn, coords, labels=None):
    """One genome's (or, for the expected pooled files, all genomes') files as dgf_infer -f / --faa / --ffn names them."""
    from gene_finder.inference.output_writers import write_bed, write_csv, write_gff3, write_tsv
    from gene_finder.inference.protein import contig_labels, write_faa, write_ffn

    base = os.path.splitext(out)[0]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    writers = {
        "gff3": write_gff3,
        "bed": write_bed,
        "tsv": lambda d, p: write_tsv(d, p, coords=coords),
        "csv": lambda d, p: write_csv(d, p, coords=coords),
    }
    for i, f in enumerate(fmts):
        if f in writers:
            writers[f](df, out if i == 0 else f"{base}.{f}")
    if labels is None:
        by_name = dict(zip(names, contig_labels(names)[0]))
        labels = [by_name[s] for s in df["sequence_id"]]
    faa_kw, ffn_kw = _fasta_args(df, labels)
    if faa or fmts[0] == "faa":
        write_faa(df, f"{base}.faa", **faa_kw)
    if ffn or fmts[0] == "ffn":
        write_ffn(df, f"{base}.ffn", **ffn_kw)


class FakeEngineRunTest(unittest.TestCase):
    """cpp_backend.run end to end against the stand-in engine."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.exe = d / "dgf_infer"
        self.exe.write_text(f"#!{sys.executable}\n" + FAKE_ENGINE.format(repo=str(REPO)))
        self.exe.chmod(self.exe.stat().st_mode | stat.S_IEXEC)
        self.genomes = d / "genomes"
        self.genomes.mkdir()
        (self.genomes / "alpha.fa").write_text(">c1 x\n" + "ACGT" * 400 + "\n>c2\n" + "GGCC" * 200 + "\n")
        (self.genomes / "beta.fasta").write_text(">c1\n" + "TTGA" * 600 + "\n")  # the same contig name as alpha's
        (self.genomes / "gamma.fa").write_text("")  # no record
        self.files = sorted(str(p) for p in self.genomes.iterdir())
        self.choice = cpp_backend.Choice("cpp", dgf_infer=str(self.exe), sidecar=str(d / "e.json"))

    def tearDown(self):
        self.tmp.cleanup()

    def run_engine(
        self,
        out,
        out_formats,
        faa=False,
        ffn=False,
        per_genome=False,
        report=None,
        stats=None,
        coords="closed",
        header=(),
    ):
        os.makedirs(out, exist_ok=True)
        args = SimpleNamespace(output_dir=out, fasta=str(self.genomes), coords=coords, verbose=False)
        stems = [run._fasta_stem(os.path.basename(f)) for f in self.files]
        out_dirs = None
        if per_genome:
            out_dirs = [os.path.join(out, s) for s in stems]
            for o in out_dirs:
                os.makedirs(o)
        display = mock.MagicMock()
        made, preloaded = [], []
        started = threading.Event()

        def new_display():
            made.append(popen.call_count)
            return display

        def preload(*a):
            preloaded.append(popen.call_count)
            started.set()
            real_preload(*a)

        real_preload = cpp_backend._preload
        with (
            mock.patch.object(cpp_backend.subprocess, "Popen", wraps=subprocess.Popen) as popen,
            mock.patch.object(cpp_backend, "_preload", side_effect=preload),
        ):
            seconds, shown = cpp_backend.run(
                self.choice, self.files, [os.path.getsize(f) for f in self.files], args=args, out_formats=out_formats,
                want_faa=faa, want_ffn=ffn, new_display=new_display, header=header, out_dirs=out_dirs, stems=stems,
                report=report, stats=stats,
            )  # fmt: skip
        self.assertEqual(made, [1])
        if report is not None or "parquet" in out_formats:
            self.assertTrue(started.wait(10))
            self.assertEqual(preloaded, [1])
        else:
            self.assertEqual(preloaded, [])
        self.assertIs(shown, display)
        return display, seconds

    def test_slow_imports_do_not_shorten_the_scoring_time(self):
        done = os.path.join(self.tmp.name, "engine_done")

        def slow_preload(*a):
            for _ in range(1000):
                if os.path.exists(done):
                    return
                time.sleep(0.01)

        env = {"FAKE_ENGINE_GAP": "0.3", "FAKE_ENGINE_DONE": done}
        with (
            tempfile.TemporaryDirectory() as out,
            mock.patch.dict(os.environ, env),
            mock.patch.object(cpp_backend, "_preload", side_effect=slow_preload),
        ):
            _, seconds = self.run_engine(out, ["gff3", "parquet"])
        self.assertGreater(seconds, 0.5)  # three genomes 0.3 s apart

    def test_read_table_takes_names_verbatim(self):
        with tempfile.TemporaryDirectory() as d:
            tsv = os.path.join(d, "predictions.tsv")
            Path(tsv).write_text('sequence_id\tstart\tend\tstrand\n"odd\t10\t99\t+\n"ok"\t1\t90\t-\nNA\t5\t49\t+\n')
            df = cpp_backend.read_table(tsv, "g.fa", closed=True)
        self.assertEqual(list(df["sequence_id"]), ['"odd', '"ok"', "NA"])
        self.assertEqual(list(df["start"]), [9, 0, 4])

    def test_preload_names(self):
        with mock.patch.object(cpp_backend.importlib, "import_module", side_effect=ImportError) as imp:
            cpp_backend._preload(["gff3", "parquet"], report=mock.Mock())
        names = [c.args[0] for c in imp.call_args_list]
        self.assertEqual(names, ["pandas", "pyarrow.parquet", "gene_finder.inference.report"])

    def test_header_before_the_first_genome(self):
        with tempfile.TemporaryDirectory() as out:
            display, _ = self.run_engine(out, ["gff3"], header=["Backend: x", "Input: y"])
        calls = [c for c in display.method_calls if c[0] in ("print", "file_done")]
        self.assertEqual(calls[:2], [mock.call.print("Backend: x"), mock.call.print("Input: y")])
        self.assertEqual(calls[2][0], "file_done")

    def expected_pooled(self, out, fmts, faa, ffn, coords="closed"):
        """The pooled files as the Python backend writes them for the same calls (protein.contig_labels with stems)."""
        from gene_finder.inference.protein import contig_labels

        frames, names, stems, rec_of_row = [], [], [], []
        for f in self.files:
            df, recs = fake_calls(f)
            first = len(names)
            names += recs
            stems += [run._fasta_stem(os.path.basename(f))] * len(recs)
            index = {n: first + i for i, n in reversed(list(enumerate(recs)))}  # (a repeated name: its first record)
            rec_of_row += [index[s] for s in df["sequence_id"]]
            frames.append(df)
        labels = contig_labels(names, stems)[0]
        df_all = pd.concat([f for f in frames if len(f)], ignore_index=True)
        write_genome(df_all, None, os.path.join(out, f"predictions.{fmts[0]}"), fmts, faa, ffn, coords,
                     labels=[labels[r] for r in rec_of_row])  # fmt: skip

    def test_pooled_equals_the_python_backend(self):
        with tempfile.TemporaryDirectory() as out, tempfile.TemporaryDirectory() as want:
            stats = []
            display, seconds = self.run_engine(out, ["gff3", "tsv", "bed", "csv"], faa=True, ffn=True, stats=stats)
            self.expected_pooled(want, ["gff3", "tsv", "bed", "csv"], True, True)
            self.assertEqual(sorted(os.listdir(out)), sorted(os.listdir(want)))  # (no work folder left)
            for name in sorted(os.listdir(want)):
                with self.subTest(name):
                    self.assertEqual(Path(out, name).read_bytes(), Path(want, name).read_bytes())
            self.assertEqual([r["file"] for r in stats], [os.path.basename(f) for f in self.files])  # input order
            self.assertEqual([r["genetic_code"] for r in stats], [11, 11, None])
            self.assertEqual(display.file_done.call_count, 3)
            self.assertGreaterEqual(seconds, 0.0)

    def test_per_genome_and_half_open_coordinates(self):
        with tempfile.TemporaryDirectory() as out, tempfile.TemporaryDirectory() as want:
            self.run_engine(out, ["tsv"], faa=True, per_genome=True, coords="half-open")
            for f in self.files:
                stem = run._fasta_stem(os.path.basename(f))
                df, names = fake_calls(f)
                write_genome(df, names, os.path.join(want, stem, "predictions.tsv"), ["tsv"], True, False, "half_open")
                with self.subTest(stem):
                    self.assertEqual(sorted(os.listdir(Path(out, stem))), ["predictions.faa", "predictions.tsv"])
                    for name in ("predictions.tsv", "predictions.faa"):
                        self.assertEqual(Path(out, stem, name).read_bytes(), Path(want, stem, name).read_bytes())

    def test_per_gene_fasta_alone(self):
        """--out-format faa (or faa,ffn): no table, the engine writes the per-gene FASTA files alone."""
        for fmts, ffn in ((["faa"], False), (["faa", "ffn"], True)):
            with self.subTest(fmts), tempfile.TemporaryDirectory() as out, tempfile.TemporaryDirectory() as want:
                self.run_engine(out, fmts, faa=True, ffn=ffn)
                self.expected_pooled(want, fmts, True, ffn)
                self.assertEqual(sorted(os.listdir(out)), sorted(os.listdir(want)))
                for name in os.listdir(want):
                    self.assertEqual(Path(out, name).read_bytes(), Path(want, name).read_bytes())

    def test_per_genome_parquet_and_report(self):
        from gene_finder.inference.parquet_schema import have_pyarrow

        formats = ["gff3", "parquet"] if have_pyarrow() else ["gff3"]
        report = run._report_writer(SimpleNamespace(export_graphs=False), 0.5, False)
        with tempfile.TemporaryDirectory() as out:
            self.run_engine(out, formats, per_genome=True, report=report)
            for f in self.files:
                folder = Path(out, run._fasta_stem(os.path.basename(f)))
                with self.subTest(folder.name):
                    files = sorted([f"predictions.{x}" for x in formats] + ["report.html"])
                    self.assertEqual(sorted(os.listdir(folder)), files)
                    self.assertIn(f, (folder / "report.html").read_text())
                    if have_pyarrow():
                        import pyarrow.parquet as pq

                        table = pq.read_table(folder / "predictions.parquet").to_pandas()
                        self.assertEqual(table["start"].tolist(), (fake_calls(f)[0]["start"] + 1).tolist())

    def test_report_and_parquet_from_the_engine_tsv(self):
        """Without TSV asked for, the engine still writes one (in the work folder) for the report and Parquet."""
        from gene_finder.inference.parquet_schema import have_pyarrow

        formats = ["gff3", "parquet"] if have_pyarrow() else ["gff3"]
        seen = []
        with tempfile.TemporaryDirectory() as out:
            self.run_engine(out, formats, report=lambda df, path, label: seen.append((df, path, label)))
            self.assertEqual(sorted(os.listdir(out)), sorted(f"predictions.{f}" for f in formats))
            ((df, path, label),) = seen
            self.assertEqual((path, label), (os.path.join(out, "report.html"), str(self.genomes)))
            calls = [fake_calls(f)[0].assign(source_file=os.path.basename(f)) for f in self.files]
            expect = pd.concat([c for c in calls if len(c)])
            self.assertEqual(len(df), len(expect))
            self.assertEqual(df["start"].tolist(), expect["start"].tolist())  # 0-based again
            self.assertEqual(df["source_file"].tolist(), expect["source_file"].tolist())
            if have_pyarrow():
                import pyarrow.parquet as pq

                table = pq.read_table(os.path.join(out, "predictions.parquet")).to_pandas()
                self.assertEqual(table["start"].tolist(), (expect["start"] + 1).tolist())  # closed, as the CLI writes
                self.assertEqual(table["source_file"].tolist(), expect["source_file"].tolist())

    def test_engine_error_exits_with_its_message(self):
        with tempfile.TemporaryDirectory() as out, mock.patch.dict(os.environ, {"FAKE_ENGINE_FAIL": "1"}):
            with self.assertRaises(SystemExit) as e:
                self.run_engine(out, ["gff3"])
            self.assertEqual(str(e.exception), "Error: boom\n(the C++ engine failed; --backend python runs on PyTorch)")
            self.assertEqual(os.listdir(out), [])  # no partial pooled file, no work folder

    def test_engine_warnings_are_logged(self):
        with tempfile.TemporaryDirectory() as out, self.assertLogs(cpp_backend.logger, "INFO") as logs:
            self.run_engine(out, ["gff3"])
        self.assertIn("WARNING:gene_finder.inference.cpp_backend:Warning: something to know", logs.output)
        self.assertIn("INFO:gene_finder.inference.cpp_backend:[DGF] device order PCI_BUS_ID", logs.output)
        self.assertFalse([m for m in logs.output if "older than this gene_finder" in m])

    def test_an_engine_without_per_contig_codes_is_named(self):
        with (
            tempfile.TemporaryDirectory() as out,
            mock.patch.dict(os.environ, {"FAKE_ENGINE_OLD": "1"}),
            self.assertLogs(cpp_backend.logger, "WARNING") as logs,
        ):
            self.run_engine(out, ["gff3"])
        self.assertEqual(len([m for m in logs.output if "older than this gene_finder" in m]), 1)


class SetUpCostTest(unittest.TestCase):
    """predict's set-up, up to the backend choice, loads neither numpy nor importlib.metadata."""

    def test_no_numpy_before_the_backend(self):
        code = textwrap.dedent("""
            import sys
            from gene_finder.inference import run
            try:
                run.main([sys.argv[1], "-o", sys.argv[2], "--backend", "cpp", "--progress", "blank", "-q"])
            except SystemExit as e:
                print(e)
            print(sorted(m for m in ("numpy", "importlib.metadata", "pandas", "torch") if m in sys.modules))
            """)
        with tempfile.TemporaryDirectory() as d:
            env = dict(os.environ, DGF_INFER=os.path.join(d, "no_dgf_infer"))
            r = subprocess.run([sys.executable, "-c", code, str(CONTIGS), os.path.join(d, "out")],
                               capture_output=True, text=True, env=env, check=True)  # fmt: skip
        reason, loaded = r.stdout.strip().splitlines()[-2:]
        self.assertIn("Error: --backend cpp: not installed", reason)
        self.assertEqual(loaded, "[]")


class SettingsCheckCostTest(unittest.TestCase):
    def test_settings_check_loads_no_torch(self):
        code = "import sys; from gene_finder.inference import run; run.check_settings({'ckpt_path': '/m.pt'}); "
        code += "print('torch' in sys.modules)"
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertEqual(r.stdout.strip().splitlines()[-1], "False")


def _deployed():
    """(dgf_infer, sidecar) of a deployed default engine on this machine, else None."""
    exe = default_paths.default_dgf_infer()
    if not (os.path.isfile(exe) and os.access(exe, os.X_OK)):
        return None
    sidecar = deploy.deployed_sidecar()
    return (exe, sidecar) if sidecar else None


@unittest.skipUnless(DEFAULT_CKPT.exists() and CONTIGS.exists(), "default model or test contigs missing")
class RealEngineTest(unittest.TestCase):
    """predict --backend cpp against a direct dgf_infer run (needs a GPU and a deployed engine)."""

    def setUp(self):
        self.engine = _deployed()
        if self.engine is None:
            self.skipTest("no deployed C++ engine")

    def test_same_files_as_dgf_infer(self):
        exe, sidecar = self.engine
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "out")
            run.main([str(CONTIGS), "-o", out, "--backend", "cpp", "--out-format", "gff3,tsv,faa",
                      "--partial-genes", "-q", "--run-summary"])  # fmt: skip
            direct = os.path.join(d, "direct.gff3")
            subprocess.run([exe, "-q", "-f", "gff3,tsv", "--faa", "--partial-genes", str(CONTIGS), sidecar, direct],
                           check=True, capture_output=True)  # fmt: skip
            for ext in ("gff3", "tsv", "faa"):
                with self.subTest(ext):
                    self.assertEqual(
                        Path(out, f"predictions.{ext}").read_bytes(), Path(d, f"direct.{ext}").read_bytes()
                    )
            summary = json.load(open(os.path.join(out, "run_summary.json")))
            self.assertEqual(summary["backend"], "cpp")
            self.assertGreater(summary["partial_genes"], 0)
            config = json.load(open(os.path.join(out, "inference_config.json")))
            self.assertTrue(config["partial_genes"])

    def test_per_genome_with_report(self):
        exe, sidecar = self.engine
        with tempfile.TemporaryDirectory() as d:
            genomes = os.path.join(d, "genomes")
            os.makedirs(genomes)
            for name in ("a.fa", "b.fa"):
                shutil.copy(CONTIGS, os.path.join(genomes, name))
            out = os.path.join(d, "out")
            run.main([genomes, "-o", out, "--backend", "cpp", "--per-genome", "--report", "-q"])
            direct = os.path.join(d, "direct.gff3")
            subprocess.run([exe, "-q", "-f", "gff3", str(CONTIGS), sidecar, direct], check=True, capture_output=True)
            for genome in ("a", "b"):
                with self.subTest(genome):
                    files = ["inference_config.json", "predictions.gff3", "report.html"]
                    self.assertEqual(sorted(os.listdir(Path(out, genome))), files)
                    self.assertEqual(Path(out, genome, "predictions.gff3").read_bytes(), Path(direct).read_bytes())


if __name__ == "__main__":
    unittest.main()
