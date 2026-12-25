"""gene-finder deploy helpers."""

import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from gene_finder.inference import cpp_manifest, deploy
from gene_finder.inference import thresholds_sidecar as TS
from gene_finder.utils.default_paths import DEFAULT_CKPT
from gene_finder.utils.hashing import sha256_file


class TestBuildDir(unittest.TestCase):
    def test_stale_build_is_wiped_and_same_build_reused(self):
        with tempfile.TemporaryDirectory() as d:
            build = os.path.join(d, "build")
            stamp = {"ckpt_sha256": "a", "precision": "fp16", "trt": "10.8", "gpu": "g"}
            deploy._fresh_build_dir(build, stamp)
            open(os.path.join(build, "b4096.fusion.engine"), "w").close()
            deploy._fresh_build_dir(build, stamp)  # same inputs: resume, keep engines
            self.assertTrue(os.path.exists(os.path.join(build, "b4096.fusion.engine")))
            deploy._fresh_build_dir(build, dict(stamp, precision="bf16"))  # other precision: rebuild
            self.assertFalse(os.path.exists(os.path.join(build, "b4096.fusion.engine")))
            with open(os.path.join(build, "stamp.json")) as f:
                self.assertEqual(json.load(f)["precision"], "bf16")

    def test_unstamped_build_is_wiped(self):
        with tempfile.TemporaryDirectory() as d:
            build = os.path.join(d, "build")
            os.makedirs(build)
            open(os.path.join(build, "t32768.encoder.engine"), "w").close()  # from a pre-stamp deploy
            deploy._fresh_build_dir(build, {"ckpt_sha256": "a"})
            self.assertEqual(os.listdir(build), ["stamp.json"])

    def test_stamp_hashes_the_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            ck = os.path.join(d, "m.pt")
            info = {"trt": "10.8", "key": "g"}
            with open(ck, "wb") as f:
                f.write(b"v1")
            s1 = deploy._build_stamp(ck, "fp16", info)
            with open(ck, "wb") as f:
                f.write(b"v2")  # retrained under the same name
            self.assertNotEqual(s1, deploy._build_stamp(ck, "fp16", info))


class TestTimingIterations(unittest.TestCase):
    """--timing-iterations: off by default (TensorRT's 1), carried to the exporter by environment variable, and part
    of the build stamp only when used (so build/ dirs from before the option are still reused)."""

    def test_default_is_one(self):
        from gene_finder.inference.export import export_tensorrt as et

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(et.TIMING_ENV, None)
            self.assertEqual(et.timing_iterations(), 1)

    def test_env_var(self):
        from gene_finder.inference.export import export_tensorrt as et

        with mock.patch.dict(os.environ, {et.TIMING_ENV: "8"}):
            self.assertEqual(et.timing_iterations(), 8)

    def test_build_stamp(self):
        info = {"trt": "10.16.1.11", "key": "GPU_sm89_trt10.16.1.11"}
        with tempfile.NamedTemporaryFile(suffix=".pt") as f:
            default = deploy._build_stamp(f.name, "fp16", info)
            self.assertNotIn("timing_iterations", default)
            self.assertEqual(deploy._build_stamp(f.name, "fp16", info, 1), default)
            self.assertEqual(deploy._build_stamp(f.name, "fp16", info, 8)["timing_iterations"], 8)

    def test_below_one_refused(self):
        from gene_finder.inference.export import export_tensorrt as et

        info = {"name": "GPU X", "compute_cap": "8.6", "memory_mb": 8192, "trt": "10.16.1.11", "key": "GPU_X_sm86"}
        with mock.patch.dict(os.environ), mock.patch.object(deploy, "gpu_info", lambda device: info):
            with mock.patch.object(deploy, "_fresh_build_dir", side_effect=AssertionError("built")):
                with self.assertRaises(SystemExit) as e:
                    deploy.main(["--timing-iterations", "0", "--dgf-infer", sys.executable])
        self.assertEqual(str(e.exception), "Error: --timing-iterations must be >= 1")
        with self.assertRaises(SystemExit) as e:
            et.main(["--ckpt", "m.pt", "-o", "m.engine", "--timing-iterations", "0"])
        self.assertEqual(str(e.exception), "Error: --timing-iterations must be >= 1")
        with mock.patch.dict(os.environ), mock.patch.object(et, "configure_logging"):
            with (
                mock.patch.object(et, "load_checkpoint", side_effect=RuntimeError("stop")),
                self.assertRaises(RuntimeError),
            ):
                et.main(["--ckpt", "m.pt", "-o", "m.engine", "--timing-iterations", "8"])
            self.assertEqual(os.environ[et.TIMING_ENV], "8")


class TestRefreshPostProcess(unittest.TestCase):
    """Kept / resumed candidate sidecars get the checkpoint's current bins, GBM tuning rule and re-ranker."""

    def test_refresh_from_current_sidecars(self):

        with tempfile.TemporaryDirectory() as d:
            ck = os.path.join(d, "m.pt")
            open(ck, "wb").close()
            stale = {"geometry": {"halo": 1}, "length_threshold_bins": [[None, 0.9]], "gbm_tuning": {"x": 1}}
            deploy._refresh_post_process(stale, ck)  # no sidecars any more: fields dropped
            self.assertEqual(stale, {"geometry": {"halo": 1}})
            thr = {i: 0.5 for i in range(len(TS.LEN_EDGES) - 1)}
            rule = TS.gbm_tuning_rule(100_000)
            TS.save_length_thresholds(TS.thresholds_sidecar_path(ck), thr, thr_by_bin_gbm=thr, gbm_tuning=rule)
            open(os.path.join(d, "m.reranker.bin"), "wb").close()
            sc = deploy._refresh_post_process({"length_threshold_bins": [[None, 0.9]]}, ck)
            self.assertEqual(sc["length_threshold_bins"][-1], [None, 0.5])
            self.assertEqual(sc["length_threshold_bins_gbm"][-1], [None, 0.5])
            self.assertEqual(sc["gbm_tuning"], rule)
            self.assertEqual(sc["reranker"], os.path.abspath(os.path.join(d, "m.reranker.bin")))


class TestInstallReranker(unittest.TestCase):
    """The deployed sidecar names a re-ranker copied next to it, by a relative path (C++ resolves it against the
    sidecar's directory), so a moved engine directory keeps the re-ranker."""

    def test_copied_and_relative(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "models", "m.reranker.bin")
            out = os.path.join(d, "engines", "m")
            os.makedirs(os.path.dirname(src))
            os.makedirs(out)
            with open(src, "wb") as f:
                f.write(b"GBM")
            sc = deploy.install_reranker({"reranker": os.path.abspath(src)}, out, "m")
            self.assertEqual(sc["reranker"], "m.reranker.bin")
            with open(os.path.join(out, "m.reranker.bin"), "rb") as f:
                self.assertEqual(f.read(), b"GBM")
            # no re-ranker: the sidecar is left alone
            self.assertEqual(deploy.install_reranker({"x": 1}, out, "m"), {"x": 1})


class TestCalibrationSet(unittest.TestCase):
    def test_sizes(self):
        with tempfile.TemporaryDirectory() as d:
            for i in range(5):
                with open(os.path.join(d, f"g{i}.fasta"), "w") as f:
                    f.write(">a\n" + "A" * (100 * (i + 1)) + "\n")
            self.assertEqual([os.path.basename(p) for p in deploy._calibration_set(d, 1)], ["g2.fasta"])
            self.assertEqual(len(deploy._calibration_set(d, 3)), 3)
            self.assertEqual(len(deploy._calibration_set(d, 9)), 5)
            with self.assertRaises(ValueError):
                deploy._calibration_set(d, 0)

    def test_fasta_extensions(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("a.fa", "b.fna", "c.fasta.gz", "d.FASTA", "notes.txt", "e.gff"):
                with open(os.path.join(d, name), "w") as f:
                    f.write(">x\nACGT\n")
            names = sorted(os.path.basename(p) for p in deploy._calibration_set(d, 10))
            self.assertEqual(names, ["a.fa", "b.fna", "c.fasta.gz", "d.FASTA"])

    def test_empty_dir_error_names_flag(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(FileNotFoundError, "--genomes"):
                deploy._calibration_set(d, 3)

    def test_resolve_falls_back_to_synthetic(self):
        with (
            tempfile.TemporaryDirectory() as d,
            mock.patch.object(deploy, "SYNTHETIC_MAX_BP", 2000),
            mock.patch.object(deploy, "SYNTHETIC_MIN_BP", 1000),
            mock.patch.object(deploy, "DEFAULT_GENOMES", os.path.join(d, "missing")),
        ):
            paths, source = deploy.resolve_calibration_set(None, 3, d)
            self.assertEqual(source, "synthetic")
            self.assertEqual(len(paths), 3)
            from gene_finder.preprocess.fasta import read_fasta

            lens = [len(next(iter(read_fasta(p).values()))) for p in paths]
            self.assertEqual(lens, [1000, 1500, 2000])
            self.assertTrue(set("".join(read_fasta(paths[0]).values())) <= set("ACGT"))
            again, _ = deploy.resolve_calibration_set(None, 3, d)  # deterministic, files reused
            self.assertEqual(again, paths)
            with self.assertRaisesRegex(FileNotFoundError, "--genomes"):
                deploy.resolve_calibration_set(None, 3, d, validate=True)

    def test_resolve_explicit_and_default_dir(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "g.fna"), "w") as f:
                f.write(">x\nACGT\n")
            self.assertEqual(deploy.resolve_calibration_set(d, 2, d)[1], d)
            with mock.patch.object(deploy, "DEFAULT_GENOMES", d):
                self.assertEqual(deploy.resolve_calibration_set(None, 2, d), ([os.path.join(d, "g.fna")], d))
            empty = os.path.join(d, "empty")
            os.makedirs(empty)
            with self.assertRaises(FileNotFoundError):
                deploy.resolve_calibration_set(empty, 2, d)


class TestPartialAssets(unittest.TestCase):
    """Partial-gene assets next to the checkpoint are validated, copied and recorded in the sidecar block."""

    def _assets(self, d, hex_bytes=b"DGFV3HEX", sha=None):
        import hashlib

        os.makedirs(d)
        with open(os.path.join(d, "v3_hexamer.bin"), "wb") as f:
            f.write(hex_bytes)
        bundle = {
            "format": "dgf-v3-bundle",
            "version": 1,
            "base_model": "cl1_edge",
            "hexamer_table": "v3_hexamer.bin",
            "hexamer_table_sha256": sha or hashlib.sha256(b"DGFV3HEX").hexdigest(),
            "params": {"tp3": 0.5},
        }
        with open(os.path.join(d, "v3_bundle.json"), "w") as f:
            json.dump(bundle, f)

    def test_none_when_absent(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(deploy.find_partial_assets(os.path.join(d, "m.pt")))
            self._assets(os.path.join(d, "m.partial"))
            self.assertIsNone(deploy.find_partial_assets(os.path.join(d, "m.pt"), "none"))

    def test_found_installed_and_recorded(self):
        with tempfile.TemporaryDirectory() as d:
            self._assets(os.path.join(d, "m.partial"))
            src, bundle = deploy.find_partial_assets(os.path.join(d, "m.pt"))
            self.assertEqual(src, os.path.join(d, "m.partial"))
            out = os.path.join(d, "engine")
            os.makedirs(out)
            block = deploy.install_partial_assets(src, bundle, out, "m")
            self.assertEqual(block["method"], "v3")
            self.assertEqual(block["dir"], "m.partial")
            self.assertEqual(block["version"], 1)
            self.assertEqual(sorted(os.listdir(os.path.join(out, "m.partial"))), ["v3_bundle.json", "v3_hexamer.bin"])
            self.assertEqual(block["bundle_sha256"], sha256_file(os.path.join(out, "m.partial", "v3_bundle.json")))
            self.assertEqual(set(block["files"]), {"v3_bundle.json", "v3_hexamer.bin"})

    def test_bad_hexamer_sha_and_missing_explicit_dir_exit(self):
        with tempfile.TemporaryDirectory() as d:
            self._assets(os.path.join(d, "m.partial"), hex_bytes=b"tampered")
            with self.assertRaises(SystemExit):
                deploy.find_partial_assets(os.path.join(d, "m.pt"))
            with self.assertRaises(SystemExit):
                deploy.find_partial_assets(os.path.join(d, "m.pt"), os.path.join(d, "nowhere"))


class TestPartialFidelityFragments(unittest.TestCase):
    def test_fixed_set(self):
        from gene_finder.inference.export import cpp_fidelity as cf

        seq = "ACGT" * 20000
        a, b = cf.partial_fragments(seq, n=12, seed=0), cf.partial_fragments(seq, n=12, seed=0)
        self.assertEqual(a, b)  # deterministic
        self.assertEqual(len(a), 13)  # n short + one lock-length fragment
        self.assertEqual([len(s) for _, s in a[:5]], list(cf.PARTIAL_FRAGMENT_LENGTHS))
        self.assertEqual(len(a[-1][1]), 30000)
        self.assertEqual(len({n for n, _ in a}), 13)  # unique ids


class TestPartialOverhead(unittest.TestCase):
    """tuned.partial_genes_overhead: interleaved plain / --partial-genes timing, skipped on failure (mocked dgf_infer)."""

    @staticmethod
    def _fake_sh(calls, ms_plain, ms_partial):
        from types import SimpleNamespace

        def sh(cmd, **kw):  # stands in for subprocess.run in the shared manifest runner
            calls.append(list(cmd))
            it = ms_partial if "--partial-genes" in cmd else ms_plain
            return SimpleNamespace(returncode=0, stdout=f"Total: 2 genome(s), 10 predictions in {next(it)} ms\n")

        return sh

    def test_interleaved_min_of_each(self):

        calls = []
        sh = self._fake_sh(calls, iter([100.0, 90.0]), iter([500.0, 120.0, 110.0]))  # first partial = warm-up
        with tempfile.TemporaryDirectory() as d, mock.patch.object(cpp_manifest.subprocess, "run", sh):
            ov = deploy.measure_partial_overhead("dgf_infer", "e.singlepass.json", ["a.fa", "b.fa"], 2, d, reps=2)
        self.assertEqual(
            ov,
            {
                "ms_complete": 90.0,
                "ms_partial_genes": 110.0,
                "overhead_pct": 22.2,
                "genomes": 2,
                "pipelines": 2,
                "reps": 2,
            },
        )
        flags = ["--partial-genes" in c for c in calls]
        self.assertEqual(flags, [True, False, True, False, True])  # warm-up, then interleaved
        for c in calls:
            self.assertEqual(c[-1], "e.singlepass.json")
            self.assertEqual(c[c.index("--pipelines") + 1], "2")

    def test_failure_is_skipped(self):

        def boom(cmd, **kw):
            raise RuntimeError("--partial-genes: no partial-gene assets for this engine")

        with tempfile.TemporaryDirectory() as d, mock.patch.object(cpp_manifest.subprocess, "run", boom):
            self.assertIsNone(deploy.try_partial_overhead("dgf_infer", "e.json", ["a.fa"], 1, d))


INFO_4080 = (
    "Model: \t\t NVIDIA GeForce RTX 4080 Laptop GPU\nIRQ:   \t\t 234\nGPU UUID: \t GPU-f84bf91c\n"
    "Bus Location: \t 0000:01:00.0\nDevice Minor: \t 0\nGPU Excluded:\t No\n"
)


class TestGpuKey(unittest.TestCase):
    """deploy.gpu_key / deployed_sidecar: the engine-directory lookup the C++ tests share (no TensorRT import)."""

    def setUp(self):
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)

    def _smi(self, stdout, rc=0):
        return mock.patch.object(
            deploy.subprocess, "run", lambda *a, **k: mock.Mock(returncode=rc, stdout=stdout, stderr="")
        )

    def test_key_normalises_the_name(self):
        self.assertEqual(
            deploy._gpu_key("NVIDIA GeForce RTX 4080 Laptop GPU", "8.9"), "NVIDIA_GeForce_RTX_4080_Laptop_GPU_sm89"
        )
        self.assertEqual(deploy._gpu_key(" A100-SXM4 (80GB) ", "8.0"), "A100_SXM4_80GB_sm80")
        with self._smi("NVIDIA H100 PCIe, 9.0\n"):
            self.assertEqual(deploy.gpu_key(), "NVIDIA_H100_PCIe_sm90")
        with self._smi("", rc=9):
            self.assertIsNone(deploy.gpu_key())

    def test_gpu_identity_has_the_name(self):
        with self._smi("NVIDIA H100 PCIe, 9.0\n"):
            self.assertEqual(deploy.gpu_identity(), ("NVIDIA H100 PCIe", "NVIDIA_H100_PCIe_sm90"))
        with self._smi("", rc=9):
            self.assertIsNone(deploy.gpu_identity())

    def test_cuda_visible_devices_names_the_gpu_for_nvidia_smi(self):
        self.assertEqual((deploy._smi_id(0), deploy._smi_id(1)), ("0", "1"))
        cases = {"2,0": ["2", "0", None], "GPU-abc": ["GPU-abc", None], "": [None], "-1": [None], "1,-1,0": ["1", None]}
        for visible, want in cases.items():
            os.environ["CUDA_VISIBLE_DEVICES"] = visible
            self.assertEqual([deploy._smi_id(i) for i in range(len(want))], want, visible)
        os.environ["CUDA_VISIBLE_DEVICES"] = "3"
        calls = []

        def run(cmd, **kw):
            calls.append(cmd)
            return mock.Mock(returncode=0, stdout="GPU X, 8.6\n", stderr="")

        with mock.patch.object(deploy.subprocess, "run", run):
            self.assertEqual(deploy.gpu_identity(0), ("GPU X", "GPU_X_sm86"))
        self.assertEqual(calls[0][:3], ["nvidia-smi", "-i", "3"])  # CUDA's device 0 is GPU 3
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        with self._smi("GPU X, 8.6\n"):
            self.assertIsNone(deploy.gpu_identity(0))  # every GPU hidden

    def test_deploy_on_another_gpu_asks_nvidia_smi_for_it(self):
        calls = []

        def run(cmd, **kw):
            calls.append(cmd)
            raise RuntimeError("stop before the build")

        trt = SimpleNamespace(__version__="10.16.1.11")
        with mock.patch.dict(sys.modules, {"tensorrt": trt}), mock.patch.object(deploy.subprocess, "run", run):
            with self.assertRaisesRegex(RuntimeError, "stop before the build"):
                deploy.main(["--device", "1", "--dgf-infer", sys.executable])
        self.assertEqual((os.environ["CUDA_VISIBLE_DEVICES"], calls[0][:3]), ("1", ["nvidia-smi", "-i", "1"]))

    def test_deploy_without_device_builds_on_the_first_visible_gpu(self):
        calls = []

        def run(cmd, **kw):
            calls.append(cmd)
            raise RuntimeError("stop before the build")

        trt = SimpleNamespace(__version__="10.16.1.11")
        with mock.patch.dict(sys.modules, {"tensorrt": trt}), mock.patch.object(deploy.subprocess, "run", run):
            for visible, want in ((None, "0"), ("3,1", "3"), ("GPU-abc", "GPU-abc")):
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                if visible is not None:
                    os.environ["CUDA_VISIBLE_DEVICES"] = visible
                with self.subTest(visible), self.assertRaisesRegex(RuntimeError, "stop before the build"):
                    deploy.main(["--dgf-infer", sys.executable])
                self.assertEqual(
                    (os.environ["CUDA_VISIBLE_DEVICES"], calls[-1][:3]), (want, ["nvidia-smi", "-i", want])
                )
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            with self.assertRaises(SystemExit) as e:
                deploy.main(["--dgf-infer", sys.executable])
        self.assertEqual(str(e.exception), "Error: CUDA_VISIBLE_DEVICES='' hides every GPU (pass --device)")

    def _driver(self, d, infos, devices=(0,)):
        """The driver's files in ``d``: /proc/driver/nvidia/gpus/<address>/information for each of ``infos`` and
        /dev/nvidia<minor> for each of ``devices``."""
        proc = os.path.join(d, "gpus")
        os.makedirs(proc)
        for i, info in enumerate(infos):
            os.makedirs(os.path.join(proc, f"0000:0{i + 1}:00.0"))
            with open(os.path.join(proc, f"0000:0{i + 1}:00.0", "information"), "w") as f:
                f.write(info)
        for minor in devices:
            open(os.path.join(d, f"nvidia{minor}"), "w").close()
        return mock.patch.multiple(deploy, _PROC_GPUS=proc, _DEV_NVIDIA=os.path.join(d, "nvidia{}"))

    def test_gpu_listed(self):
        with tempfile.TemporaryDirectory() as d, self._driver(d, [INFO_4080]):
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}):
                self.assertTrue(deploy.gpu_listed())
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
                self.assertFalse(deploy.gpu_listed())
        with mock.patch.object(deploy, "_PROC_GPUS", "/nonexistent/gpus"):
            self.assertFalse(deploy.gpu_listed())

    def test_driver_gpu_name_only_when_certain(self):
        name = "NVIDIA GeForce RTX 4080 Laptop GPU"
        with tempfile.TemporaryDirectory() as d, self._driver(d, [INFO_4080]):
            self.assertEqual(deploy.driver_gpu_name(), name)
            self.assertIsNone(deploy.driver_gpu_name(1))
            for visible, want in (("0", name), ("GPU-f84bf91c", name), ("1", None), ("", None), ("GPU-other", None)):
                with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": visible}):
                    self.assertEqual(deploy.driver_gpu_name(), want, visible)
        with (
            tempfile.TemporaryDirectory() as d,
            self._driver(d, [INFO_4080, INFO_4080.replace("f84bf91c", "a1b2c3d4")]),
        ):
            for device in (0, 1):  # two of one model: the same engines whichever is CUDA's device
                self.assertEqual(deploy.driver_gpu_name(device), name)
            self.assertIsNone(deploy.driver_gpu_name(2))
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-a1b2"}):
                self.assertEqual(deploy.driver_gpu_name(), name)
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "MIG-0c7e"}):
                self.assertIsNone(deploy.driver_gpu_name())
        with (
            tempfile.TemporaryDirectory() as d,
            self._driver(d, [INFO_4080, INFO_4080.replace("RTX 4080", "RTX 3070")]),
        ):
            self.assertIsNone(deploy.driver_gpu_name())  # two models: which one is CUDA's device 0
        with tempfile.TemporaryDirectory() as d, self._driver(d, [INFO_4080], devices=()):
            self.assertIsNone(deploy.driver_gpu_name())  # a job or container without the GPU: no device file
        with (
            tempfile.TemporaryDirectory() as d,
            self._driver(d, [INFO_4080.replace("Excluded:\t No", "Excluded:\t Yes")]),
        ):
            self.assertIsNone(deploy.driver_gpu_name())
        with mock.patch.object(deploy, "_PROC_GPUS", "/nonexistent/gpus"):
            self.assertIsNone(deploy.driver_gpu_name())  # no NVIDIA driver

    def test_deployed_by_name_finds_what_nvidia_smi_finds(self):
        def deploy_engine(root, folder, stem="lean_cl1_edge"):
            os.makedirs(os.path.join(root, folder, stem))
            open(os.path.join(root, folder, stem, f"{stem}.singlepass.json"), "w").close()

        with (
            tempfile.TemporaryDirectory() as root,
            mock.patch.object(deploy, "default_out_root", lambda: root),
            mock.patch.object(deploy, "installed_trt_version", return_value="10.16.1.11"),
        ):
            deploy_engine(root, "NVIDIA_GeForce_RTX_4080_Laptop_GPU_sm89_trt10.16.1.11")
            deploy_engine(root, "NVIDIA_GeForce_RTX_4080_Laptop_GPU_sm89_trt10.8.0.43")  # another TensorRT
            deploy_engine(root, "NVIDIA_GeForce_RTX_4080_sm89_trt10.16.1.11")  # another GPU, its name a prefix
            key, sidecar = deploy.deployed_by_name("NVIDIA GeForce RTX 4080 Laptop GPU")
            self.assertEqual(key, "NVIDIA_GeForce_RTX_4080_Laptop_GPU_sm89")
            self.assertEqual(sidecar, deploy.deployed_sidecar(key=key))
            self.assertEqual(deploy.deployed_by_name("NVIDIA GeForce RTX 4080")[0], "NVIDIA_GeForce_RTX_4080_sm89")
            self.assertIsNone(deploy.deployed_by_name("NVIDIA GeForce RTX 4080 Laptop GPU", stem="other"))
            self.assertIsNone(deploy.deployed_by_name("GPU Y"))
            with mock.patch.object(deploy, "installed_trt_version", return_value=None):
                self.assertIsNone(deploy.deployed_by_name("NVIDIA GeForce RTX 4080"))  # nvidia-smi decides

    def test_installed_trt_version_from_the_dist_info_folders(self):
        from importlib import metadata

        def dist(where, folder, metadata_file=True):
            os.makedirs(os.path.join(where, folder))
            if metadata_file:
                open(os.path.join(where, folder, "METADATA"), "w").close()

        with (
            tempfile.TemporaryDirectory() as x,
            tempfile.TemporaryDirectory() as y,
            tempfile.TemporaryDirectory() as cwd,
        ):
            a, b = os.path.join(x, "site-packages"), os.path.join(y, "dist-packages")
            dist(a, "tensorrt_cu12_libs-10.8.0.43.dist-info")
            dist(a, "tensorrt_cu13_libs-10.15.0.dist-info", metadata_file=False)  # a leftover folder
            dist(b, "tensorrt_cu13_libs-10.16.1.11.dist-info")
            dist(cwd, "tensorrt_cu13_libs-99.0.dist-info")  # not a site directory: not listed
            with mock.patch.object(metadata, "version", side_effect=AssertionError("importlib.metadata asked")):
                with mock.patch.object(sys, "path", [cwd, a, b]):
                    self.assertEqual(deploy.installed_trt_version(), "10.16.1.11")  # cu13 first, wherever it is
                with mock.patch.object(sys, "path", [a]):
                    self.assertEqual(deploy.installed_trt_version(), "10.8.0.43")

    def _engines(self, repo, *trts):
        for trt in trts:
            d = os.path.join(repo, "outputs", "rt_engines", f"GPU_X_sm86_trt{trt}", "lean_cl1_edge")
            os.makedirs(d)
            open(os.path.join(d, "lean_cl1_edge.singlepass.json"), "w").close()

    def _tail(self, trt):
        return os.path.join(f"GPU_X_sm86_trt{trt}", "lean_cl1_edge", "lean_cl1_edge.singlepass.json")

    def test_deployed_sidecar_takes_the_last_trt_version(self):
        # no TensorRT package installed: the newest engine, by version number (10.16 after 10.8)
        with (
            tempfile.TemporaryDirectory() as repo,
            self._smi("GPU X, 8.6\n"),
            mock.patch.object(deploy, "installed_trt_version", return_value=None),
        ):
            self.assertIsNone(deploy.deployed_sidecar(repo))
            self._engines(repo, "10.8.0.43", "10.16.1.11", "10.9.1")
            self.assertTrue(deploy.deployed_sidecar(repo).endswith(self._tail("10.16.1.11")))
            self.assertIsNone(deploy.deployed_sidecar(repo, stem="other"))

    def test_deployed_sidecar_takes_the_installed_trt_version(self):
        # an engine loads only in the TensorRT that built it: this environment's, or none
        with tempfile.TemporaryDirectory() as repo, self._smi("GPU X, 8.6\n"):
            self._engines(repo, "10.8.0.43", "10.16.1.11")
            with mock.patch.object(deploy, "installed_trt_version", return_value="10.8.0.43"):
                self.assertTrue(deploy.deployed_sidecar(repo).endswith(self._tail("10.8.0.43")))
            with mock.patch.object(deploy, "installed_trt_version", return_value="10.17.0.1"):
                self.assertIsNone(deploy.deployed_sidecar(repo))
            with mock.patch.object(deploy, "installed_trt_version", return_value="10.8.0.43"):  # key given: no smi
                with self._smi("", rc=9):
                    got = deploy.deployed_sidecar(repo, key="GPU_X_sm86")
                self.assertTrue(got.endswith(self._tail("10.8.0.43")))

    def test_installed_trt_version_reads_the_package_metadata(self):
        from importlib import metadata

        versions = {"tensorrt-cu13-libs": "10.16.1.11"}

        def version(dist):
            if dist in versions:
                return versions[dist]
            raise metadata.PackageNotFoundError(dist)

        # no dist-info folder on sys.path: importlib.metadata decides (an egg-info, another finder)
        with tempfile.TemporaryDirectory() as empty, mock.patch.object(sys, "path", [empty]):
            with mock.patch.object(metadata, "version", version):
                self.assertEqual(deploy.installed_trt_version(), "10.16.1.11")
                versions.clear()
                self.assertIsNone(deploy.installed_trt_version())


if __name__ == "__main__":
    unittest.main()


class TestModelOption(unittest.TestCase):
    """deploy --model NAME: a shipped model by name, exclusive with --ckpt."""

    def test_unknown_name(self):
        with self.assertRaises(SystemExit) as cm:
            deploy.main(["--model", "c064"])
        self.assertIn("unknown model 'c064'", str(cm.exception.code))

    def test_preset_passes_the_model_checks(self):
        if not os.path.isfile(os.path.join(os.path.dirname(DEFAULT_CKPT), "lean_cl1_edge_fast_c032.pt")):
            self.skipTest("speed presets not fetched (Zenodo)")
        # the preset resolves and has its thresholds: main() gets as far as looking for dgf_infer
        with self.assertRaises(SystemExit) as cm:
            deploy.main(["--model", "c032", "--dgf-infer", "/nonexistent/dgf_infer"])
        self.assertIn("dgf_infer not found", str(cm.exception.code))

    def test_exclusive_with_ckpt(self):
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            deploy.build_parser().parse_args(["--model", "c032", "--ckpt", "x.pt"])
