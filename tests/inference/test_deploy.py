"""gene-finder deploy helpers."""

import json
import os
import tempfile
import unittest
from unittest import mock

from gene_finder.inference import cpp_manifest, deploy
from gene_finder.inference import thresholds_sidecar as TS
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


class TestGpuKey(unittest.TestCase):
    """deploy.gpu_key / deployed_sidecar: the engine-directory lookup the C++ tests share (no TensorRT import)."""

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

    def test_deployed_sidecar_takes_the_last_trt_version(self):
        with tempfile.TemporaryDirectory() as repo, self._smi("GPU X, 8.6\n"):
            self.assertIsNone(deploy.deployed_sidecar(repo))
            for trt in ("10.8.0", "10.9.1"):
                d = os.path.join(repo, "outputs", "rt_engines", f"GPU_X_sm86_trt{trt}", "lean_cl1_edge")
                os.makedirs(d)
                open(os.path.join(d, "lean_cl1_edge.singlepass.json"), "w").close()
            got = deploy.deployed_sidecar(repo)
            self.assertTrue(
                got.endswith(os.path.join("GPU_X_sm86_trt10.9.1", "lean_cl1_edge", "lean_cl1_edge.singlepass.json"))
            )
            self.assertIsNone(deploy.deployed_sidecar(repo, stem="other"))


if __name__ == "__main__":
    unittest.main()
