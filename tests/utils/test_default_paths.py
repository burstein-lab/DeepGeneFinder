"""default_dgf_infer() and default_engine_root(): source checkout vs pip install."""

import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gene_finder.utils import default_paths


class DefaultDgfInferTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.repo = self.root / "repo"
        self.scripts = self.root / "venv" / "bin"
        self.scripts.mkdir(parents=True)
        self.platlib = self.root / "venv" / "lib" / "python3.12" / "site-packages"
        paths = {"scripts": str(self.scripts), "platlib": str(self.platlib)}
        env = {k: v for k, v in os.environ.items() if k != "DGF_INFER"}
        for p in (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(default_paths, "REPO_ROOT", self.repo),
            mock.patch.object(default_paths.sysconfig, "get_path", side_effect=paths.__getitem__),
            mock.patch.object(default_paths.shutil, "which", return_value=None),
        ):
            p.start()
            self.addCleanup(p.stop)

    def _touch(self, path: Path) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
        return str(path)

    def test_env_var_wins(self):
        self._touch(self.repo / "gene_finder_cpp" / "build" / "dgf_infer")
        os.environ["DGF_INFER"] = "/opt/custom/dgf_infer"
        self.assertEqual(default_paths.default_dgf_infer(), "/opt/custom/dgf_infer")

    def test_source_build_before_scripts_launcher(self):
        src = self._touch(self.repo / "gene_finder_cpp" / "build" / "dgf_infer")
        self._touch(self.scripts / "dgf_infer")
        self.assertEqual(default_paths.default_dgf_infer(), src)

    def test_engine_package_before_source_build(self):
        """deploy builds the engines with the engine package's TensorRT, which a source build may not load."""
        self._touch(self.repo / "gene_finder_cpp" / "build" / "dgf_infer")
        binary = self._touch(self.platlib / "deepgenefinder_cpp_cu13.scripts" / "dgf_infer")
        self.assertEqual(default_paths.default_dgf_infer(), binary)

    def test_pip_install_scripts_folder(self):
        pip = self._touch(self.scripts / "dgf_infer")
        self.assertEqual(default_paths.default_dgf_infer(), pip)

    def test_pip_install_binary_before_its_launcher(self):
        """The published engine wheels keep the binary in site-packages and a Python launcher in bin/."""
        self._touch(self.scripts / "dgf_infer")
        for cuda in ("cu12", "cu13"):
            with self.subTest(cuda):
                binary = self._touch(self.platlib / f"deepgenefinder_cpp_{cuda}.scripts" / "dgf_infer")
                self.assertEqual(default_paths.default_dgf_infer(), binary)
                os.remove(binary)

    def test_user_site_install(self):
        """pip install --user: the engine sits next to gene_finder in the user site, not in sysconfig's platlib."""
        binary = self._touch(self.repo / "deepgenefinder_cpp_cu13.scripts" / "dgf_infer")
        self.assertEqual(default_paths.default_dgf_infer(), binary)

    def test_path_lookup(self):
        with mock.patch.object(default_paths.shutil, "which", return_value="/usr/local/bin/dgf_infer"):
            self.assertEqual(default_paths.default_dgf_infer(), "/usr/local/bin/dgf_infer")

    def test_missing_falls_back_to_source_build_path(self):
        expected = str(self.repo / "gene_finder_cpp" / "build" / "dgf_infer")
        self.assertEqual(default_paths.default_dgf_infer(), expected)


class DefaultEngineRootTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.repo = self.root / "site-packages"
        self.repo.mkdir()
        env = {k: v for k, v in os.environ.items() if k not in ("DGF_ENGINE_ROOT", "XDG_DATA_HOME")}
        env["HOME"] = str(self.root / "home")
        for p in (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(default_paths, "REPO_ROOT", self.repo),
        ):
            p.start()
            self.addCleanup(p.stop)

    def test_env_var_wins(self):
        (self.repo / ".git").mkdir()
        os.environ["DGF_ENGINE_ROOT"] = "/engines"
        self.assertEqual(default_paths.default_engine_root(), "/engines")

    def test_source_checkout(self):
        (self.repo / ".git").mkdir()
        self.assertEqual(default_paths.default_engine_root(), str(self.repo / "outputs" / "rt_engines"))

    def test_pip_install_per_user(self):
        expected = os.path.join(str(self.root / "home"), ".local", "share", "deepgenefinder", "engines")
        self.assertEqual(default_paths.default_engine_root(), expected)

    def test_pip_install_xdg_data_home(self):
        os.environ["XDG_DATA_HOME"] = str(self.root / "data")
        self.assertEqual(default_paths.default_engine_root(), str(self.root / "data" / "deepgenefinder" / "engines"))


class ShippedModelsTest(unittest.TestCase):
    """``--model NAME``: the seven shipped models, next to the default one, all listed in models/MANIFEST.sha256."""

    def test_names(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("lean_cl1_edge", "lean_cl1_edge_fast_c032"):
                Path(d, name + ".pt").touch()
            default = os.path.join(d, "lean_cl1_edge.pt")
            with mock.patch.object(default_paths, "DEFAULT_CKPT", default):
                self.assertEqual(default_paths.model_ckpt("lean_cl1_edge"), default)
                for name in ("c032", "lean_cl1_edge_fast_c032", "lean_cl1_edge_fast_c032.pt"):
                    self.assertEqual(default_paths.model_ckpt(name), os.path.join(d, "lean_cl1_edge_fast_c032.pt"))
                for bad in ("c064", "lean_cl1", "../lean_cl1_edge", ""):
                    with self.subTest(bad=bad), self.assertRaises(ValueError):
                        default_paths.model_ckpt(bad)

    def test_every_model_ships_with_its_companions(self):
        manifest = Path(default_paths.REPO_ROOT, "models", "MANIFEST.sha256")
        if not manifest.is_file():
            self.skipTest("not a source checkout")
        listed = {
            line.split()[1][len("./genemodel/") :] for line in manifest.read_text().splitlines() if "  ./" in line
        }
        self.assertTrue(os.path.isfile(default_paths.model_ckpt(default_paths.DEFAULT_MODEL)))
        for name in default_paths.MODEL_NAMES:
            with self.subTest(name=name):
                for part in (".pt", ".thresholds.json", ".reranker.bin", ".partial/v3_bundle.json"):
                    self.assertIn(name + part, listed)

    def test_missing_file(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(default_paths, "DEFAULT_CKPT", os.path.join(d, "lean_cl1_edge.pt")):
                with self.assertRaisesRegex(FileNotFoundError, "lean_cl1_edge_fast_c048"):
                    default_paths.model_ckpt("c048")


class FetchModelsTest(unittest.TestCase):
    """fetch_models / model_ckpt in a checkout: the presets from the archive, checked against the manifest."""

    DEFAULT = "genemodel/lean_cl1_edge.pt"
    PRESET = "genemodel/lean_cl1_edge_fast_c032.pt"
    BUNDLE = "genemodel/lean_cl1_edge_fast_c032.partial/v3_bundle.json"

    def setUp(self):
        import hashlib
        import zipfile

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.models = Path(tmp.name, "repo", "models")
        (self.models / "genemodel").mkdir(parents=True)
        self.content = {self.DEFAULT: b"default", self.PRESET: b"preset", self.BUNDLE: b"bundle"}
        (self.models / self.DEFAULT).write_bytes(b"default")
        lines = ["# comment"] + [f"{hashlib.sha256(d).hexdigest()}  ./{n}" for n, d in self.content.items()]
        (self.models / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")
        self.archive = Path(tmp.name, "models.zip")
        with zipfile.ZipFile(self.archive, "w") as z:
            for name, data in self.content.items():
                z.writestr("models/" + name, data)
        ckpt = str(self.models / self.DEFAULT)
        for target, value in (("REPO_ROOT", self.models.parent), ("DEFAULT_CKPT", ckpt), ("_REPO_CKPT", Path(ckpt))):
            p = mock.patch.object(default_paths, target, value)
            p.start()
            self.addCleanup(p.stop)
        quiet = mock.patch("sys.stderr")
        quiet.start()
        self.addCleanup(quiet.stop)

    def fetch(self):
        return default_paths.fetch_models(self.archive.as_uri())

    def test_installs_the_missing_files(self):
        self.assertEqual(sorted(self.fetch()), sorted(str(self.models / n) for n in (self.PRESET, self.BUNDLE)))
        self.assertEqual((self.models / self.BUNDLE).read_bytes(), b"bundle")
        self.assertEqual(default_paths.fetch_models("file:///nonexistent/models.zip"), [])

    def test_replaces_outdated_presets_but_never_the_default(self):
        self.fetch()
        (self.models / self.PRESET).write_bytes(b"older release")
        (self.models / self.DEFAULT).write_bytes(b"my retrained default")
        self.assertEqual(self.fetch(), [str(self.models / self.PRESET)])
        self.assertEqual((self.models / self.PRESET).read_bytes(), b"preset")
        self.assertEqual((self.models / self.DEFAULT).read_bytes(), b"my retrained default")

    def test_a_mismatch_writes_nothing(self):
        import zipfile

        with zipfile.ZipFile(self.archive, "w") as z:
            z.writestr("models/" + self.PRESET, b"tampered")
            z.writestr("models/" + self.BUNDLE, b"bundle")
        with self.assertRaisesRegex(RuntimeError, "does not match"):
            self.fetch()
        self.assertFalse((self.models / self.BUNDLE).exists())

    def test_model_ckpt_fetches_a_missing_or_outdated_preset(self):
        preset = self.models / self.PRESET
        real = default_paths.fetch_models
        with mock.patch.object(default_paths, "fetch_models", side_effect=lambda: real(self.archive.as_uri())) as fetch:
            self.assertEqual(default_paths.model_ckpt("c032"), str(preset))
            preset.write_bytes(b"older release")
            self.assertEqual(default_paths.model_ckpt("c032"), str(preset))
            self.assertEqual(preset.read_bytes(), b"preset")
            default_paths.model_ckpt("c032")
            self.assertEqual(fetch.call_count, 2)
        preset.unlink()
        with mock.patch.object(default_paths, "fetch_models", side_effect=OSError("offline")):
            with self.assertRaisesRegex(FileNotFoundError, "c032 is missing: .*fetching it failed: offline"):
                default_paths.model_ckpt("c032")

    def test_model_ckpt_refreshes_every_file_of_an_outdated_preset(self):
        real = default_paths.fetch_models
        with mock.patch.object(default_paths, "fetch_models", side_effect=lambda: real(self.archive.as_uri())):
            default_paths.model_ckpt("c032")
            (self.models / self.PRESET).write_bytes(b"older release")
            (self.models / self.BUNDLE).write_bytes(b"older release")
            default_paths.model_ckpt("c032")
        self.assertEqual((self.models / self.BUNDLE).read_bytes(), b"bundle")
        (self.models / self.PRESET).write_bytes(b"older release")
        with mock.patch.object(default_paths, "fetch_models", side_effect=OSError("offline")):
            with self.assertRaisesRegex(FileNotFoundError, r"c032 is outdated or incomplete \(genemodel/.*c032\.pt"):
                default_paths.model_ckpt("c032")

    def test_files_tuned_next_to_a_current_preset_are_kept(self):
        real = default_paths.fetch_models
        with mock.patch.object(default_paths, "fetch_models", side_effect=lambda: real(self.archive.as_uri())):
            default_paths.model_ckpt("c032")
        (self.models / self.BUNDLE).write_bytes(b"tuned here")
        err = io.StringIO()
        with (
            mock.patch.object(default_paths, "fetch_models", side_effect=OSError("offline")),
            mock.patch("sys.stderr", err),
        ):
            self.assertEqual(default_paths.model_ckpt("c032"), str(self.models / self.PRESET))
        self.assertEqual((self.models / self.BUNDLE).read_bytes(), b"tuned here")
        self.assertIn(f"Note: lean_cl1_edge_fast_c032: using {self.BUNDLE} as they are", err.getvalue())
        self.assertEqual(self.fetch(), [])


if __name__ == "__main__":
    unittest.main()
