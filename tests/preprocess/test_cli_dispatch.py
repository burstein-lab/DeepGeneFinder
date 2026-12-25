"""
Tests for gene_finder.__main__ CLI dispatch.

Covers:
- No args prints usage and exits 0
- --help exits 0
- Unknown command exits 1
- Known commands have required keys
"""

import os
import sys
import unittest
from unittest.mock import MagicMock, patch

from gene_finder.__main__ import COMMANDS, main


class TestCLIDispatch(unittest.TestCase):
    def test_no_args_exits_0(self):
        with patch.object(sys, "argv", ["gene_finder"]):
            with self.assertRaises(SystemExit) as cm:
                main()
            self.assertEqual(cm.exception.code, 0)

    def test_help_flag_exits_0(self):
        with patch.object(sys, "argv", ["gene_finder", "--help"]):
            with self.assertRaises(SystemExit) as cm:
                main()
            self.assertEqual(cm.exception.code, 0)

    def test_unknown_command_exits_1(self):
        with patch.object(sys, "argv", ["gene_finder", "nonexistent_cmd"]):
            with self.assertRaises(SystemExit) as cm:
                main()
            self.assertEqual(cm.exception.code, 1)

    def test_all_commands_have_required_keys(self):
        for name, info in COMMANDS.items():
            with self.subTest(command=name):
                self.assertIn("module", info, f"Command '{name}' missing 'module' key")
                self.assertIn("help", info, f"Command '{name}' missing 'help' key")

    @patch("importlib.import_module")
    def test_known_command_imports_module(self, mock_import):
        mock_mod = MagicMock()
        mock_mod.cli.return_value = None
        mock_import.return_value = mock_mod
        with patch.object(sys, "argv", ["gene_finder", "predict", "genome.fasta"]):
            with self.assertRaises(SystemExit) as cm:
                main()
            self.assertEqual(cm.exception.code, 0)
        mock_import.assert_called_once_with("gene_finder.inference.run")
        mock_mod.cli.assert_called_once()

    @patch("importlib.import_module")
    def test_gpus_numbered_as_nvidia_smi_does(self, mock_import):
        mock_import.return_value.cli.return_value = None
        for preset, expected in ((None, "PCI_BUS_ID"), ("FASTEST_FIRST", "FASTEST_FIRST")):
            env = {} if preset is None else {"CUDA_DEVICE_ORDER": preset}
            with (
                self.subTest(preset=preset),
                patch.dict(os.environ, env),
                patch.object(sys, "argv", ["gene_finder", "predict", "genome.fasta"]),
            ):
                if preset is None:
                    os.environ.pop("CUDA_DEVICE_ORDER", None)
                with self.assertRaises(SystemExit):
                    main()
                self.assertEqual(os.environ.get("CUDA_DEVICE_ORDER"), expected)


class TestCLIConsistency(unittest.TestCase):
    """One program name, --version, errors on stderr, the identify-table usage line."""

    def _run(self, argv):
        import contextlib
        import io

        out, err = io.StringIO(), io.StringIO()
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as cm:
                main()
        return cm.exception.code, out.getvalue(), err.getvalue()

    def test_help_names_the_tool_and_its_paper(self):
        from gene_finder import __version__

        code, out, _ = self._run(["gene_finder", "--help"])
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith(f"DeepGeneFinder {__version__}: "), out[:80])
        self.assertIn("https://doi.org/10.64898/2026.12.12.773494", out)
        self.assertIn("CC BY-NC 4.0", out)

    def test_version(self):
        from gene_finder import __version__

        code, out, _ = self._run(["gene_finder", "--version"])
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), f"gene-finder {__version__}")
        self.assertRegex(__version__, r"^\d+\.\d+")

    def test_unknown_command_goes_to_stderr(self):
        code, out, err = self._run(["gene_finder", "nonexistent_cmd"])
        self.assertEqual((code, out), (1, ""))
        self.assertIn("unknown command", err)

    def test_usage_line_names_gene_finder_cmd(self):
        code, out, _ = self._run(["gene_finder", "identify-table", "--help"])
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith("usage: gene-finder identify-table"), out[:80])

    def test_export_tensorrt_registered(self):
        self.assertEqual(COMMANDS["export-tensorrt"]["module"], "gene_finder.inference.export.export_tensorrt")


class TestLazyPackageAttributes(unittest.TestCase):
    """Private / dunder probes do not import every submodule."""

    def test_private_names_fail_fast(self):
        import subprocess

        code = (
            "import sys, gene_finder; assert gene_finder.__version__; "
            "assert not hasattr(gene_finder, '_nope'); assert not hasattr(gene_finder, '__wrapped__'); "
            "print('torch' in sys.modules)"
        )
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "False")


if __name__ == "__main__":
    unittest.main(verbosity=2)
