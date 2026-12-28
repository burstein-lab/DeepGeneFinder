"""``scripts/interpret_model.py``: the checkpoint flags of the model-interpretation script.

It is a development script outside the package - it needs matplotlib, which gene-finder itself does not - so it
is loaded by path, and these tests skip where matplotlib is not installed. They reach no figure: the model load
is mocked, which is also what keeps them fast.
"""

import contextlib
import importlib.util
import io
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "interpret_model.py"
HAS_MPL = importlib.util.find_spec("matplotlib") is not None
_MOD = None


def _load():
    global _MOD
    if _MOD is None:
        spec = importlib.util.spec_from_file_location("interpret_model", SCRIPT)
        _MOD = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_MOD)
    return _MOD


@unittest.skipUnless(HAS_MPL, "the script needs matplotlib; the package does not")
class InterpretModelTests(unittest.TestCase):
    def test_ckpt_flag(self):
        self.assertEqual(_load().build_parser().parse_args(["--ckpt", "m.pt"]).checkpoint, "m.pt")

    def test_model_by_name(self):
        from gene_finder.utils import default_paths

        script = _load()
        self.assertEqual(script.build_parser().parse_args([]).checkpoint, default_paths.DEFAULT_CKPT)
        with (
            mock.patch.object(default_paths, "model_ckpt", return_value=__file__) as by_name,
            mock.patch.object(script, "load_model", side_effect=InterruptedError) as load,
        ):
            with self.assertRaises(InterruptedError):
                script.main(["--model", "c032", "--device", "cpu"])
        by_name.assert_called_once_with("c032")
        self.assertEqual(load.call_args.args[0], __file__)
        for argv, message in ((["--model", "nope"], "Error: --model: unknown model"),
                              (["--ckpt", "nosuch.pt"], "Error: checkpoint not found: nosuch.pt")):  # fmt: skip
            with self.assertRaises(SystemExit) as e:
                script.main(argv)
            self.assertIn(message, str(e.exception))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            script.build_parser().parse_args(["--model", "c032", "--ckpt", "m.pt"])


if __name__ == "__main__":
    unittest.main()
