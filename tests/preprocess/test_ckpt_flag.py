"""``--ckpt`` is the checkpoint flag of every CLI."""

import contextlib
import io
import unittest
from unittest import mock


class CkptFlagTests(unittest.TestCase):
    def test_export_tensorrt(self):
        from gene_finder.inference.export.export_tensorrt import build_parser

        self.assertEqual(build_parser().parse_args(["--ckpt", "m.pt", "-o", "m.engine"]).checkpoint, "m.pt")

    def test_interpret(self):
        from gene_finder.evaluation.interpret import build_parser

        self.assertEqual(build_parser().parse_args(["--ckpt", "m.pt"]).checkpoint, "m.pt")

    def test_interpret_model_by_name(self):
        from gene_finder.evaluation import interpret
        from gene_finder.utils import default_paths

        self.assertEqual(interpret.build_parser().parse_args([]).checkpoint, default_paths.DEFAULT_CKPT)
        with (
            mock.patch.object(default_paths, "model_ckpt", return_value=__file__) as by_name,
            mock.patch.object(interpret, "load_model", side_effect=InterruptedError) as load,
        ):
            with self.assertRaises(InterruptedError):
                interpret.main(["--model", "c032", "--device", "cpu"])
        by_name.assert_called_once_with("c032")
        self.assertEqual(load.call_args.args[0], __file__)
        for argv, message in ((["--model", "nope"], "Error: --model: unknown model"),
                              (["--ckpt", "nosuch.pt"], "Error: checkpoint not found: nosuch.pt")):  # fmt: skip
            with self.assertRaises(SystemExit) as e:
                interpret.main(argv)
            self.assertIn(message, str(e.exception))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            interpret.build_parser().parse_args(["--model", "c032", "--ckpt", "m.pt"])

    def test_tune_reranker(self):
        from gene_finder.inference.reranker import build_parser

        self.assertEqual(build_parser().parse_args(["--ckpt", "a.pt", "b.pt"]).checkpoints, ["a.pt", "b.pt"])


if __name__ == "__main__":
    unittest.main()
