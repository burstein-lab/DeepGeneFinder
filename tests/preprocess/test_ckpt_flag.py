"""``--ckpt`` is the checkpoint flag of every CLI."""

import unittest


class CkptFlagTests(unittest.TestCase):
    def test_export_tensorrt(self):
        from gene_finder.inference.export.export_tensorrt import build_parser

        self.assertEqual(build_parser().parse_args(["--ckpt", "m.pt", "-o", "m.engine"]).checkpoint, "m.pt")

    def test_interpret(self):
        from gene_finder.evaluation.interpret import build_parser

        self.assertEqual(build_parser().parse_args(["--ckpt", "m.pt"]).checkpoint, "m.pt")

    def test_tune_reranker(self):
        from gene_finder.inference.reranker import build_parser

        self.assertEqual(build_parser().parse_args(["--ckpt", "a.pt", "b.pt"]).checkpoints, ["a.pt", "b.pt"])


if __name__ == "__main__":
    unittest.main()
