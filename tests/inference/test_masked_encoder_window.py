"""The segment-masked encoder's window cap (export_tensorrt.build_masked_encoder): every packed window is checked
against the plain encoder engine on its own, so the recorded max_window never exceeds that engine's input length
(a longer window cannot be checked against it)."""

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from gene_finder.inference.export import export_tensorrt as et


class TestMaskedEncoderWindowCap(unittest.TestCase):
    def _build(self, plain_len):
        model = SimpleNamespace(tower_dim=4)
        seen = {}

        def check(plain, masked, C, gap, max_len, max_window):
            seen["max_window"] = max_window
            return 10, 10

        with (
            tempfile.TemporaryDirectory() as d,
            mock.patch.object(et, "engine_max_len", return_value=plain_len),
            mock.patch.object(et, "check_masked_encoder", side_effect=check),
            mock.patch.object(et, "build_encoder_engine"),
            mock.patch.object(et, "export_masked_encoder_onnx"),
            mock.patch("gene_finder.inference.export.export_single_pass.masked_encoder_gap", return_value=48),
        ):
            out = et.build_masked_encoder(model, os.path.join(d, "m.engine"), os.path.join(d, "p.engine"), "fp16", 1)
        return seen["max_window"], out["encoder_masked"]["max_window"]

    def test_window_capped_at_the_plain_engine_length(self):
        self.assertEqual(self._build(65536), (65536, 65536))

    def test_default_window_when_the_plain_engine_is_longer(self):
        want = et.masked_max_window(SimpleNamespace(tower_dim=4))
        self.assertEqual(self._build(262144), (want, want))


if __name__ == "__main__":
    unittest.main()
