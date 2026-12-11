"""The C++ single-pass paths no shipped engine uses, through ``dgf_infer``.

Every deployed engine is an fp16 up + start model with the fused upstream pool. The other configurations run code no
production engine reaches:

* the non-fused upstream path (an fp32 export: the fp32 contig map, ``slice_pad_gather`` + the fusion engine's own
  attention pool),
* an up-only model (no start tower) on the fused path.

Each case exports a seeded random-weight tiny GeneModel with the repo's exporter, whose fidelity check scores every
candidate of a synthetic genome through ``dgf_infer`` (the whole C++ pipeline) and through PyTorch (fp32); the export
fails when they disagree. The test asserts the check ran and passed, and that the sidecar has the intended geometry.
Opt-in (``DGF_GPU_TESTS=1``); needs a GPU, TensorRT and a built ``gene_finder_cpp/build/dgf_infer`` (or
``$DGF_INFER``).
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from tests.e2e._helpers import (
    REPO_ROOT,
    build_tiny_checkpoint,
    build_tiny_singlepass_engines,
    has_gpu,
    has_trt,
)

DGF_INFER = os.environ.get("DGF_INFER") or str(REPO_ROOT / "gene_finder_cpp" / "build" / "dgf_infer")

# (tag, towers, precision, fused upstream pool expected). pool_heads 4: the fused pool supports 1 / 4 / 8 heads.
CASES = (
    ("fp32_up_start", ("up", "start"), "fp32", False),
    ("fp16_up_only", ("up",), "fp16", True),
)


@unittest.skipUnless(os.environ.get("DGF_GPU_TESTS") == "1", "opt-in: set DGF_GPU_TESTS=1")
@unittest.skipUnless(
    has_gpu() and has_trt() and os.path.isfile(DGF_INFER), "GPU, TensorRT and a built dgf_infer required"
)
class TestCppSinglePassPaths(unittest.TestCase):
    def test_paths_reproduce_pytorch(self):
        with tempfile.TemporaryDirectory() as tmp:
            for tag, towers, precision, fused in CASES:
                with self.subTest(tag):
                    ckpt = os.path.join(tmp, f"{tag}.pt")
                    build_tiny_checkpoint(ckpt, towers=towers, pool_heads=4)
                    _, _, sidecar = build_tiny_singlepass_engines(
                        ckpt,
                        os.path.join(tmp, tag),
                        tile=256,
                        precision=precision,
                        dgf_infer=DGF_INFER,
                        timeout=900,
                        extra_args=("--no-masked-encoder",),
                    )
                    with open(sidecar) as f:
                        sc = json.load(f)
                    geo = sc["geometry"]
                    self.assertEqual(geo["use_up"], 1)
                    self.assertEqual(geo["use_start"], int("start" in towers))
                    self.assertEqual(bool(sc.get("fused_up_pool", False)), fused)
                    fid = sc.get("cpp_fidelity")
                    self.assertIsNotNone(fid, f"{tag}: the C++ fidelity check did not run")
                    self.assertTrue(fid["ok"], f"{tag}: C++ vs PyTorch {fid}")
                    self.assertGreater(fid["n"], 1000)


if __name__ == "__main__":
    unittest.main()
