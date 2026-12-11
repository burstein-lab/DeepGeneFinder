"""The inference ORF helpers must follow the ORF backend ``orf_api`` actually picked.

CuPy can be importable with no usable GPU (``CUDA_VISIBLE_DEVICES=``). ``orf_api`` then falls back to the NumPy
finder, and ``pipeline._extract_all_orfs`` must not build its offsets with CuPy (-> ``cudaErrorNoDevice``).
"""

import os
import subprocess
import sys
import unittest

_SNIPPET = r"""
import numpy as np
from gene_finder.inference import _orf_helpers as h
from gene_finder.inference.inference_config import InferenceConfig
from gene_finder.inference.pipeline import GenePredictionPipeline

assert h.BACKEND_LABEL == "CPU", h.BACKEND_LABEL
assert h._HAS_CUPY is False and h.cp is None
p = object.__new__(GenePredictionPipeline)
p.cfg = InferenceConfig(genetic_code="11", tqdm_bar=False)
p.device_id = 0
seq = "ATG" + "GCT" * 40 + "TAA"
orfs = p._extract_all_orfs(["CC" + seq + "GG", seq])
assert isinstance(orfs, np.ndarray) and len(orfs) >= 2, orfs
print("OK", len(orfs))
"""


# CuPy not installed at all: ``sys.modules["cupy"] = None`` makes every ``import cupy`` fail like a missing package.
_NO_CUPY_SNIPPET = r"""
import sys
sys.modules["cupy"] = None
import numpy as np
import gene_finder.inference.reranker  # noqa: F401  (imports preprocess.coding_potential)
import gene_finder.inference.run  # noqa: F401
from gene_finder.inference import _orf_helpers as h
from gene_finder.inference.inference_config import InferenceConfig
from gene_finder.inference.pipeline import GenePredictionPipeline
from gene_finder.preprocess import coding_potential, orf_api  # noqa: F401
import gene_finder.preprocess as P

# Package-level names resolve through orf_api (the backend it picked), never through the CUDA finder.
from gene_finder.preprocess import ORFFinder

assert ORFFinder.__module__ == "gene_finder.preprocess.find_orf_cpu", ORFFinder.__module__
assert not hasattr(P, "no_such_name")
assert h.BACKEND_LABEL == "CPU", h.BACKEND_LABEL
p = object.__new__(GenePredictionPipeline)
p.cfg = InferenceConfig(genetic_code="11", tqdm_bar=False)
p.device_id = 0
seq = "ATG" + "GCT" * 40 + "TAA"
orfs = p._extract_all_orfs(["CC" + seq + "GG", seq])
assert isinstance(orfs, np.ndarray) and len(orfs) >= 2, orfs
print("OK", len(orfs))
"""


class NoVisibleGpuTests(unittest.TestCase):
    def test_extract_orfs_without_visible_gpu(self):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        r = subprocess.run([sys.executable, "-c", _SNIPPET], env=env, capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        self.assertIn("OK", r.stdout)

    def test_predict_path_imports_without_cupy(self):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        r = subprocess.run(
            [sys.executable, "-c", _NO_CUPY_SNIPPET], env=env, capture_output=True, text=True, timeout=300
        )
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        self.assertIn("OK", r.stdout)


if __name__ == "__main__":
    unittest.main()
