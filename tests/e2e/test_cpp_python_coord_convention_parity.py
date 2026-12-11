"""Writer-level coordinate-convention parity between the Python and C++ backends.

Both backends store ORFs internally as 0-based half-open [start, stop) and re-base only at write
time. This test feeds the *same* logical predictions to the Python writer (``write_csv``) and the C++
writer (``dgf_cpp.write_predictions``) and asserts the emitted start/stop columns are identical for
both conventions - half-open (start unchanged) and closed (start+1, stop unchanged). GPU-free: it only
constructs GenePrediction values and writes CSV files.
"""

from __future__ import annotations

import csv
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from gene_finder.inference.output_writers import write_csv
from tests.e2e._helpers import has_dgf_cpp

# Logical predictions shared by both backends (sequence_id, start, stop, strand, frame, score).
_PREDS = [
    (0, 100, 500, 1, 1, 0.9),
    (0, 700, 1000, -1, 2, 0.8),
    (0, 1200, 1290, 1, 0, 0.55),
]
_SEQIDS = ["contig0"]


def _read_start_stop(path, sep=","):
    with open(path) as f:
        rows = list(csv.DictReader(f, delimiter=sep))
    return [(int(r["start"]), int(r["stop"])) for r in rows]


@unittest.skipUnless(has_dgf_cpp(), "dgf_cpp required")
class TestCoordConventionParity(unittest.TestCase):
    def _python_df(self):
        return pd.DataFrame(
            {
                "sequence_id": pd.array([_SEQIDS[s] for s, *_ in _PREDS], dtype="string"),
                "start": np.array([p[1] for p in _PREDS], dtype=np.int32),
                "stop": np.array([p[2] for p in _PREDS], dtype=np.int32),
                "strand": pd.array(["+" if p[3] == 1 else "-" for p in _PREDS], dtype="string"),
                "frame": np.array([p[4] for p in _PREDS], dtype=np.int8),
                "score": np.array([p[5] for p in _PREDS], dtype=np.float32),
                "length": np.array([p[2] - p[1] for p in _PREDS], dtype=np.int32),
            }
        )

    def test_csv_start_stop_parity_both_conventions(self):
        import dgf_cpp

        cpp_preds = [
            dgf_cpp.GenePrediction(sequence_id=s, start=a, stop=b, strand=st, frame=fr, score=sc)
            for (s, a, b, st, fr, sc) in _PREDS
        ]
        df = self._python_df()

        cases = [
            ("half_open", dgf_cpp.CoordConvention.HalfOpen0),
            ("closed", dgf_cpp.CoordConvention.Closed1),
        ]
        with tempfile.TemporaryDirectory() as td:
            for py_coords, cpp_coords in cases:
                py_path = os.path.join(td, f"py_{py_coords}.csv")
                cpp_path = os.path.join(td, f"cpp_{py_coords}.csv")
                write_csv(df, py_path, coords=py_coords)
                dgf_cpp.write_predictions(cpp_preds, cpp_path, _SEQIDS, dgf_cpp.OutputFormat.CSV, cpp_coords)
                py = _read_start_stop(py_path)
                cpp = _read_start_stop(cpp_path)
                self.assertEqual(py, cpp, f"start/stop mismatch for coords={py_coords}")
                # And confirm the convention actually took effect.
                if py_coords == "closed":
                    self.assertEqual(py[0], (101, 500))
                else:
                    self.assertEqual(py[0], (100, 500))


if __name__ == "__main__":
    unittest.main()
