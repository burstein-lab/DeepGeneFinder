"""Tests for gene_finder.inference.parquet_schema - unified Parquet save/load."""

import os
import tempfile
import unittest

import numpy as np
import pandas as pd

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:  # the optional [parquet] extra
    raise unittest.SkipTest("pyarrow not installed (pip install 'deepgenefinder[parquet]')")

from gene_finder.inference.parquet_schema import (  # noqa: E402
    CORE_COLUMNS,
    CORE_SCHEMA,
    PREDICTIONS_SCHEMA,
    load_predictions,
    save_predictions,
)


def _make_predictions_df(n: int = 100, with_source_file: bool = True) -> pd.DataFrame:
    """Create a sample predictions DataFrame matching unified schema."""
    rng = np.random.RandomState(42)
    data = {
        "sequence_id": pd.array([f"contig_{i % 5}" for i in range(n)], dtype="string"),
        "start": rng.randint(0, 100_000, size=n).astype(np.int32),
        "stop": rng.randint(100, 200_000, size=n).astype(np.int32),
        "strand": pd.array(rng.choice(["+", "-"], size=n), dtype="string"),
        "frame": rng.randint(0, 3, size=n).astype(np.int8),
        "score": rng.rand(n).astype(np.float32),
        "length": rng.randint(90, 10_000, size=n).astype(np.int32),
    }
    if with_source_file:
        data = {"source_file": pd.array(["genome.fasta"] * n, dtype="string"), **data}
    return pd.DataFrame(data)


class TestParquetSchema(unittest.TestCase):
    def test_core_columns_match_schema(self):
        schema_names = [f.name for f in CORE_SCHEMA]
        self.assertEqual(CORE_COLUMNS, schema_names)

    def test_predictions_schema_has_source_file(self):
        names = [f.name for f in PREDICTIONS_SCHEMA]
        self.assertIn("source_file", names)
        self.assertEqual(names[0], "source_file")

    def test_core_is_subset_of_full(self):
        core_names = set(f.name for f in CORE_SCHEMA)
        full_names = set(f.name for f in PREDICTIONS_SCHEMA)
        self.assertTrue(core_names.issubset(full_names))


class TestSaveLoadRoundTrip(unittest.TestCase):
    def test_roundtrip_with_source_file(self):
        """Python output: 8 columns including source_file."""
        df = _make_predictions_df(n=50, with_source_file=True)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "preds.parquet")
            save_predictions(df, path)

            loaded = load_predictions(path)
            self.assertEqual(set(loaded.columns), set(df.columns))
            self.assertEqual(len(loaded), 50)
            np.testing.assert_array_equal(loaded["start"].values, df["start"].values)
            np.testing.assert_array_almost_equal(loaded["score"].values, df["score"].values, decimal=5)

    def test_roundtrip_coords_closed(self):
        """coords='closed' shifts start +1 (1-based inclusive); stop unchanged. Default is half-open."""
        df = _make_predictions_df(n=40, with_source_file=True)
        start0 = df["start"].copy()
        with tempfile.TemporaryDirectory() as td:
            closed_path = os.path.join(td, "closed.parquet")
            ho_path = os.path.join(td, "half_open.parquet")
            save_predictions(df, closed_path, coords="closed")
            save_predictions(df, ho_path)  # library default = half_open

            closed = load_predictions(closed_path)
            half_open = load_predictions(ho_path)
            np.testing.assert_array_equal(closed["start"].values, df["start"].values + 1)
            np.testing.assert_array_equal(closed["stop"].values, df["stop"].values)
            np.testing.assert_array_equal(half_open["start"].values, df["start"].values)
            self.assertEqual(closed["start"].dtype, df["start"].dtype)
            # Input df must not be mutated.
            np.testing.assert_array_equal(df["start"].values, start0.values)

    def test_roundtrip_without_source_file(self):
        """C++ output: 7 columns, no source_file."""
        df = _make_predictions_df(n=50, with_source_file=False)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "preds.parquet")
            save_predictions(df, path)

            loaded = load_predictions(path)
            self.assertEqual(set(loaded.columns), set(df.columns))
            self.assertNotIn("source_file", loaded.columns)

    def test_column_pruning(self):
        df = _make_predictions_df(n=30, with_source_file=True)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "preds.parquet")
            save_predictions(df, path)

            loaded = load_predictions(path, columns=["sequence_id", "score"])
            self.assertEqual(set(loaded.columns), {"sequence_id", "score"})

    def test_column_pruning_missing_column_skipped(self):
        df = _make_predictions_df(n=30, with_source_file=False)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "preds.parquet")
            save_predictions(df, path)

            # source_file doesn't exist in C++ output - should be silently skipped
            loaded = load_predictions(path, columns=["sequence_id", "source_file", "score"])
            self.assertIn("sequence_id", loaded.columns)
            self.assertIn("score", loaded.columns)
            self.assertNotIn("source_file", loaded.columns)

    def test_threshold_derived_column(self):
        df = _make_predictions_df(n=100, with_source_file=False)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "preds.parquet")
            save_predictions(df, path)

            loaded = load_predictions(path, threshold=0.5)
            self.assertIn("prediction", loaded.columns)
            expected = (df["score"] >= 0.5).astype(np.int8)
            np.testing.assert_array_equal(loaded["prediction"].values, expected.values)

    def test_zstd_compression(self):
        df = _make_predictions_df(n=200, with_source_file=True)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "preds.parquet")
            save_predictions(df, path)

            with pa.memory_map(path, "r") as source:
                metadata = pq.read_metadata(source)
            self.assertEqual(metadata.num_rows, 200)
            for i in range(metadata.num_columns):
                self.assertEqual(metadata.row_group(0).column(i).compression, "ZSTD")

    def test_cross_engine_compatibility(self):
        """Simulate C++ (7 cols) and Python (8 cols) outputs, load both."""
        cpp_df = _make_predictions_df(n=20, with_source_file=False)
        python_df = _make_predictions_df(n=20, with_source_file=True)

        with tempfile.TemporaryDirectory() as td:
            cpp_path = os.path.join(td, "cpp_preds.parquet")
            py_path = os.path.join(td, "py_preds.parquet")
            save_predictions(cpp_df, cpp_path)
            save_predictions(python_df, py_path)

            cpp_loaded = load_predictions(cpp_path)
            py_loaded = load_predictions(py_path)

            # Both should have the 7 core columns
            for col in CORE_COLUMNS:
                self.assertIn(col, cpp_loaded.columns)
                self.assertIn(col, py_loaded.columns)

            # Only Python output has source_file
            self.assertNotIn("source_file", cpp_loaded.columns)
            self.assertIn("source_file", py_loaded.columns)

    def test_arrow_types_match_schema(self):
        """Verify that saved Parquet uses the correct Arrow types."""
        df = _make_predictions_df(n=10, with_source_file=True)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "preds.parquet")
            save_predictions(df, path)

            with pa.memory_map(path, "r") as source:
                schema = pq.read_schema(source)

            self.assertEqual(schema.field("start").type, CORE_SCHEMA.field("start").type)
            self.assertEqual(schema.field("score").type, CORE_SCHEMA.field("score").type)
            self.assertEqual(schema.field("frame").type, CORE_SCHEMA.field("frame").type)


if __name__ == "__main__":
    unittest.main()
