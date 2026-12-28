"""Unified Parquet schema for gene predictions - matches C++ engine output.

Provides save/load functions with optimal compression and column pruning.
Works on Parquet files produced by both the C++ and Python pipelines.

pyarrow is optional (``pip install "deepgenefinder[parquet]"``): it is imported only to write or read Parquet, so
the column names and :func:`apply_coord_convention` (used by every output writer) work without it.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, List, Optional, Union

if TYPE_CHECKING:
    import pandas as pd

# ---------------------------------------------------------------------------
# Schema - matches gene_finder_cpp/src/output_writer_parquet.cpp exactly
# ---------------------------------------------------------------------------

# Core columns present in BOTH C++ and Python output
CORE_COLUMNS = ["sequence_id", "start", "stop", "strand", "frame", "score", "length"]

# Optional column of partial-genes runs (``predict --partial-genes``): Prodigal-style partial code ("00" complete,
# "10"/"01"/"11" = left/right end open in forward coordinates). Present only in that mode, as in the C++ writer.
PARTIAL_COLUMN = "partial"
# NCBI genetic code each gene was called under (the CLI's runs)
TABLE_COLUMN = "transl_table"

# Compression and row-group settings
_COMPRESSION = "zstd"
_ROW_GROUP_SIZE = 500_000

PYARROW_HINT = 'Parquet needs pyarrow: pip install "deepgenefinder[parquet]" (or pip install pyarrow)'


def have_pyarrow() -> bool:
    """True when pyarrow can be imported (Parquet output and input)."""
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        return False
    return True


def _pyarrow():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as e:
        raise ImportError(PYARROW_HINT) from e
    return pa, pq


def _schemas():
    """``CORE_SCHEMA`` (both pipelines' columns), ``PREDICTIONS_SCHEMA`` (+ ``source_file``, Python's multi-file
    runs) and ``OPTIONAL_FIELDS`` (``partial``, ``transl_table``), built on first use."""
    pa, _ = _pyarrow()
    core = [
        pa.field("sequence_id", pa.utf8()),
        pa.field("start", pa.int32()),
        pa.field("stop", pa.int32()),
        pa.field("strand", pa.utf8()),
        pa.field("frame", pa.int8()),
        pa.field("score", pa.float32()),
        pa.field("length", pa.int32()),
    ]
    return {
        "CORE_SCHEMA": pa.schema(core),
        "PREDICTIONS_SCHEMA": pa.schema([pa.field("source_file", pa.utf8()), *core]),
        "OPTIONAL_FIELDS": [pa.field(PARTIAL_COLUMN, pa.utf8()), pa.field(TABLE_COLUMN, pa.int8())],
    }


def __getattr__(name):  # CORE_SCHEMA / PREDICTIONS_SCHEMA / OPTIONAL_FIELDS without importing pyarrow up front
    if name in ("CORE_SCHEMA", "PREDICTIONS_SCHEMA", "OPTIONAL_FIELDS"):
        value = _schemas()[name]
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _build_schema_for_df(df: pd.DataFrame):
    """Build an Arrow schema matching the columns actually present in df."""
    pa, _ = _pyarrow()
    schemas = _schemas()
    full_map = {f.name: f for f in list(schemas["PREDICTIONS_SCHEMA"]) + schemas["OPTIONAL_FIELDS"]}
    fields = [full_map[col] for col in df.columns if col in full_map]
    return pa.schema(fields)


def _local_path(path: Union[str, Path]) -> str:
    """Return a normalized local filesystem path string for Arrow I/O."""
    return str(Path(path).expanduser().resolve())


def apply_coord_convention(df: pd.DataFrame, coords: str = "half_open") -> pd.DataFrame:
    """Re-base start/stop to the requested coordinate convention for delimited/Parquet output.

    Internal coordinates are 0-based half-open ``[start, stop)``. ``"closed"`` emits 1-based
    inclusive ``[start+1, stop]`` (the same rebasing GFF3 uses): ``start`` is shifted +1 while
    ``stop`` and ``length`` are unchanged. ``"half_open"`` (or ``"half-open"``) returns df unchanged. The input df is
    never mutated; a copy is returned only when a shift is applied. The default here is ``"half_open"``;
    the ``predict`` CLI (``--coords``) and ``dgf_infer`` default to ``"closed"``.
    """
    coords = coords.replace("-", "_")  # "half-open" (the --coords spelling) == "half_open"
    if coords == "half_open":
        return df
    if coords != "closed":
        raise ValueError(f"coords must be 'half_open' (or 'half-open') or 'closed', got {coords!r}")
    out = df.copy()
    out["start"] = (out["start"] + 1).astype(df["start"].dtype)
    return out


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------


def save_predictions(
    df: pd.DataFrame,
    path: Union[str, Path],
    compression: str = _COMPRESSION,
    row_group_size: int = _ROW_GROUP_SIZE,
    coords: str = "half_open",
) -> None:
    """Write a predictions DataFrame to Parquet with optimal settings.

    Args:
        df: DataFrame with unified schema columns.
        path: Output file path.
        compression: Parquet compression codec (default: zstd).
        row_group_size: Max rows per row group (default: 500k).
        coords: Coordinate convention for the emitted start/stop - ``"half_open"`` (0-based
            ``[start, stop)``, default; matches the internal representation) or ``"closed"``
            (1-based inclusive ``[start+1, stop]``, matching GFF3). See ``apply_coord_convention``.
            The ``predict`` CLI writes ``closed`` by default (``--coords``); this library default does not, and
            the Parquet file records no convention, so pass ``coords="closed"`` to match the CLI's files.
    """
    pa, pq = _pyarrow()
    df = apply_coord_convention(df, coords)
    path = _local_path(path)
    schema = _build_schema_for_df(df)
    table = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
    # Use an explicit Arrow file sink to avoid pyarrow filesystem auto-registration
    # issues seen on some remote/server environments for local `file://` handling.
    with pa.OSFile(path, "wb") as sink:
        pq.write_table(table, sink, compression=compression, row_group_size=row_group_size)


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------


def load_predictions(
    path: Union[str, Path],
    columns: Optional[List[str]] = None,
    threshold: Optional[float] = None,
) -> pd.DataFrame:
    """Load a predictions Parquet file (from either C++ or Python pipeline).

    Handles both formats transparently:
      - C++ output: 7 columns (no source_file)
      - Python output: 8 columns (with source_file)
    plus the ``partial`` column in partial-genes runs and ``transl_table`` (0.3.0 on).

    Args:
        path: Path to a .parquet file.
        columns: Optional list of columns to read (column pruning).
            If a requested column doesn't exist in the file, it is silently skipped.
        threshold: If provided, add an int8 0/1 ``prediction`` column (1 where score >= threshold).

    Returns:
        pandas DataFrame with available columns.
    """
    pa, pq = _pyarrow()
    path = _local_path(path)
    with pa.memory_map(path, "r") as source:
        file_columns = pq.read_schema(source).names

    # Intersect requested columns with what actually exists in the file
    if columns is not None:
        read_cols = [c for c in columns if c in file_columns]
        if not read_cols:
            read_cols = None  # fall back to reading everything
    else:
        read_cols = None

    with pa.memory_map(path, "r") as source:
        df = pq.read_table(source, columns=read_cols).to_pandas()

    # Add derived columns on demand
    if threshold is not None and "score" in df.columns:
        import numpy as np

        df["prediction"] = (df["score"] >= threshold).astype(np.int8)

    return df
