"""Output writers for gene predictions - matches C++ engine output formats.

Produces CSV, TSV, GFF3, and BED files identical to the C++ output_writer.cpp.
All functions accept a unified-schema DataFrame (from to_dataframe() or load_predictions()).
"""

from itertools import chain, islice
from pathlib import Path
from typing import Iterable, Sequence, Union

import numpy as np
import pandas as pd

from .parquet_schema import CORE_COLUMNS, PARTIAL_COLUMN, TABLE_COLUMN, apply_coord_convention

# Rows per format-and-write batch. Big enough to amortize the per-call overhead, small enough
# that the formatted chunk and its argument tuple stay in cache (~1-2 MB of text).
ROW_CHUNK = 16384


def write_rows(f, template: str, columns: Sequence[Iterable], chunk: int = ROW_CHUNK) -> None:
    """Format ``columns`` row-wise through ``template`` and write them in chunks.

    ``template`` is a single row's ``%``-format string; ``columns`` holds one iterable per
    placeholder, in order. Each batch is rendered by one ``(template * k) % args`` - the
    formatting loop runs in C instead of per row in Python.

    Pass plain Python scalars (``.tolist()``), not numpy ones: ``%`` on a numpy scalar goes
    through ``__index__``/``__float__`` and gives back the per-row overhead this avoids.
    """
    rows = zip(*columns)
    while True:
        block = list(islice(rows, chunk))
        if not block:
            return
        f.write((template * len(block)) % tuple(chain.from_iterable(block)))


def _literal(text: str) -> str:
    """Escape a caller-supplied string for embedding in a ``%`` template."""
    return text.replace("%", "%%")


def write_csv(df: pd.DataFrame, path: Union[str, Path], coords: str = "half_open") -> None:
    """Write predictions as CSV matching C++ DelimitedWriter output.

    ``coords`` selects the start/stop convention - ``"half_open"`` (0-based ``[start, stop)``,
    default) or ``"closed"`` (1-based inclusive ``[start+1, stop]``, matching GFF3). The library default is ``half_open``; the ``predict`` CLI and ``dgf_infer`` write
    ``closed`` (``--coords``, default 1-based), so pass ``coords="closed"`` to match their files.
    The file is byte-identical to the C++ writer's.
    """
    _write_delimited(df, path, sep=",", coords=coords)


def write_tsv(df: pd.DataFrame, path: Union[str, Path], coords: str = "half_open") -> None:
    """Write predictions as TSV matching C++ DelimitedWriter output.

    See ``write_csv`` for the ``coords`` argument (library default ``half_open``; the CLI writes ``closed``).
    """
    _write_delimited(df, path, sep="\t", coords=coords)


def _write_delimited(df: pd.DataFrame, path: Union[str, Path], sep: str, coords: str = "half_open") -> None:
    """Write core columns in C++ column order with the given delimiter.

    Delegates to ``DataFrame.to_csv`` - pandas' writer is already a C loop, so the chunked
    ``write_rows`` path would only be slower here.
    """
    df = apply_coord_convention(df, coords)
    cols = [c for c in CORE_COLUMNS if c in df.columns]
    if PARTIAL_COLUMN in df.columns:  # partial-genes run: trailing Prodigal-style partial code (C++ partial column)
        cols.append(PARTIAL_COLUMN)
    if TABLE_COLUMN in df.columns:
        cols.append(TABLE_COLUMN)
    out = df[cols]
    out.to_csv(str(path), sep=sep, index=False, float_format="%.6f")


def write_gff3(df: pd.DataFrame, path: Union[str, Path], source: str = "DeepGeneFinder") -> None:
    """Write predictions in GFF3 format matching C++ GFF3Writer output.

    Coordinates: 1-based inclusive start, end = stop (0-based exclusive -> 1-based inclusive).
    Score field: score * 1000 (GFF convention).
    Phase (column 8): 0 for every call -- a complete call starts at its start codon, and a partial call's open 5'
    end sits on a codon boundary of its reading frame (its length is a multiple of 3).
    Attributes: ID=gene_N;score=<raw_score>;frame=<reading frame>
    Partial-genes runs (a ``partial`` column): partial calls append ``;partial=XY`` (Prodigal convention, forward
    left/right end open) and ``;start_type=Edge`` when the 5' end is open; complete calls get neither.
    A ``transl_table`` column (the CLI's runs) ends the attributes: ``;transl_table=<NCBI genetic code>``.
    """
    score = df["score"].to_numpy(dtype=np.float64)
    template = "%s\t" + _literal(source) + "\tCDS\t%d\t%d\t%.4f\t%s\t0\tID=gene_%d;score=%.6f;frame=%d"
    columns = [
        df["sequence_id"].to_numpy(dtype=object),
        (df["start"].to_numpy() + 1).tolist(),  # 0-based -> 1-based
        df["stop"].to_numpy().tolist(),  # exclusive end == inclusive end in 1-based
        (score * 1000.0).tolist(),
        df["strand"].to_numpy(dtype=object),
        range(1, len(df) + 1),
        score.tolist(),
        df["frame"].to_numpy().tolist(),
    ]
    if PARTIAL_COLUMN in df.columns:
        template += "%s"
        columns.append(gff_partial_attributes(df))
    if TABLE_COLUMN in df.columns:
        template += ";transl_table=%d"
        columns.append(df[TABLE_COLUMN].to_numpy().tolist())
    with open(str(path), "w") as f:
        f.write("##gff-version 3\n")
        write_rows(f, template + "\n", columns)


def open5_mask(df: pd.DataFrame) -> np.ndarray:
    """Rows whose 5' end is open (no start codon): ``partial`` X on ``+`` / Y on ``-`` is ``1``."""
    if PARTIAL_COLUMN not in df.columns:
        return np.zeros(len(df), dtype=bool)
    part = df[PARTIAL_COLUMN].fillna("00").astype(str).to_numpy()
    plus = df["strand"].astype(str).to_numpy() == "+"
    left = np.array([p[:1] == "1" for p in part], dtype=bool)
    right = np.array([p[1:2] == "1" for p in part], dtype=bool)
    return np.where(plus, left, right)


def gff_partial_attributes(df: pd.DataFrame) -> list:
    """Per-row GFF3 attribute suffix: ``""`` for complete calls, ``;partial=XY[;start_type=Edge]`` otherwise."""
    part = df[PARTIAL_COLUMN].fillna("00").astype(str).tolist()
    edge = open5_mask(df).tolist()
    return ["" if p == "00" else (";partial=" + p + (";start_type=Edge" if e else "")) for p, e in zip(part, edge)]


def write_bed(df: pd.DataFrame, path: Union[str, Path], bed_type: int = 6) -> None:
    """Write predictions in BED format matching C++ BEDWriter output.

    Coordinates: 0-based half-open (same as internal representation).
    Score: score * 1000, clamped to [0, 1000].
    """
    starts = df["start"].to_numpy().tolist()
    stops = df["stop"].to_numpy().tolist()
    with open(str(path), "w") as f:
        if bed_type >= 6:
            # chrom, chromStart, chromEnd, name, score, strand - int() truncates toward zero,
            # which is what astype(int64) does, so the clamp matches the C++ writer exactly.
            bed_score = np.clip((df["score"].to_numpy(dtype=np.float64) * 1000).astype(np.int64), 0, 1000)
            columns = [
                df["sequence_id"].to_numpy(dtype=object),
                starts,
                stops,
                range(1, len(df) + 1),
                bed_score.tolist(),
                df["strand"].to_numpy(dtype=object),
            ]
            template = "%s\t%d\t%d\tgene_%d\t%d\t%s"
            if PARTIAL_COLUMN in df.columns:  # partial-genes run: BED6+1, 7th column = partial code
                template += "\t%s"
                columns.append(df[PARTIAL_COLUMN].fillna("00").astype(str).tolist())
            write_rows(f, template + "\n", columns)
        else:
            write_rows(f, "%s\t%d\t%d\n", (df["sequence_id"].to_numpy(dtype=object), starts, stops))
