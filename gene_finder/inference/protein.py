"""CDS translation and protein-FASTA (``.faa``) output for gene predictions.

Turns the unified prediction schema (``sequence_id, start, stop, strand, frame, score, ...`` as
produced by ``to_dataframe()`` / ``load_predictions()``) plus the source nucleotide sequences
into amino-acid sequences and writes them as a ``.faa``.

Coordinates are the internal 0-based half-open ``[start, stop)`` **forward-strand** span and
include the terminal stop codon of every complete call, so the coding sequence is ``seq[start:stop]``
on the ``+`` strand and its reverse complement on ``-``.

Translation follows the NCBI prokaryotic tables the rest of the pipeline supports - 11
(bacterial/archaeal), 4 (TGA = Trp) and 25 (TGA = Gly); they differ from the standard code in
TGA only. As every prokaryotic gene caller does, the initiator codon (ATG/GTG/TTG) is emitted
as ``M``, the terminal stop is dropped, codons containing an ambiguous base become ``X``, and a
trailing partial codon is ignored.

Partial genes (``predict --partial-genes``, ``partial`` column): a 5'-open call begins at the contig edge with
an internal codon, so its first codon is translated as is (no forced ``M``); a 3'-open call runs off the contig
without a stop codon, so its last codon is kept (only a final stop codon is dropped).

Speed: each contig is turned **once** into a codon-index byte string (``25*b1 + 5*b2 + b3`` over
the base codes T,C,A,G,other = 0..4), after which one gene is a strided ``bytes`` slice plus a
256-entry ``bytes.translate`` - two C calls, no per-codon Python, which is what makes the
whole-contig precompute worth its 2 bytes per base.

The C++ engine's ``src/protein.cpp`` mirrors this module codon-for-codon - keep the two in sync
(``gene_finder_cpp/tests/test_cpp_python_comparison.py`` asserts the two write identical files).
"""

import logging
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .output_writers import open5_mask, write_rows
from .parquet_schema import PARTIAL_COLUMN

logger = logging.getLogger(__name__)

__all__ = [
    "SUPPORTED_TABLES",
    "codon_table",
    "contig_labels",
    "extract_cds",
    "translate_cds",
    "translate_predictions",
    "write_faa",
    "write_ffn",
]

# NCBI translation tables supported by the pipeline (see gene_finder.codon_table).
SUPPORTED_TABLES = (11, 4, 15, 25)

# NCBI codon order: base1 slowest, base3 fastest, each cycling T,C,A,G.
_BASES = "TCAG"
_STANDARD_AAS = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"

# The codons that differ from the standard code, per table.
_RECODED = {11: {}, 4: {"TGA": "W"}, 15: {"TAG": "Q"}, 25: {"TGA": "G"}}

# --- base <-> code plane -------------------------------------------------------------------
# Codes are T=0, C=1, A=2, G=3 (the NCBI codon order) and 4 for everything else (N and the
# other ambiguity letters). Codons are packed base-5 as 25*b1 + 5*b2 + b3, so every codon
# holding a 4 lands in a slot no clean codon can reach - the 'X' rule needs no separate mask.
_N_CODE = 4
_MAX_CODON_INDEX = 25 * _N_CODE + 5 * _N_CODE + _N_CODE  # 124, so the pack fits in a uint8

_CODE = np.full(256, _N_CODE, dtype=np.uint8)
for _i, _b in enumerate(_BASES):
    _CODE[ord(_b)] = _i
    _CODE[ord(_b.lower())] = _i
_CODE[ord("U")] = _CODE[ord("T")]
_CODE[ord("u")] = _CODE[ord("T")]

# Complement in code space: T<->A, C<->G, ambiguous stays ambiguous.
_COMP_CODE = np.array([2, 3, 0, 1, _N_CODE], dtype=np.uint8)

# Plain nucleotide complement, for emitting a '-' strand CDS as text (.ffn).
_COMPLEMENT = str.maketrans("ACGTUacgtu", "TGCAAtgcaa")

# Contigs are translated in batches of at most this many bases. Peak extra memory is ~3 bytes
# per base in the batch (codes + the forward and reverse codon-index blobs); a single contig
# larger than this still forms its own batch.
_BATCH_BASES = 16_000_000

_TABLE_CACHE: Dict[int, Dict[str, str]] = {}
_TRANS_CACHE: Dict[int, bytes] = {}


def codon_table(table: int = 11) -> Dict[str, str]:
    """Codon -> amino-acid map for an NCBI prokaryotic translation table (cached).

    The readable reference form of the table; the hot paths use the packed ``bytes.translate``
    table built from the same data by ``_trans_table``.
    """
    table = _check_table(table)
    cached = _TABLE_CACHE.get(table)
    if cached is None:
        codons = (b1 + b2 + b3 for b1 in _BASES for b2 in _BASES for b3 in _BASES)
        cached = dict(zip(codons, _STANDARD_AAS))
        cached.update(_RECODED[table])
        _TABLE_CACHE[table] = cached
    return cached


def _check_table(table: int) -> int:
    table = int(table)
    if table not in _RECODED:
        raise ValueError(f"Unsupported translation table {table!r}; expected one of {SUPPORTED_TABLES}")
    return table


def _trans_table(table: int) -> bytes:
    """256-byte ``bytes.translate`` table: packed codon index -> amino acid, cached.

    Indices are the base-5 pack above; every slot a clean codon cannot reach (any base 4, and
    the unused 125..255 tail) maps to ``X``, so ambiguity handling costs nothing at run time.
    """
    table = _check_table(table)
    cached = _TRANS_CACHE.get(table)
    if cached is None:
        aa_of = codon_table(table)
        buf = bytearray(b"X" * 256)
        for i, b1 in enumerate(_BASES):
            for j, b2 in enumerate(_BASES):
                for k, b3 in enumerate(_BASES):
                    buf[25 * i + 5 * j + k] = ord(aa_of[b1 + b2 + b3])
        cached = bytes(buf)
        _TRANS_CACHE[table] = cached
    return cached


def _codes(seq: str) -> np.ndarray:
    """Nucleotide string -> base-code array (uint8)."""
    return _CODE[np.frombuffer(seq.encode("ascii", "replace"), dtype=np.uint8)]


def _codon_index(codes: np.ndarray) -> bytes:
    """Base codes -> packed codon index at every offset, as bytes.

    ``out[i]`` is the codon starting at position ``i``; the final two positions can never be a
    codon start of an in-range ORF and are filled with the all-ambiguous slot. Values stay
    within ``_MAX_CODON_INDEX`` (124), so the uint8 arithmetic below cannot overflow.
    """
    n = len(codes)
    out = np.full(n, _MAX_CODON_INDEX, dtype=np.uint8)
    if n >= 3:
        out[: n - 2] = codes[:-2] * 25 + codes[1:-1] * 5 + codes[2:]
    return out.tobytes()


_STOP_BYTE = 0x2A  # '*'
_MET = "M"


def _translate_indexed(blob: bytes, start: int, n_codons: int, trans: bytes, force_met_start: bool = True) -> str:
    """Translate ``n_codons`` codons starting at ``start`` of a ``_codon_index`` blob.

    The gene is two C-level calls: a strided ``bytes`` slice picking one byte per codon, then
    ``translate`` mapping each to its amino acid. The terminal stop and the ``M`` initiator are
    folded into the slice bounds rather than trimmed afterwards (two fewer slice objects per gene).
    """
    if n_codons <= 0:
        return ""
    # Drop the terminal stop by shortening the slice (internal stops stay, see translate_cds).
    last_is_stop = trans[blob[start + 3 * (n_codons - 1)]] == _STOP_BYTE
    end = start + 3 * (n_codons - 1 if last_is_stop else n_codons)
    if not force_met_start:
        return blob[start:end:3].translate(trans).decode("ascii") if end > start else ""
    # The initiator codon is emitted as M, so it never needs translating.
    if end <= start:
        return ""
    if end <= start + 3:
        return _MET
    return _MET + blob[start + 3 : end : 3].translate(trans).decode("ascii")


def translate_cds(cds: str, table: int = 11, force_met_start: bool = True) -> str:
    """Translate a coding sequence (start codon first, stop codon last) to amino acids.

    ``cds`` must already be in biological orientation. The terminal stop codon is dropped;
    internal stops (possible only when the table is mis-detected) are kept as ``*`` so the
    problem is visible downstream. Codons with a non-ACGT base translate to ``X``; a trailing
    1-2 nt remainder is ignored. ``force_met_start`` emits the initiator codon as ``M``
    (GTG/TTG starts included), matching Prodigal and the NCBI convention.
    """
    trans = _trans_table(table)
    return _translate_indexed(_codon_index(_codes(cds)), 0, len(cds) // 3, trans, force_met_start)


def _rows_and_contigs(df: pd.DataFrame, sequences) -> tuple:
    """``(key per row, {key: dna})`` for looking up each row's contig: by ``sequence_id``."""
    return df["sequence_id"].astype(str).to_numpy(), _sequence_map(sequences)


def _sequence_map(sequences) -> Dict[str, str]:
    """Normalize the ``sequences`` argument to a ``{record_name: dna}`` dict."""
    if isinstance(sequences, (str, Path)):
        from .fasta_io import load_sequences_from_fasta

        seqs, names = load_sequences_from_fasta(str(sequences))
        return dict(zip(names, seqs))
    if isinstance(sequences, Mapping):
        return dict(sequences)
    if isinstance(sequences, (list, tuple)) and all(isinstance(x, (list, tuple)) for x in sequences[:1]):
        return dict(sequences)  # [(name, dna), ...] in file order; a repeated name keeps the last record
    raise TypeError(f"sequences must be a path or a {{name: dna}} mapping, got {type(sequences).__name__}")


def translate_predictions(
    df: pd.DataFrame,
    sequences: Union[str, Path, Mapping[str, str]],
    genetic_code: int = 11,
) -> List[str]:
    """Translate every row of a predictions DataFrame; returns one protein per row.

    ``sequences`` is the source FASTA (path) or a ``{sequence_id: dna}`` mapping. Rows whose
    ``sequence_id`` is absent from ``sequences`` - or that fall outside the contig - yield an
    empty string rather than raising, so a partial contig set still produces the rest.

    Contigs are processed in length-bounded batches (``_BATCH_BASES``), concatenated so the
    encode + codon-index passes run once per **batch** rather than once per contig: on a
    fragmented assembly a short contig costs far more in numpy call overhead than in actual
    work. A reverse-strand gene is read out of the batch's reverse complement, which mirrors
    each contig's slot within the batch, so it needs no per-contig pass either.
    """
    trans = _trans_table(genetic_code)
    n_rows = len(df)
    out: List[str] = [""] * n_rows
    if n_rows == 0:
        return out

    seq_ids, seq_map = _rows_and_contigs(df, sequences)
    starts = df["start"].to_numpy(dtype=np.int64)
    stops = df["stop"].to_numpy(dtype=np.int64)
    is_fwd = df["strand"].astype(str).to_numpy() == "+"
    # Partial-genes runs: a 5'-open call starts at the contig edge with an internal codon -> no forced Met.
    force_met = ~open5_mask(df)

    missing: set = set()
    # Group rows by contig without pandas' groupby machinery (this runs per genome, and a
    # fragmented assembly can have 100k+ contigs).
    order = np.argsort(seq_ids, kind="stable")
    sorted_ids = seq_ids[order]
    edges = np.flatnonzero(np.concatenate(([True], sorted_ids[1:] != sorted_ids[:-1], [True])))

    # Collect (contig sequence, its rows) then flush in length-bounded batches.
    batch_seqs: List[str] = []
    batch_rows: List[np.ndarray] = []
    batch_offsets: List[int] = []
    batch_bp = 0

    def flush() -> None:
        nonlocal batch_seqs, batch_rows, batch_offsets, batch_bp
        if not batch_seqs:
            return
        codes = _codes("".join(batch_seqs))
        total = len(codes)
        rows = np.concatenate(batch_rows)
        # Contig-local coordinates -> offsets into the concatenated batch, clipped to the contig.
        lengths = np.array([len(s) for s in batch_seqs], dtype=np.int64)
        per_row = np.repeat(np.arange(len(batch_seqs)), [len(r) for r in batch_rows])
        base = np.array(batch_offsets, dtype=np.int64)[per_row]
        limit = lengths[per_row]
        lo = np.clip(starts[rows], 0, limit) + base
        hi = np.clip(stops[rows], 0, limit) + base
        n_codons = (hi - lo) // 3

        fwd = is_fwd[rows]
        for want_fwd in (True, False):
            keep = np.flatnonzero(fwd == want_fwd)
            if not len(keep):
                continue
            if want_fwd:
                blob = _codon_index(codes)
                offs = lo[keep]
            else:
                # Reversing the whole batch mirrors every contig's slot within it, so contig i's
                # reverse complement sits at [total - end_i, total - start_i) - one pass for all.
                blob = _codon_index(_COMP_CODE[codes[::-1]])
                offs = total - hi[keep]
            for row, off, n in zip(rows[keep].tolist(), offs.tolist(), n_codons[keep].tolist()):
                out[row] = _translate_indexed(blob, off, n, trans, bool(force_met[row]))
            del blob
        batch_seqs, batch_rows, batch_offsets, batch_bp = [], [], [], 0

    for lo_e, hi_e in zip(edges[:-1], edges[1:]):
        contig = seq_map.get(sorted_ids[lo_e])
        if contig is None:
            missing.add(sorted_ids[lo_e])
            continue
        if batch_bp and batch_bp + len(contig) > _BATCH_BASES:
            flush()
        batch_offsets.append(batch_bp)
        batch_seqs.append(contig)
        batch_rows.append(order[lo_e:hi_e])
        batch_bp += len(contig)
    flush()

    if missing:
        logger.warning(
            "Protein translation: %d sequence id(s) not found in the source FASTA (e.g. %s); "
            "those predictions were skipped.",
            len(missing),
            ", ".join(sorted(missing)[:3]),
        )
    return out


def extract_cds(
    df: pd.DataFrame,
    sequences: Union[str, Path, Mapping[str, str]],
) -> List[str]:
    """Nucleotide coding sequence per predicted gene (aligned with ``df``).

    The span ``[start, stop)`` including the terminal stop codon, reverse-complemented on the
    ``-`` strand. Case is preserved from the input so the record is a lossless copy of the
    genome's bases (soft-masking included). Rows whose contig is unknown yield ``""``.
    """
    seq_ids, seq_map = _rows_and_contigs(df, sequences)
    out: List[str] = []
    missing: set = set()
    for seq_id, start, stop, strand in zip(
        seq_ids,
        df["start"].astype(int),
        df["stop"].astype(int),
        df["strand"].astype(str),
    ):
        contig = seq_map.get(seq_id)
        if contig is None:
            missing.add(seq_id)
            out.append("")
            continue
        cds = contig[max(0, start) : stop]
        out.append(cds if strand == "+" else cds.translate(_COMPLEMENT)[::-1])
    if missing:
        logger.warning(
            "CDS extraction: %d sequence id(s) not found in the source FASTA (e.g. %s); "
            "those predictions were skipped.",
            len(missing),
            ", ".join(sorted(missing)[:3]),
        )
    return out


def contig_labels(names: Sequence[str], stems: Optional[Sequence[str]] = None) -> tuple:
    """The contig part of each FASTA record's per-gene id, unique across the records; ``(labels, n_renamed)``.

    ``names`` are the FASTA record names in input order (every record of every input, with or
    without calls); ``stems`` (one per record, same order) are the input-file stems of a pooled
    multi-file run, or None for a single input. A label is ``{name}``, or ``{stem}|{name}`` when
    pooled; a label already taken by an earlier record becomes ``{label}#{k}`` with ``k`` the
    occurrence index of that label (2nd occurrence ``#1``, 3rd ``#2``; a ``k`` whose result is itself
    taken is skipped), so the first occurrence keeps the plain name. ``n_renamed`` counts the
    records that got a ``#k``. Mirrored by C++ ``dgf::contig_labels`` (src/protein.cpp).
    """
    labels: List[str] = []
    used: set = set()
    next_k: Dict[str, int] = {}
    renamed = 0
    for i, name in enumerate(names):
        base = str(name) if stems is None else f"{stems[i]}|{name}"
        label = base
        if label in used:
            k = next_k.get(base, 1)
            while f"{base}#{k}" in used:
                k += 1
            label = f"{base}#{k}"
            next_k[base] = k + 1
            renamed += 1
        used.add(label)
        labels.append(label)
    return labels, renamed


def warn_renamed(n_renamed: int, where: str = "") -> None:
    """The one warning both backends print when duplicate contig names were disambiguated."""
    if n_renamed:
        logger.warning(
            "%d FASTA record(s)%s repeat an earlier contig name; their per-gene FASTA ids are "
            "disambiguated as {contig}#{k}_{rank} (k = occurrence index of the name).",
            n_renamed,
            f" in {where}" if where else "",
        )


def contig_ranks(df: pd.DataFrame, labels: Optional[Sequence[str]] = None) -> np.ndarray:
    """1-based index of each gene **within its contig, ordered by position** (not row order).

    This is the ``N`` in a ``{contig}_N`` record id. Ranking by ``(start, stop, strand)`` rather
    than by row order makes the id depend only on the gene's coordinates, so it is stable across
    runs even though the prediction vector's order is not, and it matches the genomic numbering
    Prodigal's ``.faa``/``.ffn`` ids use. ``labels`` (per row, see :func:`contig_labels`) names
    the FASTA record a row belongs to; genes are ranked per label - i.e. per (input file,
    record) - instead of per ``sequence_id``, which repeats when contig names do.
    """
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    seq_ids = (df["sequence_id"] if labels is None else pd.Series(list(labels), dtype=object)).astype(str).to_numpy()
    order = np.lexsort(
        (
            df["strand"].astype(str).to_numpy(),
            df["stop"].to_numpy(dtype=np.int64),
            df["start"].to_numpy(dtype=np.int64),
            seq_ids,
        )
    )
    sorted_ids = seq_ids[order]
    positions = np.arange(n, dtype=np.int64)
    first_of_group = np.concatenate(([True], sorted_ids[1:] != sorted_ids[:-1]))
    group_start = np.maximum.accumulate(np.where(first_of_group, positions, 0))
    ranks = np.empty(n, dtype=np.int64)
    ranks[order] = positions - group_start + 1
    return ranks


def _wrap(seq: str, width: int) -> str:
    """Break a sequence into ``width``-character lines (single line when it already fits)."""
    if width <= 0 or len(seq) <= width:
        return seq
    return "\n".join([seq[i : i + width] for i in range(0, len(seq), width)])


def _write_fasta(
    df: pd.DataFrame,
    path: Union[str, Path],
    bodies: Sequence[str],
    tail_template: str,
    tail_columns: Sequence[Sequence],
    line_width: int,
    id_prefix: str,
    source: str,
    labels: Optional[Sequence[str]] = None,
) -> int:
    """Write per-gene FASTA records; returns how many were written.

    Record id is ``{sequence_id}_{contig_rank}`` - contig-qualified so ids stay unique when
    ``.faa`` files from separate runs are pooled (for a BLAST/DIAMOND database or a pangenome)
    and so the contig survives the first-whitespace truncation every aligner applies to headers.
    ``labels`` (one per row, from :func:`contig_labels`) replaces ``sequence_id`` as the contig part: ``{contig}#{k}`` for a repeated contig name, ``{stem}|{contig}`` in a pooled
    multi-file output; genes are then ranked per label.
    The description carries ``gene_id={id_prefix}_{row}``, the same 1-based counter
    ``write_gff3``/``write_bed`` use, so the FASTA still joins its GFF3 on that key.
    Rows with an empty body (unknown contig, sub-codon span) are skipped.

    ``tail_template`` is the format-specific tail of the header (e.g. ``" aa_len=%d table=%d"``)
    and ``tail_columns`` supplies its arguments; folding it into the one row template keeps a
    record a single C-level format instead of building a string per row.

    Every record closes with ``source=<source>``, the same caller name GFF3 puts in its source
    column, so a FASTA that has been split from its siblings still says what produced it.
    """
    keep = [i for i, body in enumerate(bodies) if body]
    if not keep:
        open(str(path), "w").close()
        return 0
    take = np.asarray(keep, dtype=np.int64)
    if labels is not None and len(labels) != len(df):
        raise ValueError(f"labels has {len(labels)} entries but df has {len(df)} rows.")
    ranks = contig_ranks(df, labels)
    contig = df["sequence_id"].to_numpy(dtype=object) if labels is None else np.asarray(list(labels), dtype=object)
    template = (
        ">%s_%d gene_id="
        + id_prefix.replace("%", "%%")
        + "_%d start=%d stop=%d strand=%s frame=%d score=%.6f"
        + ("%s" if PARTIAL_COLUMN in df.columns else "")
        + tail_template
        + " source="
        + source.replace("%", "%%")
        + "\n%s\n"
    )
    with open(str(path), "w") as f:
        write_rows(
            f,
            template,
            (
                contig[take],
                ranks[take].tolist(),
                (take + 1).tolist(),
                (df["start"].to_numpy()[take] + 1).tolist(),
                df["stop"].to_numpy()[take].tolist(),
                df["strand"].to_numpy(dtype=object)[take],
                df["frame"].to_numpy()[take].tolist(),
                df["score"].to_numpy(dtype=np.float64)[take].tolist(),
                *([_partial_header(df, take)] if PARTIAL_COLUMN in df.columns else []),
                *([col[i] for i in keep] for col in tail_columns),
                [_wrap(bodies[i], line_width) for i in keep],
            ),
        )
    return len(keep)


def _partial_header(df: pd.DataFrame, take: np.ndarray) -> List[str]:
    """`` partial=XY`` for partial calls, ``""`` for complete ones (the C++ PerGeneFastaWriter header)."""
    part = df[PARTIAL_COLUMN].fillna("00").astype(str).to_numpy()[take]
    return ["" if p == "00" else " partial=" + p for p in part.tolist()]


def write_faa(
    df: pd.DataFrame,
    path: Union[str, Path],
    sequences: Optional[Union[str, Path, Mapping[str, str]]] = None,
    genetic_code: int = 11,
    line_width: int = 60,
    id_prefix: str = "gene",
    proteins: Optional[Sequence[str]] = None,
    tables: Optional[Sequence[int]] = None,
    source: str = "DeepGeneFinder",
    labels: Optional[Sequence[str]] = None,
) -> int:
    """Write predicted proteins as a FASTA (``.faa``); returns the number of records written.

    Provide the amino-acid sequences one of three ways, checked in order: an explicit
    ``proteins`` list aligned with ``df``, a ``protein`` column on ``df``, or ``sequences``
    (source FASTA path or ``{sequence_id: dna}`` mapping) to translate on the spot.

    Records look like::

        >NZ_CP019573.1_1 gene_id=gene_1 start=155 stop=1332 strand=+ frame=0 score=0.802560 aa_len=392 table=11 source=DeepGeneFinder

    See :func:`_write_fasta` for the id scheme and :func:`write_ffn` for the nucleotide
    counterpart. Coordinates are 1-based inclusive (GFF3 convention). ``tables`` overrides
    ``genetic_code`` in the header per row - for a multi-genome run where auto-detection picked
    a different table per input file. ``labels`` (per row) overrides the contig part of the id
    (see :func:`_write_fasta`).
    """
    if len(df) == 0:
        open(str(path), "w").close()
        return 0
    if proteins is None:
        if "protein" in df.columns:
            proteins = df["protein"].fillna("").astype(str).tolist()
        elif sequences is not None:
            proteins = translate_predictions(df, sequences, genetic_code)
        else:
            raise ValueError("write_faa needs `proteins`, a 'protein' column on df, or `sequences` to translate.")
    if len(proteins) != len(df):
        raise ValueError(f"proteins has {len(proteins)} entries but df has {len(df)} rows.")
    if tables is None and "table" in df.columns:
        tables = df["table"].astype(int).tolist()
    if tables is None:
        tables = [int(genetic_code)] * len(df)
    elif len(tables) != len(df):
        raise ValueError(f"tables has {len(tables)} entries but df has {len(df)} rows.")

    written = _write_fasta(
        df,
        path,
        proteins,
        " aa_len=%d table=%d",
        ([len(aa) for aa in proteins], tables),
        line_width,
        id_prefix,
        source,
        labels,
    )
    skipped = len(df) - written
    if skipped:
        logger.warning("write_faa: skipped %d of %d prediction(s) with no translatable CDS.", skipped, len(df))
    return written


def write_ffn(
    df: pd.DataFrame,
    path: Union[str, Path],
    sequences: Optional[Union[str, Path, Mapping[str, str]]] = None,
    line_width: int = 60,
    id_prefix: str = "gene",
    cds: Optional[Sequence[str]] = None,
    source: str = "DeepGeneFinder",
    labels: Optional[Sequence[str]] = None,
) -> int:
    """Write predicted CDSs as a nucleotide FASTA (``.ffn``); returns the records written.

    The nucleotide counterpart of :func:`write_faa` - same ids, same description fields, so the
    two files (and the GFF3) line up record for record. Sequences come from an explicit ``cds``
    list, a ``cds`` column on ``df``, or ``sequences`` to slice on the spot. Each record is the
    ``[start, stop)`` span **including the terminal stop codon**, reverse-complemented on ``-``.
    """
    if len(df) == 0:
        open(str(path), "w").close()
        return 0
    if cds is None:
        if "cds" in df.columns:
            cds = df["cds"].fillna("").astype(str).tolist()
        elif sequences is not None:
            cds = extract_cds(df, sequences)
        else:
            raise ValueError("write_ffn needs `cds`, a 'cds' column on df, or `sequences` to slice.")
    if len(cds) != len(df):
        raise ValueError(f"cds has {len(cds)} entries but df has {len(df)} rows.")

    written = _write_fasta(
        df, path, cds, " length=%d", ([len(nt) for nt in cds],), line_width, id_prefix, source, labels
    )
    skipped = len(df) - written
    if skipped:
        logger.warning("write_ffn: skipped %d of %d prediction(s) with no CDS.", skipped, len(df))
    return written
