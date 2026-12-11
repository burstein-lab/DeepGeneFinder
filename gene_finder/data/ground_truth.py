"""Shared ground truth loading utilities.

Supports NCBI tab-separated and GFF/GFF3 formats with auto-detection.
Includes folder-based discovery of matched FASTA + annotation file pairs.
"""

__all__ = [
    "auto_detect_gt_format",
    "discover_ground_truth_folder",
    "gff_for",
    "gff_or_warn",
    "ground_truth_for_record",
    "load_ground_truth_by_seqid",
    "load_ground_truth_gff",
    "load_ground_truth_ncbi",
    "iter_gff_cds",
    "read_gff_cds",
    "read_gff_genes",
]

import logging
import os
from pathlib import Path
from typing import Collection, Dict, Optional, Set, Tuple

import pandas as pd

from gene_finder.preprocess.fasta import GENOME_FASTA_EXTS

logger = logging.getLogger(__name__)

# File extensions recognised by discover_ground_truth_folder (each also with a ``.gz`` suffix)
_FASTA_EXTS = set(GENOME_FASTA_EXTS)
_GT_EXTS = {".txt", ".gff", ".gff3", ".tsv"}


def _split_ext(name: str) -> Tuple[str, str]:
    """``(stem, ext)`` of a file name, where ``ext`` is the lower-cased last extension with a trailing ``.gz``
    looked through: ``g.fasta.gz`` -> ``("g", ".fasta")``, ``g.gff`` -> ``("g", ".gff")``."""
    base = name[:-3] if name.lower().endswith(".gz") else name
    stem, ext = os.path.splitext(base)
    return stem, ext.lower()


def gff_for(fasta_path: str) -> str:
    """The ground-truth GFF next to a genome FASTA: ``<dir>/<stem>.gff`` for ``<dir>/<stem>.<ext>[.gz]``.

    The one FASTA -> GFF mapping of every benchmark / tuning / cache builder. Only the file's own extension is
    replaced (``os.path.splitext``), never a ``.fasta`` inside a directory name, and ``.fasta`` / ``.fna`` /
    ``.fa`` (gzipped or not) map alike. When ``<stem>.gff`` does not exist but ``<stem>.gff.gz`` does, the
    gzipped file is returned (``read_gff_genes`` reads both). The returned path may not exist: callers skip the
    genome with a warning (:func:`gff_or_warn`)."""
    d, name = os.path.split(str(fasta_path))
    stem, _ = _split_ext(name)
    gff = os.path.join(d, stem + ".gff")
    if not os.path.exists(gff) and os.path.exists(gff + ".gz"):
        return gff + ".gz"
    return gff


def gff_or_warn(fasta_path: str, log: Optional[logging.Logger] = None) -> Optional[str]:
    """:func:`gff_for` when that file exists, else ``None`` after a warning naming the skipped genome."""
    gff = gff_for(fasta_path)
    if os.path.exists(gff):
        return gff
    (log or logger).warning("skipping %s: no ground-truth annotation (%s not found)", fasta_path, gff)
    return None


def load_ground_truth_ncbi(gt_path: str) -> Set[Tuple[int, int, int]]:
    """Load NCBI gene table format (tab-separated with Left-End-Position, Right-End-Position).

    Returns set of (start, stop, strand) tuples in 0-indexed half-open coordinates.
    Strand is 1 (forward), -1 (reverse), or 0 (unknown - no strand column found).
    """
    df = pd.read_csv(gt_path, delimiter="\t")

    start_col = None
    stop_col = None
    strand_col = None

    # Each column gets at most one role and the first match wins. Substring tests alone let "Left-End-Position"
    # (contains "end") claim the stop role, so the result depended on column order.
    for col in df.columns:
        col_lower = col.lower().replace("-", "_").replace(" ", "_")
        if "left" in col_lower or ("start" in col_lower and "right" not in col_lower):
            if start_col is None:
                start_col = col
        elif "right" in col_lower or "end" in col_lower or "stop" in col_lower:
            if stop_col is None:
                stop_col = col
        elif "strand" in col_lower or "direction" in col_lower:
            if strand_col is None:
                strand_col = col

    if start_col is None or stop_col is None:
        raise ValueError(f"Could not find start/stop columns in {gt_path}. Columns: {df.columns.tolist()}")

    genes: Set[Tuple[int, int, int]] = set()
    for _, row in df.iterrows():
        start_val = row[start_col]
        stop_val = row[stop_col]
        if pd.isna(start_val) or pd.isna(stop_val):
            continue
        start = int(start_val) - 1  # Convert from 1-indexed to 0-indexed
        stop = int(stop_val)
        strand = 0  # unknown: no strand column or an unrecognised value (kept as 0; nothing infers it later)
        if strand_col is not None and not pd.isna(row[strand_col]):
            sv = str(row[strand_col]).strip()
            if sv in ("+", "forward", "1"):
                strand = 1
            elif sv in ("-", "reverse", "complement", "-1"):
                strand = -1
        if start >= 0 and stop > start:
            genes.add((start, stop, strand))

    if not genes:
        logger.warning(f"No gene entries found in NCBI gene table: {gt_path}")
    return genes


def load_ground_truth_gff(gt_path: str) -> Set[Tuple[int, int, int]]:
    """Load GFF/GFF3 format ground truth.

    Returns set of (start, stop, strand) tuples in 0-indexed half-open coordinates.
    Strand is 1 (forward) or -1 (reverse).
    """
    genes: Set[Tuple[int, int, int]] = set().union(*read_gff_genes(gt_path).values())
    if not genes:
        logger.warning(f"No CDS entries found in GFF file: {gt_path}")
    return genes


def _gff_attrs(field: str) -> Dict[str, str]:
    out = {}
    for kv in field.split(";"):
        k, sep, v = kv.partition("=")
        if sep:
            out[k.strip()] = v.strip()
    return out


def read_gff_genes(
    path: str, feature: str = "CDS", exclude_pseudo: bool = False, merge_segments: bool = False
) -> Dict[str, set]:
    """Ground truth ``{contig: set((start0, stop, strand))}`` from a RefSeq-style GFF (``feature`` lines; plain or
    ``.gz``; 1-based closed GFF coordinates -> 0-based half-open). The one GFF CDS parser:
    :func:`load_ground_truth_gff` (pooled) and :func:`load_ground_truth_by_seqid` (GFF input, + the empty-file
    warning) use it.

    By default every ``feature`` line is a gene (the benchmark protocol): ``pseudo=true`` CDS and each segment of a
    multi-segment CDS (ribosomal slippage, joins: one ID on several lines) count as genes, although most can never
    be an exact-match ORF (they cap every tool's recall equally). Opt-in, for analysis only (changes F1):
    ``exclude_pseudo`` drops ``pseudo=true`` lines; ``merge_segments`` replaces the segments sharing an ``ID`` (same
    seqid and strand) by their joint span."""
    import gzip

    genes: Dict[str, set] = {}
    segments: Dict[Tuple[str, str, int], list] = {}
    with gzip.open(path, "rt") if str(path).endswith(".gz") else open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) >= 7 and f[2] == feature:
                rec = (int(f[3]) - 1, int(f[4]), -1 if f[6] == "-" else 1)
                if exclude_pseudo or merge_segments:
                    attrs = _gff_attrs(f[8]) if len(f) >= 9 else {}
                    if exclude_pseudo and attrs.get("pseudo", "").lower() == "true":
                        continue
                    if merge_segments and attrs.get("ID"):
                        segments.setdefault((f[0], attrs["ID"], rec[2]), []).append(rec)
                        continue
                genes.setdefault(f[0], set()).add(rec)
    for (sid, _id, strand), segs in segments.items():
        genes.setdefault(sid, set()).add((min(s[0] for s in segs), max(s[1] for s in segs), strand))
    return genes


def iter_gff_cds(path: str):
    """The tab-split fields of every ``CDS`` line of a GFF/GFF3 (plain or ``.gz``; comments and other feature
    types skipped, at least 7 columns). The one GFF *call* reader's line filter (:func:`read_gff_cds`): ``gene``
    lines are never read, so a third-party gene + CDS GFF (NCBI, Bakta) gives each call once, with the CDS line's
    attributes (its ``partial=``)."""
    import gzip

    with gzip.open(path, "rt") if str(path).endswith(".gz") else open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) >= 7 and f[2] == "CDS":
                yield f


def read_gff_cds(path: str, keep: Optional[Collection[str]] = None, with_partial: bool = False) -> list:
    """Calls (``CDS`` lines) of a gene-finder GFF3 - ``dgf_infer`` / ``predict`` output or a third-party GFF - as
    a list in file order of ``(seqid, start0, stop, strand)`` (0-based half-open, strand +1/-1), or
    ``(seqid, start0, stop, strand, partial)`` with ``with_partial`` (the ``partial=XY`` attribute, None when
    absent = complete). ``keep``: only these seqids. Plain or ``.gz``."""
    out = []
    for f in iter_gff_cds(path):
        if keep is not None and f[0] not in keep:
            continue
        rec = (f[0], int(f[3]) - 1, int(f[4]), -1 if f[6] == "-" else 1)
        if with_partial:
            rec += ((_gff_attrs(f[8]).get("partial") if len(f) >= 9 else None),)
        out.append(rec)
    return out


def auto_detect_gt_format(gt_path: str) -> str:
    """Auto-detect ground truth file format by peeking at content.

    Reads the first 20 non-empty, non-comment lines and applies heuristics:
    - GFF: line has 9+ tab-separated columns and column 3 is 'cds' or 'gene'
    - NCBI: header row contains 'left' or 'right' or 'start'/'end' keywords

    Returns:
        ``"gff"`` or ``"ncbi"``.

    Raises:
        ValueError: if format cannot be determined.
    """
    from gene_finder.preprocess.fasta import _open_text

    lines = []
    with _open_text(gt_path) as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            # GFF comment lines start with '#', but we still peek at non-comment lines
            if line.startswith("#"):
                continue
            lines.append(line)
            if len(lines) >= 20:
                break

    if not lines:
        raise ValueError(f"Ground truth file is empty or contains only comments: {gt_path}")

    # Check for GFF: any data line with 9+ tab columns and col[2] in {cds, gene}
    for line in lines:
        parts = line.split("\t")
        if len(parts) >= 9 and parts[2].lower() in ("cds", "gene"):
            return "gff"

    # Check for NCBI: first data line (header) has keywords indicating tabular gene table
    header = lines[0].lower().replace("-", "_").replace(" ", "_")
    if any(kw in header for kw in ("left", "right", "start", "end", "stop")):
        return "ncbi"

    raise ValueError(
        f"Cannot auto-detect ground truth format for {gt_path}. "
        f"First line: {lines[0][:120]!r}. "
        "Supported formats: NCBI tab-separated (header with Left-End/Right-End columns), GFF/GFF3."
    )


def load_ground_truth_by_seqid(
    gt_path: str, gt_format: str = "auto", exclude_pseudo: bool = False, merge_segments: bool = False
) -> Dict[Optional[str], Set[Tuple[int, int, int]]]:
    """Ground truth genes grouped by sequence id: ``{seqid: {(start, stop, strand), ...}}``.

    GFF rows are keyed by their seqid (column 1), so each FASTA record of a multi-contig file gets only its
    own genes. NCBI gene tables carry no seqid: everything is keyed ``None`` (one sequence assumed).
    Use :func:`ground_truth_for_record` to pick a record's set. ``exclude_pseudo`` / ``merge_segments``: GFF only,
    see :func:`read_gff_genes` (off by default).
    """
    if gt_format == "auto":
        gt_format = auto_detect_gt_format(gt_path)
    if gt_format == "ncbi":
        return {None: load_ground_truth_ncbi(gt_path)}
    if gt_format not in ("gff", "gff3"):
        raise ValueError(f"Unknown ground truth format: {gt_format!r}. Supported: ncbi, gff, auto.")
    by_seq: Dict[Optional[str], Set[Tuple[int, int, int]]] = dict(
        read_gff_genes(gt_path, exclude_pseudo=exclude_pseudo, merge_segments=merge_segments)
    )
    if not by_seq:
        logger.warning(f"No CDS entries found in GFF file: {gt_path}")
    return by_seq


def ground_truth_for_record(
    by_seq: Dict[Optional[str], Set[Tuple[int, int, int]]],
    record_id: str,
    fasta_ids: Collection[str],
) -> Set:
    """The genes of one FASTA record from :func:`load_ground_truth_by_seqid`'s mapping.

    The record's own seqid (exact, or its first whitespace token) always wins. An NCBI table (keyed ``None``,
    no seqid) applies to every record. A GFF naming a single sequence that matches no record id is applied to the
    record only in the single-contig case (``fasta_ids``, the ids of every record in the FASTA, has exactly one
    entry), where FASTA and annotation ids may be spelled differently; a chromosome-only GFF does not hand its genes
    to the plasmid records. Otherwise a record the annotation does not mention has no genes.
    """
    for key in (record_id, (record_id.split() or [record_id])[0]):
        if key in by_seq:
            return by_seq[key]
    if len(by_seq) == 1:
        (only_key,) = by_seq
        if only_key is None or len(list(fasta_ids)) == 1:
            return by_seq[only_key]
    return set()


def discover_ground_truth_folder(folder: str) -> Dict[str, str]:
    """Scan a folder for matched FASTA + annotation file pairs.

    Files are matched by shared filename stem:
        ``genome_x.fasta`` + ``genome_x.txt`` (or ``.gff``, ``.gff3``, ``.tsv``); either file may be gzipped
        (``genome_x.fna.gz`` + ``genome_x.gff.gz``).

    Args:
        folder: Path to directory containing matched file pairs.

    Returns:
        Dict mapping FASTA stem to ground truth file path.
        Example: ``{"ecoli": "/data/ground_truth/ecoli.gff"}``

    Raises:
        FileNotFoundError: if folder does not exist.
        ValueError: if no matched pairs are found.
    """
    folder_path = Path(folder)
    if not folder_path.is_dir():
        raise FileNotFoundError(f"Ground truth folder not found: {folder}")

    # Index all files by stem and extension category
    fasta_stems: Dict[str, Path] = {}
    gt_stems: Dict[str, Path] = {}

    for entry in folder_path.iterdir():
        if not entry.is_file():
            continue
        stem, ext = _split_ext(entry.name)
        if ext in _FASTA_EXTS:
            fasta_stems[stem] = entry
        elif ext in _GT_EXTS:
            gt_stems[stem] = entry

    # Match by shared stem
    matched: Dict[str, str] = {}
    for stem in sorted(fasta_stems.keys()):
        if stem in gt_stems:
            matched[stem] = str(gt_stems[stem])

    if not matched:
        raise ValueError(
            f"No matched FASTA + annotation file pairs found in {folder}. "
            f"Found {len(fasta_stems)} FASTA files and {len(gt_stems)} annotation files. "
            f"Files must share the same stem (e.g. ecoli.fasta + ecoli.gff)."
        )

    logger.info("Discovered %d matched FASTA/annotation pairs in %s", len(matched), folder)
    return matched
