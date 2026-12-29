"""Plain FASTA reading and the string reverse complement shared across the package (stdlib only).

* :func:`iter_fasta` / :func:`read_fasta`: records keyed by the first header token, sequence lines stripped,
  ``.gz`` read transparently. ``read_fasta`` upper-cases by default (the benchmarks, the training-cache builder and
  the re-ranker tuning read genomes this way); ``upper=False`` keeps the bytes as they are.
* :func:`revcomp`: A<->T, C<->G in either case, every other character (N, IUPAC codes, gaps) unchanged, length
  preserved.

* :func:`iter_fasta_records`: ``predict``'s parse (``inference.fasta_io``), Biopython's ``"fasta"`` format rules without
  Biopython: the first line must be a header, spaces / tabs / CR inside sequence lines are dropped, a non-ASCII
  sequence is an error.

The k=1 token path has its own bioenc reverse complement (``preprocess.sequence_encoder.reverse_complement``, which
upper-cases and maps non-ACGT to N); :func:`revcomp` does not replace it.
"""

from __future__ import annotations

import glob
import gzip
import os
from collections.abc import Iterable, Iterator

_COMPLEMENT = str.maketrans("ACGTacgt", "TGCAtgca")

# FASTA file extensions. GENOME_FASTA_EXTS: the genome files of ``taxonomy``, ``discover_ground_truth_folder`` and
# the ``tune-partial`` training list; FASTA_EXTS: what ``predict`` accepts, each also gzipped (:func:`with_gz`).
# Each caller keeps its own set: unifying them would change which files a directory run picks up.
GENOME_FASTA_EXTS = (".fasta", ".fa", ".fna")
FASTA_EXTS = GENOME_FASTA_EXTS + (".fas", ".fsa", ".seq")


def with_gz(exts: Iterable[str]) -> tuple[str, ...]:
    """``exts`` followed by each of them with ``.gz`` appended."""
    exts = tuple(exts)
    return exts + tuple(e + ".gz" for e in exts)


def list_genomes(directory: str, *exts: str) -> list[str]:
    """The files of ``directory`` matching ``*<ext>`` for any of ``exts`` (default ``.fasta``; case-sensitive glob,
    no recursion), sorted: the genome listing of the benchmarks, tuning tools and caches."""
    paths: list[str] = []
    for ext in exts or (".fasta",):
        paths.extend(glob.glob(os.path.join(str(directory), "*" + ext)))
    return sorted(paths)


class FastaFormatError(ValueError):
    """An input that is not a readable FASTA file (raised by :func:`iter_fasta_records`; ``predict`` reports it
    without a traceback)."""


def _open_text(path: str):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path, "r")


def _no_header(path) -> FastaFormatError:
    return FastaFormatError(f"{path}: the file does not start with a FASTA header ('>'): text before the first record")


def _unreadable(path, e: Exception) -> FastaFormatError:
    return FastaFormatError(f"{path}: not a readable FASTA file ({type(e).__name__}: {e})")


def check_fasta_start(path: str) -> None:
    """Raise :class:`FastaFormatError`, as :func:`iter_fasta_records` does, when ``path`` does not start with a FASTA
    header or cannot be decoded there (an empty file passes): the first line alone, so ``predict`` checks every input
    before the C++ engine reads them."""
    try:
        with _open_text(path) as fh:
            first = fh.readline()
    except (UnicodeDecodeError, gzip.BadGzipFile, EOFError) as e:
        raise _unreadable(path, e) from e
    if first and not first.startswith(">"):
        raise _no_header(path)


PROTEIN_ONLY = frozenset("EFILPQ")  # amino acids that are no IUPAC nucleotide code


def looks_like_protein(path: str, sample: int = 4096) -> bool:
    """Whether the start of a FASTA file reads as amino acids: a genome has none of these six letters, a protein
    about a third. False for a file that cannot be read, which is reported where it is read."""
    seen = protein = 0
    try:
        with _open_text(path) as fh:
            if not fh.readline().startswith(">"):
                return False
            while seen < sample and (line := fh.readline(sample)):
                if not line.startswith(">"):
                    letters = line.strip().upper()
                    seen += len(letters)
                    protein += sum(c in PROTEIN_ONLY for c in letters)
    except (OSError, UnicodeDecodeError, EOFError):
        return False
    return protein > 0.1 * seen


def iter_fasta(path: str, upper: bool = False) -> Iterator[tuple[str, str]]:
    """Yield ``(record_id, sequence)`` per record, one record in memory at a time. ``record_id`` is the first
    whitespace token of the header ("" for an empty header); lines before the first header are ignored."""
    rid: str | None = None
    chunks: list[str] = []
    with _open_text(path) as fh:
        for line in fh:
            if line.startswith(">"):
                if rid is not None:
                    seq = "".join(chunks)
                    yield rid, seq.upper() if upper else seq
                rid = (line[1:].split() or [""])[0]
                chunks = []
            else:
                chunks.append(line.strip())
        if rid is not None:
            seq = "".join(chunks)
            yield rid, seq.upper() if upper else seq


_SEQ_WHITESPACE = str.maketrans("", "", " \t\r\n")


def iter_fasta_records(path: str) -> Iterator[tuple[str, str]]:
    """Yield ``(record_id, sequence)`` with Biopython ``SeqIO.parse(handle, "fasta")`` semantics: ``record_id`` is the
    header's first whitespace token ("" for an empty header), the sequence is the record's lines with spaces, tabs, CR
    and LF removed (case kept). A file whose first line is
    not a header (text or a blank line before it) raises :class:`FastaFormatError` (a ``ValueError``), as do a
    non-ASCII sequence, undecodable bytes and a corrupt ``.gz``. ``.gz`` is read transparently; an empty file yields
    nothing."""

    def _record(title: str, lines: list[str]) -> tuple[str, str]:
        seq = "".join(lines).translate(_SEQ_WHITESPACE)
        if not seq.isascii():
            raise FastaFormatError(f"{path}: record {title[:40]!r} has non-ASCII sequence characters")
        return (title.split(None, 1) or [""])[0], seq

    try:
        with _open_text(path) as fh:
            first = fh.readline()
            if not first:
                return
            if not first.startswith(">"):
                raise _no_header(path)
            title, lines = first[1:].rstrip(), []
            for line in fh:
                if line[0] == ">":
                    yield _record(title, lines)
                    title, lines = line[1:].rstrip(), []
                else:
                    lines.append(line)
            yield _record(title, lines)
    except (UnicodeDecodeError, gzip.BadGzipFile, EOFError) as e:
        raise _unreadable(path, e) from e


def read_fasta(path: str, upper: bool = True) -> dict[str, str]:
    """``{record_id: sequence}`` in file order (upper-cased unless ``upper=False``; a repeated id keeps the last
    record's sequence)."""
    return dict(iter_fasta(path, upper=upper))


def revcomp(seq: str) -> str:
    """Reverse complement of a DNA string: A<->T, C<->G (case kept); any other character unchanged."""
    return seq.translate(_COMPLEMENT)[::-1]
