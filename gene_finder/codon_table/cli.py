"""CLI for the codon-table classifier.

    gene-finder identify-table <fasta>
    gene-finder identify-table <fasta> --long-threshold 250 --json

Reads a (optionally gzipped) FASTA file and prints the predicted NCBI
prokaryotic translation table (11, 4, 15 or 25) along with the long-ORF
ratio and in-frame TGA rate that drove the decision (plus the TGA
read-through evidence when the second stage ran).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import List, Optional

from gene_finder.cli_common import at_least, finish

from .classifier import LONG_ORF_CODONS_DEFAULT, PROKARYOTIC_TABLES, classify_fasta


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gene-finder identify-table",
        description="Predict the NCBI translation table (4, 11, 15 or 25) of a prokaryotic genome.",
    )
    p.add_argument("fasta", help="Path to a (.fa/.fasta/.fna[.gz]) genome assembly.")
    p.add_argument(
        "--long-threshold",
        metavar="CODONS",
        type=at_least(1),
        default=LONG_ORF_CODONS_DEFAULT,
        help=f"Codon-length cutoff for 'long' ORFs (default: {LONG_ORF_CODONS_DEFAULT}).",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Emit a JSON record on stdout instead of human-readable text.",
    )
    return finish(p)


def _json_safe(value):
    """Non-finite floats -> None: ``long_ratio`` is ``inf`` when no set-B long ORF exists, which ``json.dump``
    would write as the non-standard token ``Infinity``."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = classify_fasta(args.fasta, long_threshold=args.long_threshold)
    except OSError as e:  # missing / unreadable file: a usage error, not a traceback
        parser.error(f"cannot read {args.fasta}: {e.strerror or e}")
    if result.nt_scanned == 0:
        parser.error(f"no sequence in {args.fasta} (not a FASTA file?)")
    if not result.n_long_t11_set and not result.n_long_t4_25_set:
        print(
            f"Note: no ORF of {result.long_threshold_codons} codons or more in {args.fasta}, so nothing tells the "
            f"tables apart: table {result.best_table} is the default, not a finding.",
            file=sys.stderr,
        )

    payload = {
        "fasta": args.fasta,
        "best_table": result.best_table,
        "table_name": PROKARYOTIC_TABLES[result.best_table]["name"],
        "confidence": result.confidence,
        "long_ratio": result.long_ratio,
        "in_frame_tga_rate": result.in_frame_tga_rate,
        "n_long_t11_set": result.n_long_t11_set,
        "n_long_t4_25_set": result.n_long_t4_25_set,
        "nt_scanned": result.nt_scanned,
        "long_threshold_codons": result.long_threshold_codons,
        "method": result.method,
        "rule_table": result.rule_table,
        "readthrough_sites": result.readthrough_sites,
        "readthrough_continued": result.readthrough_continued,
        "readthrough_llr": result.readthrough_llr,
    }

    if args.json:
        json.dump({k: _json_safe(v) for k, v in payload.items()}, sys.stdout, indent=2, allow_nan=False)
        sys.stdout.write("\n")
    else:
        print(f"Genome:         {args.fasta}")
        print(f"Predicted table: {result.best_table}  ({payload['table_name']})")
        print(f"Confidence:      {result.confidence:.3f}")
        print(f"Long-ORF ratio:  {result.long_ratio:.3f}  (T11/T4-25 long counts)")
        print(f"In-frame TGA:    {result.in_frame_tga_rate:.4f}  (in T4/25 long ORFs)")
        print(f"Long ORFs:       T11-set={result.n_long_t11_set}, T4/25-set={result.n_long_t4_25_set}")
        print(f"NT scanned:      {result.nt_scanned}")
        if result.method == "readthrough":
            print(
                f"TGA read-through: {result.readthrough_continued}/{result.readthrough_sites} internal TGAs continue "
                f"the gene; LLR {result.readthrough_llr:.1f} (decision tree alone: table {result.rule_table})"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
