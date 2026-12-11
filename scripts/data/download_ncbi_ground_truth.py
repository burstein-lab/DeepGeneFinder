#!/usr/bin/env python3
"""
Download bacterial genome FASTA + GFF3 annotations from NCBI RefSeq.

Downloads genome FASTA + GFF3 annotation pairs into a folder that
``gene-finder build-halo-cache --train-dir`` and the benchmarks read.

Writes a ``manifest.json`` with per-organism metadata (CDS count, genome size).

Usage:
    # Download the default set of well-studied reference bacteria
    python scripts/data/download_ncbi_ground_truth.py -o data/ground_truth

    # Download from an external JSON organism catalog
    python scripts/data/download_ncbi_ground_truth.py -o data/ground_truth \\
        --organisms-json scripts/data/genome_sets/train_684.json

    # Random subset from a large catalog
    python scripts/data/download_ncbi_ground_truth.py -o data/ground_truth \\
        --organisms-json scripts/data/genome_sets/train_684.json --sample 50

    # Download specific accessions
    python scripts/data/download_ncbi_ground_truth.py -o data/ground_truth \\
        --accessions GCF_000005845.2 GCF_000009045.1

    # md5 check: automatic for a scripts/data/genome_sets/*.json catalog (its sibling .tsv has fasta_md5 /
    # gff_md5 columns); --verify-md5 <tsv> for another table, --no-verify-md5 to skip. Mismatches (NCBI
    # re-annotations) are reported and make the exit status 1.

    # List default organisms
    python scripts/data/download_ncbi_ground_truth.py --list
"""

import argparse
import gzip
import hashlib
import html
import json
import logging
import os
import random
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from gene_finder import __version__
from gene_finder.data.taxonomy import sanitize_organism_name

logger = logging.getLogger(__name__)

_USER_AGENT = f"DeepGeneFinder/{__version__}"

_NCBI_FTP_BASE = "https://ftp.ncbi.nlm.nih.gov/genomes/all"

# Well-studied reference bacteria with high-quality annotations.
DEFAULT_ORGANISMS = [
    {
        "accession": "GCF_000005845.2",
        "assembly": "ASM584v2",
        "name": "ecoli_k12",
        "description": "Escherichia coli str. K-12 substr. MG1655",
    },
    {
        "accession": "GCF_000009045.1",
        "assembly": "ASM904v1",
        "name": "bsubtilis_168",
        "description": "Bacillus subtilis subsp. subtilis str. 168",
    },
    {
        "accession": "GCF_000006945.2",
        "assembly": "ASM694v2",
        "name": "salmonella_lt2",
        "description": "Salmonella enterica subsp. enterica serovar Typhimurium str. LT2",
    },
    {
        "accession": "GCF_000006765.1",
        "assembly": "ASM676v1",
        "name": "pseudomonas_pao1",
        "description": "Pseudomonas aeruginosa PAO1",
    },
    {
        "accession": "GCF_000195955.2",
        "assembly": "ASM19595v2",
        "name": "mtb_h37rv",
        "description": "Mycobacterium tuberculosis H37Rv",
    },
    {
        "accession": "GCF_000009605.1",
        "assembly": "ASM960v1",
        "name": "cdifficile_630",
        "description": "Clostridioides difficile 630",
    },
    {
        "accession": "GCF_000196035.1",
        "assembly": "ASM19603v1",
        "name": "saureus_n315",
        "description": "Staphylococcus aureus subsp. aureus N315",
    },
    {
        "accession": "GCF_000009085.1",
        "assembly": "ASM908v1",
        "name": "hpylori_26695",
        "description": "Helicobacter pylori 26695",
    },
]


# =============================================================================
# Download
# =============================================================================


def _accession_to_ftp_path(accession: str, assembly: str) -> str:
    """Convert a GCF accession to an NCBI FTP directory URL."""
    parts = accession.replace("GCF_", "").split(".")
    digits = parts[0]
    groups = [digits[i : i + 3] for i in range(0, len(digits), 3)]
    path = "/".join(groups)
    prefix = f"{accession}_{assembly}"
    return f"{_NCBI_FTP_BASE}/GCF/{path}/{prefix}"


def _download_and_decompress(url: str, output_path: str, timeout: int = 60) -> bool:
    """Download a .gz file from URL and decompress to output_path."""
    try:
        # URL-encode path components to handle spaces in assembly names
        url = urllib.request.quote(url, safe=":/?&=")
        req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as response:
            compressed = response.read()
        decompressed = gzip.decompress(compressed)
        with open(output_path, "wb") as f:
            f.write(decompressed)
        return True
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, gzip.BadGzipFile) as e:
        logger.error("  Failed: %s", e)
        return False


def download_organism(
    accession: str,
    assembly: str,
    name: str,
    output_dir: str,
    timeout: int = 120,
) -> bool:
    """Download genome FASTA + GFF3 for a single organism.

    Files are saved as ``<name>.fasta`` and ``<name>.gff`` in output_dir.
    """
    base_url = _accession_to_ftp_path(accession, assembly)
    prefix = f"{accession}_{assembly}"

    fasta_path = os.path.join(output_dir, f"{name}.fasta")
    gff_path = os.path.join(output_dir, f"{name}.gff")

    if os.path.exists(fasta_path) and os.path.exists(gff_path):
        logger.info("  Already exists (skipping)")
        return True

    logger.info("  Downloading FASTA...")
    ok_fasta = _download_and_decompress(f"{base_url}/{prefix}_genomic.fna.gz", fasta_path, timeout)
    logger.info("  Downloading GFF...")
    ok_gff = _download_and_decompress(f"{base_url}/{prefix}_genomic.gff.gz", gff_path, timeout)

    if ok_fasta and ok_gff:
        fasta_mb = os.path.getsize(fasta_path) / 1e6
        gff_kb = os.path.getsize(gff_path) / 1e3
        logger.info("  OK (FASTA: %.1f MB, GFF: %.1f KB)", fasta_mb, gff_kb)
        return True

    for p in (fasta_path, gff_path):
        if os.path.exists(p):
            os.remove(p)
    return False


def _resolve_assembly_name(accession: str, timeout: int = 30) -> Optional[str]:
    """Resolve assembly name from NCBI datasets API."""
    url = f"https://api.ncbi.nlm.nih.gov/datasets/v2/genome/accession/{accession}/dataset_report"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as response:
            data = json.loads(response.read())
            reports = data.get("reports", [])
            if reports:
                return reports[0].get("assembly_info", {}).get("assembly_name")
    except Exception as e:
        logger.debug("Failed to resolve assembly for %s: %s", accession, e)
    return None


def build_manifest(output_dir: str) -> Dict:
    """Scan downloaded files and build a manifest with per-organism metadata.

    Writes ``manifest.json`` in output_dir.

    Returns the manifest dict.
    """
    manifest = {"organisms": []}

    for fname in sorted(os.listdir(output_dir)):
        if not fname.endswith(".gff"):
            continue
        stem = fname[: -len(".gff")]
        fasta_path = os.path.join(output_dir, f"{stem}.fasta")
        gff_path = os.path.join(output_dir, fname)

        if not os.path.exists(fasta_path):
            continue

        # Count CDS features
        cds_count = 0
        try:
            with open(gff_path) as f:
                for line in f:
                    if "\tCDS\t" in line:
                        cds_count += 1
        except OSError:
            pass

        # sequence bases (headers and line breaks excluded)
        with open(fasta_path, "rb") as f:
            fasta_size = sum(len(line.strip()) for line in f if not line.startswith(b">"))

        manifest["organisms"].append(
            {
                "name": stem,
                "fasta": f"{stem}.fasta",
                "gff": fname,
                "curation_source": "ncbi",
                "cds_count": cds_count,
                "genome_size_bp": fasta_size,
            }
        )

    manifest["summary"] = {
        "total": len(manifest["organisms"]),
    }

    manifest_path = os.path.join(output_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    return manifest


def _h(s) -> str:
    return html.escape(str(s))


def write_download_report_html(
    manifest: Dict,
    requested_organisms: List[Dict],
    failed: List[str],
    output_dir: str,
) -> str:
    """Emit download_report.html summarizing per-organism download status."""
    report_path = os.path.join(output_dir, "download_report.html")
    organisms_by_name = {o["name"]: o for o in manifest.get("organisms", [])}
    requested_by_name = {o["name"]: o for o in requested_organisms}
    failed_set = set(failed)

    total_requested = len(requested_organisms)
    total_downloaded = len(organisms_by_name)
    total_failed = len(failed)
    total_bp = sum(o.get("genome_size_bp", 0) for o in manifest.get("organisms", []))
    total_cds = sum(o.get("cds_count", 0) for o in manifest.get("organisms", []))

    rows = []
    for name, req in requested_by_name.items():
        dl = organisms_by_name.get(name)
        if dl:
            status = "OK"
            size_mb = dl.get("genome_size_bp", 0) / 1e6
            cds = dl.get("cds_count", 0)
            row_class = "ok"
        elif name in failed_set:
            status = "FAILED"
            size_mb = 0.0
            cds = 0
            row_class = "fail"
        else:
            status = "MISSING"
            size_mb = 0.0
            cds = 0
            row_class = "fail"
        rows.append(
            f"<tr class='{row_class}'>"
            f"<td>{_h(name)}</td><td>{_h(req.get('accession', ''))}</td>"
            f"<td>{_h(req.get('description', ''))}</td>"
            f"<td>{size_mb:.2f}</td><td>{cds}</td><td>{status}</td></tr>"
        )
    rows_html = "\n".join(rows)

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    doc = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>NCBI Download Report</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
       max-width: 1200px; margin: 2em auto; padding: 0 1em; color: #222; }}
h1, h2 {{ border-bottom: 1px solid #ccc; padding-bottom: .3em; }}
table {{ border-collapse: collapse; margin: 1em 0; width: 100%; }}
th, td {{ border: 1px solid #ddd; padding: 6px 10px; text-align: left; font-size: 14px; }}
th {{ background: #f0f0f0; }}
tr.fail {{ background: #ffeaea; }}
tr.ok {{ background: #f5fff5; }}
.muted {{ color: #666; font-size: .9em; }}
code {{ background: #f3f3f3; padding: 1px 4px; border-radius: 3px; }}
.stats td {{ font-size: 16px; }}
</style></head><body>
<h1>NCBI Ground-Truth Download Report</h1>
<p class="muted">Generated {_h(now)} &nbsp;|&nbsp; Output directory: <code>{_h(output_dir)}</code></p>

<h2>Summary</h2>
<table class="stats">
<tr><th>Requested</th><td>{total_requested}</td></tr>
<tr><th>Downloaded</th><td>{total_downloaded}</td></tr>
<tr><th>Failed</th><td>{total_failed}</td></tr>
<tr><th>Total genome size (Mb)</th><td>{total_bp / 1e6:.1f}</td></tr>
<tr><th>Total CDS features</th><td>{total_cds:,}</td></tr>
</table>

<h2>Per-organism status</h2>
<table><thead><tr><th>Name</th><th>Accession</th><th>Description</th>
<th>Genome (Mbp)</th><th>CDS count</th><th>Status</th></tr></thead>
<tbody>
{rows_html}
</tbody></table>

</body></html>
"""
    with open(report_path, "w") as f:
        f.write(doc)
    return report_path


# =============================================================================
# Config loaders
# =============================================================================


def load_organisms_json(json_path: str) -> List[Dict[str, str]]:
    """Load organism list from a JSON catalog file."""
    with open(json_path) as f:
        data = json.load(f)

    organisms = data.get("organisms", [])
    if not organisms:
        raise ValueError(f"No organisms found in JSON: {json_path}")

    for i, org in enumerate(organisms):
        if "accession" not in org:
            raise ValueError(f"Organism {i} missing 'accession' field in {json_path}")
        if "name" not in org:
            org["name"] = sanitize_organism_name(org.get("description", org["accession"]))

    return organisms


# =============================================================================
# md5 verification
# =============================================================================


def md5_table_for(organisms_json: Optional[str]) -> Optional[str]:
    """The md5 table next to an organism catalog (``scripts/data/genome_sets/eval_98.json`` ->
    ``scripts/data/genome_sets/eval_98.tsv``), or None when there is none."""
    if not organisms_json:
        return None
    tsv = os.path.splitext(organisms_json)[0] + ".tsv"
    return tsv if os.path.isfile(tsv) else None


def load_md5_table(tsv_path: str) -> Dict[str, Tuple[str, str]]:
    """``{name: (fasta_md5, gff_md5)}`` from a ``scripts/data/genome_sets`` genome table (``#`` comment lines, then a
    tab-separated header with ``name``, ``fasta_md5`` and ``gff_md5`` columns)."""
    with open(tsv_path) as f:
        lines = [ln.rstrip("\n") for ln in f if ln.strip() and not ln.startswith("#")]
    if not lines:
        raise ValueError(f"{tsv_path}: empty md5 table")
    header = lines[0].split("\t")
    missing = [c for c in ("name", "fasta_md5", "gff_md5") if c not in header]
    if missing:
        raise ValueError(f"{tsv_path}: md5 table lacks column(s) {missing}")
    i_name, i_fa, i_gff = (header.index(c) for c in ("name", "fasta_md5", "gff_md5"))
    table = {}
    for ln in lines[1:]:
        cols = ln.split("\t")
        table[cols[i_name]] = (cols[i_fa].lower(), cols[i_gff].lower())
    return table


def _md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_md5(output_dir: str, names: List[str], table: Dict[str, Tuple[str, str]]) -> List[str]:
    """Check ``<name>.fasta`` / ``<name>.gff`` in ``output_dir`` against ``table`` for every downloaded ``name``.
    Returns one message per mismatching file (missing files and names the table does not list are skipped: the
    download step reports failures)."""
    problems = []
    for name in names:
        if name not in table:
            logger.debug("md5: %s is not in the md5 table", name)
            continue
        for ext, want in zip((".fasta", ".gff"), table[name]):
            path = os.path.join(output_dir, name + ext)
            if not os.path.exists(path):
                continue
            got = _md5(path)
            if got != want:
                problems.append(f"{name}{ext}: md5 {got} != {want}")
    return problems


# =============================================================================
# CLI
# =============================================================================


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Download bacterial genome FASTA + GFF annotation pairs from NCBI RefSeq.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=str,
        default="data/ground_truth",
        help="Output directory (default: data/ground_truth).",
    )
    parser.add_argument(
        "--organisms-json",
        type=str,
        help="JSON catalog of organisms (e.g. scripts/data/genome_sets/train_684.json).",
    )
    parser.add_argument("--accessions", nargs="+", type=str, help="Specific NCBI assembly accessions to download.")
    parser.add_argument("--sample", type=int, default=0, help="Randomly sample N organisms from the list (0 = all).")
    parser.add_argument(
        "--max-organisms", type=int, default=0, help="Clip to first N organisms after shuffle (0 = no limit)."
    )
    parser.add_argument("--no-shuffle", action="store_true", help="Disable default shuffle (keep original order).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for shuffle and --sample (default: 42).")
    parser.add_argument("--list", action="store_true", help="List default organisms and exit.")
    parser.add_argument("--timeout", type=int, default=120, help="Download timeout per file in seconds (default: 120).")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    md5 = parser.add_mutually_exclusive_group()
    md5.add_argument(
        "--verify-md5",
        metavar="TSV",
        help="check the downloaded FASTA / GFF md5s against this genome table (name, fasta_md5, gff_md5 columns; "
        "default: the .tsv next to --organisms-json, e.g. scripts/data/genome_sets/eval_98.tsv). "
        "Mismatches -> exit status 1.",
    )
    md5.add_argument("--no-verify-md5", action="store_true", help="skip the md5 check")

    args = parser.parse_args(argv)

    # Console logging (always)
    log_fmt = "%(asctime)s [%(levelname)s] %(message)s"
    log_datefmt = "%H:%M:%S"
    logging.basicConfig(level=args.log_level, format=log_fmt, datefmt=log_datefmt)

    if args.list:
        print("Default organisms:\n")
        for org in DEFAULT_ORGANISMS:
            print(f"  {org['accession']}  {org['name']:20s}  {org['description']}")
        print(f"\nTotal: {len(DEFAULT_ORGANISMS)} organisms")
        return

    # Resolve organism list
    if args.organisms_json:
        organisms = load_organisms_json(args.organisms_json)
        logger.info("Loaded %d organisms from %s", len(organisms), args.organisms_json)
    elif args.accessions:
        organisms = []
        for acc in args.accessions:
            match = next((o for o in DEFAULT_ORGANISMS if o["accession"] == acc), None)
            if match:
                organisms.append(match)
            else:
                logger.info("Resolving assembly name for %s...", acc)
                assembly = _resolve_assembly_name(acc, timeout=args.timeout)
                if not assembly:
                    logger.error("Could not resolve assembly for %s.", acc)
                    sys.exit(1)
                organisms.append({"accession": acc, "assembly": assembly, "name": sanitize_organism_name(acc)})
    else:
        organisms = DEFAULT_ORGANISMS

    rng = random.Random(args.seed)

    # Shuffle by default
    if not args.no_shuffle:
        organisms = list(organisms)  # copy before mutating
        rng.shuffle(organisms)
        logger.info("Shuffled organisms (seed=%d)", args.seed)

    # Random sampling (without replacement)
    if args.sample > 0 and args.sample < len(organisms):
        organisms = rng.sample(organisms, args.sample)
        logger.info("Sampled %d organisms", len(organisms))

    # Clip to max
    if args.max_organisms > 0 and len(organisms) > args.max_organisms:
        organisms = organisms[: args.max_organisms]
        logger.info("Clipped to %d organisms", args.max_organisms)

    # Output directory + file log
    os.makedirs(args.output_dir, exist_ok=True)
    file_handler = logging.FileHandler(os.path.join(args.output_dir, "download.log"))
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(log_fmt, datefmt=log_datefmt))
    logging.getLogger().addHandler(file_handler)

    # Save download config and final organism list
    download_meta = {
        "parameters": {
            "organisms_json": args.organisms_json,
            "accessions": args.accessions,
            "sample": args.sample,
            "max_organisms": args.max_organisms,
            "shuffle": not args.no_shuffle,
            "seed": args.seed,
            "timeout": args.timeout,
        },
        "total_organisms": len(organisms),
        "organisms": organisms,
    }

    meta_path = os.path.join(args.output_dir, "download_config.json")
    with open(meta_path, "w") as f:
        json.dump(download_meta, f, indent=2)
        f.write("\n")
    logger.info("Saved download config to %s", meta_path)

    # Download
    logger.info("Downloading %d organisms to %s", len(organisms), args.output_dir)

    success = 0
    failed = []
    for i, org in enumerate(organisms, 1):
        acc = org["accession"]
        assembly = org.get("assembly")
        name = org["name"]
        desc = org.get("description", "")

        logger.info("[%d/%d] %s - %s", i, len(organisms), name, desc or acc)

        if not assembly:
            logger.info("  Resolving assembly name...")
            assembly = _resolve_assembly_name(acc, timeout=args.timeout)
            if not assembly:
                logger.error("  Could not resolve. Skipping.")
                failed.append(name)
                continue

        if download_organism(acc, assembly, name, args.output_dir, timeout=args.timeout):
            success += 1
        else:
            failed.append(name)

    # Build manifest
    logger.info("Building manifest...")
    manifest = build_manifest(args.output_dir)
    report_path = write_download_report_html(manifest, organisms, failed, args.output_dir)

    print()
    logger.info(
        "Done: %d/%d downloaded (%d organisms in manifest)", success, len(organisms), manifest["summary"]["total"]
    )

    if failed:
        logger.warning("Failed (%d): %s", len(failed), ", ".join(failed[:10]))

    md5_tsv = None if args.no_verify_md5 else (args.verify_md5 or md5_table_for(args.organisms_json))
    md5_problems = []
    if md5_tsv:
        table = load_md5_table(md5_tsv)
        downloaded = [o["name"] for o in organisms if o["name"] not in set(failed)]
        md5_problems = verify_md5(args.output_dir, downloaded, table)
        if md5_problems:
            logger.warning(
                "md5 mismatch for %d file(s) vs %s (NCBI may have re-annotated or re-issued them; a changed GFF "
                "changes the ground truth and can move F1):",
                len(md5_problems),
                md5_tsv,
            )
            for msg in md5_problems:
                logger.warning("  %s", msg)
        else:
            logger.info("md5: %d genome(s) match %s", len(downloaded), md5_tsv)

    print(f"\nManifest written to: {os.path.join(args.output_dir, 'manifest.json')}")
    print(f"HTML report written to: {report_path}")
    print("\nNext (wiki/Training.md):")
    print(f"  python -m gene_finder build-halo-cache --train-dir {args.output_dir} ...")
    if md5_problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
