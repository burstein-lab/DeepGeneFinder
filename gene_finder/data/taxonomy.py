__all__ = [
    "TaxonomyCache",
    "process_fasta_files",
    "get_taxid",
    "get_taxonomic_lineage",
    "get_translation_table",
    "parse_fasta_header",
    "sanitize_organism_name",
    "tax_group_from_lineage",
]

import argparse
import json
import logging
import os
import re
import time
from collections.abc import Sequence
from typing import Optional

from Bio import Entrez, SeqIO
from Bio.Data import CodonTable
from tqdm import tqdm

from gene_finder.cli_common import finish, output_file, removed_option
from gene_finder.preprocess.fasta import GENOME_FASTA_EXTS

# --- Configuration ---

logger = logging.getLogger(__name__)

# It's good practice to set your email for NCBI Entrez
Entrez.email = os.getenv("NCBI_EMAIL", "your.email@example.com")
if Entrez.email == "your.email@example.com":
    logger.debug("NCBI Entrez email is not set. Please set the NCBI_EMAIL environment variable.")

# Define the taxonomic groups of interest
TAX_GROUPS = [
    "Gammaproteobacteria",
    "Alphaproteobacteria",
    "Betaproteobacteria",
    "Thermodesulfobacteriota",
    "Bacillota",
    "Actinomycetota",
    "Bacteroidota",
    "Campylobacterota",
    "Chloroflexota",
    "Spirochaetota",
    "Cyanobacteriota",
]


# --- Taxonomy Functions ---


def sanitize_organism_name(organism_name: str, max_parts: int = 4) -> str:
    """Convert an organism name to a filesystem-safe identifier.

    Examples:
        "Escherichia coli str. K-12"  -> "escherichia_coli_str_k"  (at most ``max_parts`` parts)
        "[Clostridium] difficile 630" -> "clostridium_difficile_630"
    """
    s = organism_name.lower()
    s = re.sub(r"[\[\](){}]", "", s)
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = s.strip("_")
    parts = [p for p in s.split("_") if p]
    if len(parts) > max_parts:
        parts = parts[:max_parts]
    return "_".join(parts)


def tax_group_from_lineage(
    lineage: Optional[list[str]],
    groups: Sequence[str] = TAX_GROUPS,
    default: str = "Other",
) -> str:
    """
    Return a Tax_Group string by searching for any of `groups` in an NCBI lineage list,
    case-insensitively. If no match is found, returns the default value.
    """
    if not lineage:
        return default

    # Create a lowercased set for efficient, case-insensitive lookup
    lineage_set_lower = {item.lower() for item in lineage}
    for group in groups:
        if group.lower() in lineage_set_lower:
            return group  # Return the original group name with correct capitalization
    return default


# --- NCBI API Interaction with Caching and Retries ---


_taxid_cache: dict[str, str] = {}  # Bounded: evicts oldest entries at 100k
_TAXID_CACHE_MAX = 100_000


def get_taxid(organism_name: str) -> Optional[str]:
    """Fetches NCBI Taxonomy ID for a given organism name, with caching.

    Only successful (non-None) results are cached so that transient network
    errors do not permanently shadow a valid lookup.
    """
    if not organism_name:
        return None
    if organism_name in _taxid_cache:
        return _taxid_cache[organism_name]
    try:
        handle = Entrez.esearch(db="taxonomy", term=organism_name, retmode="xml")
        record = Entrez.read(handle)
        handle.close()
        result = record["IdList"][0] if record["IdList"] else None
    except Exception as e:
        logger.error("Error fetching taxid for '%s': %s", organism_name, e)
        return None
    if result is not None:
        if len(_taxid_cache) >= _TAXID_CACHE_MAX:
            # Evict ~10% oldest entries
            for _k in list(_taxid_cache)[: _TAXID_CACHE_MAX // 10]:
                del _taxid_cache[_k]
        _taxid_cache[organism_name] = result
    return result


_taxonomy_record_cache: dict[str, dict] = {}  # Bounded: evicts oldest entries at 100k
_TAXONOMY_RECORD_CACHE_MAX = 100_000


def _fetch_taxonomy_record(taxid: Optional[str], max_retries: int = 5, delay: int = 1) -> Optional[dict]:
    """Fetch the raw NCBI Taxonomy record for a TaxID, with retries and caching.

    Shared by :func:`get_taxonomic_lineage` and :func:`get_translation_table` so one
    efetch call powers every field extractor. Only successful fetches are
    cached so transient errors don't permanently shadow a valid lookup.
    """
    if not taxid:
        return None
    if taxid in _taxonomy_record_cache:
        return _taxonomy_record_cache[taxid]

    for attempt in range(max_retries):
        try:
            handle = Entrez.efetch(db="taxonomy", id=taxid, retmode="xml")
            records = Entrez.read(handle)
            handle.close()
            if records:
                record = records[0]
                if len(_taxonomy_record_cache) >= _TAXONOMY_RECORD_CACHE_MAX:
                    for _k in list(_taxonomy_record_cache)[: _TAXONOMY_RECORD_CACHE_MAX // 10]:
                        del _taxonomy_record_cache[_k]
                _taxonomy_record_cache[taxid] = record
                return record
            return None
        except Exception as e:
            logger.warning("Attempt %d/%d failed for taxid %s: %s", attempt + 1, max_retries, taxid, e)
            time.sleep(delay * (2**attempt))  # Exponential backoff
    logger.error("Max retries reached for taxid %s.", taxid)
    return None


def get_taxonomic_lineage(taxid: Optional[str], max_retries: int = 5, delay: int = 1) -> Optional[list[str]]:
    """Fetches the full taxonomic lineage for a TaxID, with retries and caching."""
    record = _fetch_taxonomy_record(taxid, max_retries=max_retries, delay=delay)
    if record is None:
        return None
    return record.get("Lineage", "").split("; ")


def get_translation_table(taxid: Optional[str], max_retries: int = 5, delay: int = 1) -> Optional[int]:
    """Fetch the NCBI translation-table id for a TaxID, with retries and caching.

    NCBI exposes this value as ``GeneticCode.GCId`` in the taxonomy XML; we
    surface it under the BioPython / Prodigal name ``translation_table``.
    Return value is validated against :mod:`Bio.Data.CodonTable` so callers
    never receive a table id that BioPython cannot interpret. Shares the
    taxonomy record cache with :func:`get_taxonomic_lineage`, so looking up
    both fields for one organism costs a single efetch call.
    """
    record = _fetch_taxonomy_record(taxid, max_retries=max_retries, delay=delay)
    if record is None:
        return None
    gc_entry = record.get("GeneticCode")
    if not isinstance(gc_entry, dict):
        return None
    raw = gc_entry.get("GCId")
    if raw is None:
        return None
    try:
        code = int(raw)
    except (TypeError, ValueError):
        return None
    if code not in CodonTable.generic_by_id:
        logger.warning("NCBI returned unknown translation table id %d for taxid %s; ignoring.", code, taxid)
        return None
    return code


# --- FASTA Header Parsing ---


def _extract_organism(text: str) -> Optional[str]:
    """Extract 'Genus species' or 'Genus sp.' from a text string.

    Strips common prefixes (MAG, PREDICTED:, uncultured) then tries:
      1. Genus species  (e.g. "Klebsiella pneumoniae")
      2. Genus sp.      (e.g. "Acinetobacter sp.")

    NCBI naming forms that would otherwise parse to ``None`` (and so get no Tax_ID):
      - "Candidatus Genus species" -> kept with the prefix (the NCBI taxonomy name),
        e.g. "Candidatus Gracilibacteria bacterium".
      - "[Genus] species" (misclassified genus) -> "Genus species", e.g. "[Clostridium] scindens"
        -> "Clostridium scindens" (an NCBI synonym; brackets would be read as an Entrez field tag).
      - "uncultured ..." -> the name after the prefix.
    """
    # Strip common prefixes
    for prefix in ("MAG ", "PREDICTED: ", "uncultured "):
        if text.startswith(prefix):
            text = text[len(prefix) :]

    candidatus = ""
    if text.startswith("Candidatus "):
        candidatus = "Candidatus "
        text = text[len(candidatus) :]

    # "[Genus] species" -> "Genus species"
    text = re.sub(r"^\[([A-Z][a-z]+)\]", r"\1", text)

    # "Genus species" - capitalized genus + lowercase species epithet
    m = re.match(r"([A-Z][a-z]+)\s+([a-z]+)", text)
    if m:
        return candidatus + m.group(0)

    # "Genus sp." - undescribed species
    m = re.match(r"([A-Z][a-z]+)\s+sp\.", text)
    if m:
        return candidatus + m.group(0)

    return None


def parse_fasta_header(header: str) -> tuple[Optional[str], Optional[str]]:
    """Extracts accession and organism name (Genus species / Genus sp.) from a FASTA header."""
    parts = header.split(" ", 1)
    accession = parts[0]
    description = parts[1] if len(parts) > 1 else ""

    # Try bracketed organism name first: [Escherichia coli]
    match = re.search(r"\[([^\]]+)\]", description)
    if match:
        name = _extract_organism(match.group(1))
        if name:
            return accession, name

    # Fallback: extract from description text
    name = _extract_organism(description)
    return accession, name


# --- Taxonomy Cache Management ---


class TaxonomyCache:
    """Manages loading, querying, and saving a local taxonomy cache."""

    def __init__(self, cache_path: str):
        self.cache_path = cache_path
        self.data: dict[str, dict] = self._load()

    def _load(self) -> dict[str, dict]:
        """Loads the taxonomy cache from a JSON file."""
        if os.path.exists(self.cache_path):
            try:
                with open(self.cache_path, "r") as f:
                    logger.info(f"Loading existing taxonomy cache from {self.cache_path}")
                    return json.load(f)
            except json.JSONDecodeError:
                logger.warning(f"Could not decode JSON from {self.cache_path}. Starting with an empty cache.")
        return {}

    def save(self) -> None:
        """Saves the current state of the cache to a JSON file (atomic write)."""
        tmp_path = self.cache_path + ".tmp"
        try:
            with open(tmp_path, "w") as f:
                json.dump(self.data, f, indent=4)
            os.replace(tmp_path, self.cache_path)
            logger.info(f"Successfully saved taxonomy cache to {self.cache_path}")
        except (IOError, TypeError) as e:
            logger.error(f"Failed to save cache to {self.cache_path}: {e}")
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def get_taxonomy(
        self, organism_name: str, use_ncbi: bool = False
    ) -> tuple[Optional[str], Optional[list[str]], str, Optional[int]]:
        """
        Gets taxonomy info for an organism, using cache first, then optionally NCBI.
        Returns (tax_id, tax_lineage, tax_group, translation_table).

        Cached entries without a translation_table are topped up in place on
        the next ``use_ncbi=True`` call - lineage/tax_group stay as cached.
        """
        if not organism_name:
            return None, None, "Unknown", None

        entry = self.data.get(organism_name)
        if entry is not None and "translation_table" in entry:
            return (
                entry.get("tax_id"),
                entry.get("tax_lineage"),
                entry.get("tax_group", "Other"),
                entry.get("translation_table"),
            )

        if use_ncbi:
            if entry is not None:
                logger.debug("'%s' missing translation_table. Querying NCBI.", organism_name)
                tax_id = entry.get("tax_id")
                tax_lineage = entry.get("tax_lineage")
                tax_group = entry.get("tax_group", tax_group_from_lineage(tax_lineage))
            else:
                logger.debug("'%s' not in cache. Querying NCBI.", organism_name)
                tax_id = get_taxid(organism_name)
                tax_lineage = get_taxonomic_lineage(tax_id)
                tax_group = tax_group_from_lineage(tax_lineage)
            translation_table = get_translation_table(tax_id) if tax_id else None
            self.data[organism_name] = {
                "tax_id": tax_id,
                "tax_lineage": tax_lineage,
                "tax_group": tax_group,
                "translation_table": translation_table,
            }
            return tax_id, tax_lineage, tax_group, translation_table

        return None, None, "Unknown", None


# --- Main Execution ---


def process_fasta_files(input_dir: str, cache: TaxonomyCache, use_ncbi: bool = True) -> None:
    """Finds and processes all FASTA files in a directory."""
    fasta_files = [
        os.path.join(root, file)
        for root, _, files in os.walk(input_dir)
        for file in files
        if file.endswith(GENOME_FASTA_EXTS)
    ]

    if not fasta_files:
        logger.warning(f"No FASTA files found in directory: {input_dir}")
        return

    logger.info(f"Found {len(fasta_files)} FASTA file(s) to process.")

    for filepath in fasta_files:
        filename = os.path.basename(filepath)
        try:
            # Stream records lazily to avoid loading entire FASTA into memory
            for record in tqdm(SeqIO.parse(filepath, "fasta"), desc=f"Processing {filename}"):
                logger.debug("File: %s, Record ID: %s", filepath, record.id)
                _, organism_name = parse_fasta_header(record.description)
                cache.get_taxonomy(organism_name, use_ncbi=use_ncbi)

            # --- Save cache after each file is processed ---
            logger.info(f"Saving cache progress after processing {filename}...")
            cache.save()

        except Exception as e:
            logger.error(f"Failed to process file {filepath}: {e}")


def build_parser() -> argparse.ArgumentParser:
    """The ``gene-finder taxonomy`` argument parser; built here so the CLI conventions can be tested."""
    parser = argparse.ArgumentParser(description="Build a local JSON cache of taxonomy information from FASTA files.")
    parser.add_argument(
        "--input-dir",
        type=str,
        required=True,
        help="Directory containing FASTA files to process.",
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="output_path",
        metavar="PATH",
        type=str,
        required=True,
        help="Path to save the output JSON cache file.",
    )
    removed_option(parser, "--output-path", instead="-o/--output")

    return finish(parser)


def main():
    """Main function to run the taxonomy cache builder from the command line."""
    from gene_finder.utils.runtime import configure_logging

    configure_logging()
    parser = build_parser()
    args = parser.parse_args()

    # Initialize and manage the cache
    taxonomy_cache = TaxonomyCache(output_file(args.output_path))
    process_fasta_files(args.input_dir, taxonomy_cache)

    # Final save
    taxonomy_cache.save()
    logger.info("Processing complete.")


if __name__ == "__main__":
    main()
