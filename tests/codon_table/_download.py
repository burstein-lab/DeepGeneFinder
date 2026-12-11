"""Cached NCBI assembly downloader for codon-table E2E tests.

Downloads a genome FASTA by accession via NCBI's ``datasets`` v2 REST
endpoint and caches it under ``$GENE_FINDER_TEST_CACHE`` (default:
``$XDG_CACHE_HOME/gene_finder_tests/codon_table``). The cache is shared
between the Python and C++ E2E tests so the network round-trip happens
at most once per accession across the whole test suite.

Returns ``None`` if anything fails (no network, NCBI quota, mangled
ZIP) - callers ``unittest.skipTest`` rather than fail in that case.
"""

from __future__ import annotations

import io
import os
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

_DATASETS_API = (
    "https://api.ncbi.nlm.nih.gov/datasets/v2/genome/accession/"
    "{accession}/download?include_annotation_type=GENOME_FASTA"
)


def cache_dir() -> Path:
    override = os.environ.get("GENE_FINDER_TEST_CACHE")
    if override:
        root = Path(override)
    else:
        xdg = os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))
        root = Path(xdg) / "gene_finder_tests" / "codon_table"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _extract_fna_from_zip(zip_bytes: bytes, out_path: Path) -> bool:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for name in zf.namelist():
            if name.endswith((".fna", ".fasta", ".fa")):
                with zf.open(name) as src, open(out_path, "wb") as dst:
                    dst.write(src.read())
                return True
    return False


def fetch_genome_fasta(accession: str, *, timeout: int = 180) -> Optional[Path]:
    """Return a path to a cached FASTA for ``accession``, or ``None`` on failure."""
    out_path = cache_dir() / f"{accession}.fna"
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path
    url = _DATASETS_API.format(accession=accession)
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/zip"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = resp.read()
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError):
        return None
    try:
        if not _extract_fna_from_zip(payload, out_path):
            return None
    except zipfile.BadZipFile:
        return None
    return out_path
