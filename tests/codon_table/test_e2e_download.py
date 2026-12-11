"""End-to-end: download one real genome per NCBI table (11/4/25) and
verify the codon-table classifier picks the right table.

Network-dependent: runs only with ``DGF_NETWORK=1`` (and skips cleanly when NCBI is unreachable). Cached so
re-runs are fast (see ``_download.cache_dir``).
"""

from __future__ import annotations

import os
import unittest

from gene_finder.codon_table import classify_fasta
from tests.codon_table._download import fetch_genome_fasta

# (accession, expected_table, organism). Two or three fixtures per table - keeps
# the classifier honest across genus/GC/size diversity. Each pick is a
# well-known reference assembly (<=6 MB) so the per-test download budget
# stays modest. The shared on-disk cache means re-runs are instant.
_FIXTURES = [
    # --- Table 11 (Bacterial / Archaeal / Plastid; TGA=stop) -----------
    # E. coli K-12 MG1655 - canonical bacterial genome.
    ("GCF_000005845.2", 11, "Escherichia coli K-12 MG1655"),
    # Bacillus subtilis 168 - Firmicute reference, low GC (~44%).
    ("GCF_000009045.1", 11, "Bacillus subtilis 168"),
    # M. tuberculosis H37Rv - high-GC (66%) table 11: exercises the a_max override.
    ("GCF_000195955.2", 11, "Mycobacterium tuberculosis H37Rv"),
    # --- Table 4 (Mycoplasma / Spiroplasma; TGA=Trp) -------------------
    # Mycoplasma genitalium G37 - canonical TGA=Trp Mollicute.
    ("GCF_000027325.1", 4, "Mycoplasmoides genitalium G37"),
    # Mycoplasma pneumoniae M129 - second canonical TGA=Trp Mollicute.
    ("GCF_000027345.1", 4, "Mycoplasma pneumoniae M129"),
    # --- Table 25 (Candidate SR1 / Gracilibacteria; TGA=Gly) -----------
    # Candidatus Gracilibacteria - single-cell assembly.
    ("GCA_000350285.1", 25, "Candidatus Gracilibacteria bacterium"),
    # Candidatus Absconditabacteria SR1 - second reference TGA=Gly MAG.
    ("GCA_000503875.1", 25, "Candidatus Absconditabacteria SR1"),
]


@unittest.skipUnless(os.environ.get("DGF_NETWORK") == "1", "downloads from NCBI; set DGF_NETWORK=1")
class TestEndToEndDownload(unittest.TestCase):
    """Per-accession parametrized end-to-end check."""

    def _check(self, accession: str, expected_table: int, organism: str) -> None:
        fasta = fetch_genome_fasta(accession)
        if fasta is None:
            self.skipTest(f"could not fetch {accession} ({organism}) from NCBI")
        result = classify_fasta(str(fasta))
        self.assertEqual(
            result.best_table,
            expected_table,
            msg=(
                f"{organism} ({accession}): expected table {expected_table}, "
                f"got {result.best_table}; long_ratio={result.long_ratio:.3f}, "
                f"tga_rate={result.in_frame_tga_rate:.4f}"
            ),
        )

    def test_table_11_ecoli(self):
        self._check(*_FIXTURES[0])

    def test_table_11_bsubtilis(self):
        self._check(*_FIXTURES[1])

    def test_table_11_mtuberculosis_high_gc(self):
        self._check(*_FIXTURES[2])

    def test_table_4_mgenitalium(self):
        self._check(*_FIXTURES[3])

    def test_table_4_mpneumoniae(self):
        self._check(*_FIXTURES[4])

    def test_table_25_gracilibacteria(self):
        self._check(*_FIXTURES[5])

    def test_table_25_sr1(self):
        self._check(*_FIXTURES[6])


if __name__ == "__main__":
    unittest.main()
