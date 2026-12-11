"""End-to-end ORF extraction on a real translation-table-11 genome.

Downloads E. coli K-12 MG1655 (the canonical T11 reference) and runs the
production ``ORFFinder`` with the T11 stop set ``{TAA, TAG, TGA}`` over
the whole assembly. We check coarse, distribution-level invariants
rather than a per-ORF ground-truth match - the goal is to catch broken
codon-table semantics, not to re-validate Prodigal-equivalence.

Network-dependent: runs only with ``DGF_NETWORK=1`` (and skips cleanly when NCBI is unreachable). Cached so
re-runs are fast (cache shared with the codon-table E2E tests).
"""

from __future__ import annotations

import os
import unittest
from typing import Iterator, Tuple

from gene_finder.preprocess.orf_api import ORFFinder
from tests.codon_table._download import fetch_genome_fasta

# E. coli K-12 MG1655 - same accession used by the codon-table E2E test.
_ECOLI_ACCESSION = "GCF_000005845.2"
# E. coli has ~4,500 annotated CDS on a ~4.6 Mb genome. With the T11 stop
# set (and ATG/GTG/TTG starts) over both strands, we expect tens of
# thousands of candidate ORFs >=60 nt - most are non-coding noise the
# downstream classifier filters.
_MIN_EXPECTED_ORFS_60NT = 5_000
_MIN_GENOME_LEN = 4_000_000


def _stream_fasta_records(path: str) -> Iterator[Tuple[str, str]]:
    seq_id, chunks = None, []
    with open(path, "r") as fh:
        for line in fh:
            line = line.rstrip()
            if line.startswith(">"):
                if seq_id is not None:
                    yield seq_id, "".join(chunks)
                seq_id = line[1:].split()[0]
                chunks = []
            elif line:
                chunks.append(line.upper())
    if seq_id is not None:
        yield seq_id, "".join(chunks)


@unittest.skipUnless(os.environ.get("DGF_NETWORK") == "1", "downloads from NCBI; set DGF_NETWORK=1")
class TestORFExtractionTable11(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fasta = fetch_genome_fasta(_ECOLI_ACCESSION)
        if cls.fasta is None:
            raise unittest.SkipTest(f"could not fetch {_ECOLI_ACCESSION} (E. coli) from NCBI")
        # One (id, seq) per record; E. coli K-12 is a single chromosome, but multi-contig assemblies work too.
        cls.contigs = list(_stream_fasta_records(str(cls.fasta)))

    def test_genome_loaded(self):
        total = sum(len(seq) for _, seq in self.contigs)
        self.assertGreater(
            total,
            _MIN_GENOME_LEN,
            f"E. coli assembly looked truncated: total length {total}",
        )

    def test_t11_stops_yield_full_orfs(self):
        """ORF extraction with table-11 stops produces a plausible ORF set.

        Validates:
          * minimum ORFs found across both strands (sanity vs ~4500 CDS)
          * every reported span is in-frame (length % 3 == 0)
          * starts are within bounds and < stops
          * a healthy fraction of ORFs are >=300 nt (close to long-CDS scale)
        """
        finder = ORFFinder(
            start_codons=("ATG", "GTG", "TTG"),
            stop_codons=("TAA", "TAG", "TGA"),
            min_len=60,
        )
        n_total, n_long = 0, 0
        for _, seq in self.contigs:
            res = finder.find(seq)
            for scan in (res.forward, res.reverse):
                starts = scan.starts.tolist() if hasattr(scan.starts, "tolist") else list(scan.starts)
                stops = scan.stops.tolist() if hasattr(scan.stops, "tolist") else list(scan.stops)
                self.assertEqual(len(starts), len(stops))
                for s, e in zip(starts, stops):
                    self.assertLess(s, e, "ORF start must precede stop")
                    self.assertGreaterEqual(s, 0)
                    self.assertLessEqual(e, len(seq))
                    self.assertEqual(
                        (e - s) % 3,
                        0,
                        f"ORF [{s},{e}) is not codon-aligned (length {e - s})",
                    )
                    n_total += 1
                    if (e - s) >= 300:
                        n_long += 1
        self.assertGreater(
            n_total,
            _MIN_EXPECTED_ORFS_60NT,
            f"Too few ORFs found: {n_total}; expected > {_MIN_EXPECTED_ORFS_60NT}",
        )
        # Permissive lower bound: at least 5% of the >=60-nt candidates are >=300 nt.
        self.assertGreater(n_long, n_total // 20, f"Suspiciously few long ORFs: {n_long}/{n_total}")

    def test_t11_table_picked_by_classifier(self):
        """Sanity: the classifier still picks T11 on the same genome.

        Tying the ORF-extraction E2E to classifier output ensures both
        code paths (ORFFinder + classifier) stay consistent on the
        canonical T11 reference, catching cross-module regressions.
        """
        from gene_finder.codon_table import classify_fasta

        result = classify_fasta(str(self.fasta))
        self.assertEqual(
            result.best_table,
            11,
            msg=(
                f"E. coli classified as table {result.best_table}; "
                f"long_ratio={result.long_ratio:.3f}, "
                f"tga_rate={result.in_frame_tga_rate:.4f}"
            ),
        )


if __name__ == "__main__":
    unittest.main()
