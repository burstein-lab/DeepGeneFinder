"""Validate that ORFFinder ORFs have correct start/stop codons and frame alignment.

On a synthetic sequence, with the full table-11 codon sets, every ORF found on either strand must satisfy:
    1. Every ORF starts with a valid start codon (translation table 11).
    2. Every ORF ends with a valid stop codon.
    3. Every ORF length is divisible by 3.
"""

import random
import unittest

from gene_finder.preprocess.sequence_encoder import reverse_complement

# Full NCBI translation table 11 codons (as BioPython's CodonTable.unambiguous_dna_by_id[11] lists them): all 7
# start codons, a superset of the finder's default ATG/GTG/TTG.
START_CODONS_TT11 = {"ATG", "GTG", "TTG", "ATA", "ATC", "ATT", "CTG"}
STOP_CODONS_TT11 = {"TAA", "TAG", "TGA"}


def _extract_orf_seq(full_seq: str, start: int, end: int, strand: int) -> str:
    """Extract the ORF nucleotide sequence given half-open [start, end) coords on the forward strand.

    For forward strand (+1): the ORF is seq[start:end].
    For reverse strand (-1): the ORF is reverse_complement(seq[start:end]).
    """
    subseq = full_seq[start:end]
    if strand == -1:
        return reverse_complement(subseq)
    return subseq


def _build_synthetic_sequence(seed: int = 42, length: int = 15000) -> str:
    """Build a synthetic DNA sequence with several embedded ORFs.

    Embeds multiple realistic-looking genes (long ORFs with ATG...codons...TAA, 900-1500 bp)
    at known positions in random DNA background.
    """
    rng = random.Random(seed)
    bases = "ACGT"

    # Start with random background
    seq = [rng.choice(bases) for _ in range(length)]

    # Sense codons (not stop) for filling gene bodies
    sense_codons = []
    for b1 in bases:
        for b2 in bases:
            for b3 in bases:
                codon = b1 + b2 + b3
                if codon not in STOP_CODONS_TT11:
                    sense_codons.append(codon)

    # Embed several genes at various positions in the forward strand
    embedded_genes = [
        # (position, num_codons_in_body): gene = ATG + body_codons + TAA
        (500, 350),  # 500..1556   (1056 bp)
        (2000, 400),  # 2000..3206  (1206 bp)
        (4500, 300),  # 4500..5406  (906 bp)
        (7000, 500),  # 7000..8506  (1506 bp)
        (10000, 350),  # 10000..11056 (1056 bp)
    ]

    for pos, num_body_codons in embedded_genes:
        gene = "ATG"
        for _ in range(num_body_codons):
            gene += rng.choice(sense_codons)
        gene += "TAA"
        # Overwrite background with gene
        for i, base in enumerate(gene):
            if pos + i < length:
                seq[pos + i] = base

    return "".join(seq)


class TestORFCodonValidation(unittest.TestCase):
    """Validate start/stop codons and frame alignment for all ORFs ORFFinder produces."""

    @classmethod
    def setUpClass(cls):
        cls.seq = _build_synthetic_sequence(seed=42, length=15000)

    # ------------------------------------------------------------------ #
    #  ORFFinder with the full TT11 codon sets
    # ------------------------------------------------------------------ #

    def test_orf_start_codons(self):
        """Every ORFFinder ORF must start with a valid start codon (translation table 11)."""
        from gene_finder.preprocess.orf_api import ORFFinder

        finder = ORFFinder(
            start_codons=list(START_CODONS_TT11),
            stop_codons=list(STOP_CODONS_TT11),
            min_len=90,
            max_len=100_000_000,
        )
        results = finder.find(self.seq)

        violations = []
        for strand, scan in [(1, results.forward), (-1, results.reverse)]:
            for start, stop in zip(scan.starts, scan.stops):
                orf_seq = _extract_orf_seq(self.seq, int(start), int(stop), strand)
                first_codon = orf_seq[:3]
                if first_codon not in START_CODONS_TT11:
                    violations.append(f"strand={strand} [{start}:{stop}) first_codon={first_codon}")

        self.assertEqual(
            violations, [], f"{len(violations)} ORFs lack a valid start codon:\n" + "\n".join(violations[:10])
        )

    def test_orf_stop_codons(self):
        """Every ORFFinder ORF must end with a valid stop codon (translation table 11)."""
        from gene_finder.preprocess.orf_api import ORFFinder

        finder = ORFFinder(
            start_codons=list(START_CODONS_TT11),
            stop_codons=list(STOP_CODONS_TT11),
            min_len=90,
            max_len=100_000_000,
        )
        results = finder.find(self.seq)

        violations = []
        for strand, scan in [(1, results.forward), (-1, results.reverse)]:
            for start, stop in zip(scan.starts, scan.stops):
                orf_seq = _extract_orf_seq(self.seq, int(start), int(stop), strand)
                last_codon = orf_seq[-3:]
                if last_codon not in STOP_CODONS_TT11:
                    violations.append(f"strand={strand} [{start}:{stop}) last_codon={last_codon}")

        self.assertEqual(
            violations, [], f"{len(violations)} ORFs lack a valid stop codon:\n" + "\n".join(violations[:10])
        )

    def test_orf_length_divisible_by_3(self):
        """Every ORFFinder ORF length must be divisible by 3."""
        from gene_finder.preprocess.orf_api import ORFFinder

        finder = ORFFinder(
            start_codons=list(START_CODONS_TT11),
            stop_codons=list(STOP_CODONS_TT11),
            min_len=90,
            max_len=100_000_000,
        )
        results = finder.find(self.seq)

        violations = []
        for strand, scan in [(1, results.forward), (-1, results.reverse)]:
            for start, stop in zip(scan.starts, scan.stops):
                length = int(stop) - int(start)
                if length % 3 != 0:
                    violations.append(f"strand={strand} [{start}:{stop}) length={length}")

        self.assertEqual(
            violations, [], f"{len(violations)} ORFs have length not divisible by 3:\n" + "\n".join(violations[:10])
        )

    def test_orfs_found(self):
        """Sanity: ORFFinder must find at least some ORFs on a 15kb sequence."""
        from gene_finder.preprocess.orf_api import ORFFinder

        finder = ORFFinder(
            start_codons=list(START_CODONS_TT11),
            stop_codons=list(STOP_CODONS_TT11),
            min_len=90,
            max_len=100_000_000,
        )
        results = finder.find(self.seq)
        total = results.num_orfs
        self.assertGreater(total, 0, "ORFFinder found zero ORFs on a 15kb synthetic sequence")


if __name__ == "__main__":
    unittest.main()
