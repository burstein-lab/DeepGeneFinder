"""FASTA loading utilities for the inference pipeline."""

import logging

from gene_finder.preprocess.fasta import iter_fasta_records

logger = logging.getLogger(__name__)


def load_sequences_from_fasta(fasta_path: str) -> tuple:
    """Load sequences and record names from a FASTA file.

    Returns:
        (sequences, names) where sequences is a list of DNA strings
        and names is a list of FASTA record IDs (accession numbers).

    Parsed by :func:`gene_finder.preprocess.fasta.iter_fasta_records` (Biopython's ``"fasta"`` rules, without
    Biopython).
    """
    sequences = []
    names = []
    for name, seq in iter_fasta_records(fasta_path):
        sequences.append(seq)
        names.append(name)

    if not sequences:
        logger.warning(f"No sequences found in {fasta_path}")
    else:
        logger.info(f"Loaded {len(sequences)} sequences from {fasta_path}")

    return sequences, names
