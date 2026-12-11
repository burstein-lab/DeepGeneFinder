"""Preprocessing: ORF finding and DNA sequence encoding via BioEnc."""

from gene_finder._lazy_imports import make_lazy_getattr

# ``find_orf`` (CUDA, imports CuPy) and ``find_orf_cpu`` are not listed: ``orf_api`` exports the same names with the
# backend it picked, so a package-level ``ORFFinder`` never bypasses the CPU fallback and a name lookup never needs
# CuPy. Both stay importable as submodules (``gene_finder.preprocess.find_orf_cpu``).
_SUBMODULES = {
    "orf_api": "gene_finder.preprocess.orf_api",
    "orf_types": "gene_finder.preprocess.orf_types",
    "sequence_encoder": "gene_finder.preprocess.sequence_encoder",
    "codon_features": "gene_finder.preprocess.codon_features",
    "candidate_windows": "gene_finder.preprocess.candidate_windows",
    "fasta": "gene_finder.preprocess.fasta",
    "coding_potential": "gene_finder.preprocess.coding_potential",
}

__getattr__ = make_lazy_getattr(__name__, _SUBMODULES)
