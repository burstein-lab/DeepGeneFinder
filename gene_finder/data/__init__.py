"""Data: ground-truth GFF readers, taxonomy lookups, and the halo candidate caches for training."""

from gene_finder._lazy_imports import make_lazy_getattr

_SUBMODULES = {
    "ground_truth": "gene_finder.data.ground_truth",
    "taxonomy": "gene_finder.data.taxonomy",
    "build_halo_cache": "gene_finder.data.build_halo_cache",
    "merge_halo_cache": "gene_finder.data.merge_halo_cache",
    "partial_fragments": "gene_finder.data.partial_fragments",
}

__getattr__ = make_lazy_getattr(__name__, _SUBMODULES)
