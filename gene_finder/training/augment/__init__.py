"""Training-time data augmentations applied inside the forward pass (train mode only).

* ``edge_truncation`` - contig-edge truncation for single-pass up+start GeneModels: a fraction of
  training rows is cut as if the contig began just upstream of the start codon, exactly reproducing
  what inference computes at a real contig 5' edge (``train-two-phase --edge-p``).
"""

from gene_finder._lazy_imports import make_lazy_getattr

_SUBMODULES = {
    "edge_truncation": "gene_finder.training.augment.edge_truncation",
}

__getattr__ = make_lazy_getattr(__name__, _SUBMODULES, swallow_import_errors=True)
