# Lazy imports - heavy dependencies (torch, sklearn, Bio, etc.) are only
# loaded when submodules are actually accessed, not at package import time.
# This keeps `python -m gene_finder` fast and dependency-failure-friendly.

from gene_finder._lazy_imports import make_lazy_getattr

_SUBMODULES = {
    "data": "gene_finder.data",
    "evaluation": "gene_finder.evaluation",
    "inference": "gene_finder.inference",
    "model": "gene_finder.model",
    "preprocess": "gene_finder.preprocess",
    "training": "gene_finder.training",
}


__version__ = "0.2.4"
__getattr__ = make_lazy_getattr(__name__, _SUBMODULES)
