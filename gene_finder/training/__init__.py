"""Training: the two-phase recipe, losses, edge augmentation, EMA/seeding helpers, and reports."""

from gene_finder._lazy_imports import make_lazy_getattr

# Canonical sub-packages and root-level modules
_SUBMODULES = {
    "augment": "gene_finder.training.augment",
    "common": "gene_finder.training.common",
    "losses": "gene_finder.training.losses",
    "recipes": "gene_finder.training.recipes",
    "reporting": "gene_finder.training.reporting",
}

__getattr__ = make_lazy_getattr(__name__, _SUBMODULES, swallow_import_errors=True)
