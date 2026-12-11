"""Inference pipeline for gene prediction from FASTA sequences."""

from gene_finder._lazy_imports import make_lazy_getattr

_SUBMODULES = {
    "pipeline": "gene_finder.inference.pipeline",
    "prediction_output": "gene_finder.inference.prediction_output",
    "inference_config": "gene_finder.inference.inference_config",
    "fuse_bn": "gene_finder.inference.export.fuse_bn",
    "export": "gene_finder.inference.export",
}

__getattr__ = make_lazy_getattr(__name__, _SUBMODULES)
