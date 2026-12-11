"""Model export for the C++/TensorRT engine: BN fusion (``fuse_bn``, also used by PyTorch inference), the
single-pass ONNX/TRT wrappers (``export_single_pass``), the C++-vs-PyTorch fidelity check (``cpp_fidelity``) and the TensorRT exporter
that drives them (``export_tensorrt``; run by ``gene-finder deploy`` and ``gene-finder export-tensorrt``)."""

from gene_finder._lazy_imports import make_lazy_getattr

_SUBMODULES = {
    "export_single_pass": "gene_finder.inference.export.export_single_pass",
    "fuse_bn": "gene_finder.inference.export.fuse_bn",
    "cpp_fidelity": "gene_finder.inference.export.cpp_fidelity",
    "export_tensorrt": "gene_finder.inference.export.export_tensorrt",
}

__getattr__ = make_lazy_getattr(__name__, _SUBMODULES)
