"""Backend-agnostic ORF finder API.

Exports :class:`ORFFinder`, :class:`ORFScanResult`, and :class:`ORFSearchResult`.
Uses the GPU (CuPy) backend when available, otherwise falls back to the CPU
(NumPy) backend transparently.
"""

__all__ = ["ORFFinder", "ORFScanResult", "ORFSearchResult"]


def _require_cuda_device():
    """CuPy can import with no usable GPU (``CUDA_VISIBLE_DEVICES=``, driver gone); the CUDA calls then fail
    only later, mid-run. Probe a device now so that case also takes the CPU fallback."""
    import cupy

    if cupy.cuda.runtime.getDeviceCount() < 1:
        raise RuntimeError("no CUDA device visible")


try:
    _require_cuda_device()
    from gene_finder.preprocess.find_orf import (  # noqa: F401
        ORFFinder,
        ORFScanResult,
        ORFSearchResult,
    )
except Exception as _e:  # noqa: BLE001 - ImportError (no CuPy), CUDA runtime/driver errors, OSError (no libcuda)
    import logging as _logging

    # Expected on a CPU-only machine (CuPy not installed, or no CUDA device visible): INFO. Anything else
    # (driver / runtime / shared-library errors) is a broken CUDA setup worth a WARNING.
    _expected = isinstance(_e, ImportError) or str(_e) == "no CUDA device visible" or "NoDevice" in str(_e)
    _logging.getLogger(__name__).log(
        _logging.INFO if _expected else _logging.WARNING,
        "CuPy GPU backend unavailable (%s), falling back to CPU ORF finder. "
        "Performance will be significantly reduced.",
        _e,
    )
    from gene_finder.preprocess.find_orf_cpu import (  # noqa: F401
        ORFFinder,
        ORFScanResult,
        ORFSearchResult,
    )
