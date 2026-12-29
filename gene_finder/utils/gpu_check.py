"""Diagnostic checks for GPU, CUDA, cupy, and TensorRT availability."""

import logging
import sys

logger = logging.getLogger(__name__)


def check_gpu() -> dict:
    """Check GPU/CUDA/cupy/TensorRT availability and return a status dict.

    Returns:
        Dictionary with keys for each component and their status.
    """
    results = {}

    # --- PyTorch CUDA ---
    try:
        import torch

        results["torch_version"] = torch.__version__
        results["torch_cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            results["torch_cuda_version"] = torch.version.cuda
            results["torch_cudnn_version"] = (
                str(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else None
            )
            results["torch_gpu_count"] = torch.cuda.device_count()
            devices = []
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                devices.append(
                    {
                        "index": i,
                        "name": props.name,
                        "total_memory_gb": round(props.total_memory / 1024**3, 2),
                        "compute_capability": f"{props.major}.{props.minor}",
                    }
                )
            results["torch_gpu_devices"] = devices
        else:
            results["torch_cuda_version"] = None
            results["torch_cudnn_version"] = None
            results["torch_gpu_count"] = 0
            results["torch_gpu_devices"] = []
    except ImportError:
        results["torch_version"] = None
        results["torch_cuda_available"] = False

    # --- CuPy ---
    try:
        import cupy as cp

        results["cupy_version"] = cp.__version__
        results["cupy_cuda_available"] = True
        try:
            results["cupy_cuda_runtime_version"] = cp.cuda.runtime.runtimeGetVersion()
        except Exception:
            results["cupy_cuda_runtime_version"] = None
        # Quick functional test
        try:
            a = cp.array([1, 2, 3])
            _ = int(cp.sum(a))
            results["cupy_functional"] = True
        except Exception as e:
            results["cupy_functional"] = False
            results["cupy_error"] = str(e)
    except ImportError as e:
        results["cupy_version"] = None
        results["cupy_cuda_available"] = False
        results["cupy_functional"] = False
        results["cupy_error"] = str(e)
    except Exception as e:
        results["cupy_version"] = None
        results["cupy_cuda_available"] = False
        results["cupy_functional"] = False
        results["cupy_error"] = str(e)

    # --- ORF Finder backend ---
    try:
        from gene_finder.preprocess.orf_api import ORFFinder

        # Check which backend was actually loaded
        module = ORFFinder.__module__
        if "find_orf_cpu" in module:
            results["orf_backend"] = "cpu"
        else:
            results["orf_backend"] = "gpu"
    except ImportError as e:
        results["orf_backend"] = f"unavailable ({e})"

    # --- TensorRT ---
    try:
        import tensorrt as trt

        results["tensorrt_version"] = trt.__version__
    except ImportError:
        results["tensorrt_version"] = None

    # --- Overall status ---
    results["gpu_ready"] = (
        results.get("torch_cuda_available", False)
        and results.get("cupy_functional", False)
        and results.get("orf_backend") == "gpu"
    )

    return results


def print_gpu_report(results: dict) -> None:
    """Print a formatted GPU diagnostic report."""

    def _status(ok):
        return "OK" if ok else "NOT AVAILABLE"

    print("=" * 60)
    print("  DeepGeneFinder GPU Diagnostic Report")
    print("=" * 60)

    # PyTorch
    print(f"\n  PyTorch:          {results.get('torch_version') or 'not installed'}")
    print(f"  CUDA (PyTorch):   {_status(results.get('torch_cuda_available'))}", end="")
    if results.get("torch_cuda_version"):
        print(f"  (CUDA {results['torch_cuda_version']})", end="")
    print()
    if results.get("torch_cudnn_version"):
        print(f"  cuDNN:            {results['torch_cudnn_version']}")
    if results.get("torch_gpu_devices"):
        for dev in results["torch_gpu_devices"]:
            print(
                f"  GPU {dev['index']}:            {dev['name']} ({dev['total_memory_gb']} GB, sm_{dev['compute_capability']})"
            )
    elif results.get("torch_cuda_available"):
        print("  GPU:              (no devices found)")

    # CuPy
    print(f"\n  CuPy:             {results.get('cupy_version') or 'not installed'}")
    print(f"  CuPy functional:  {_status(results.get('cupy_functional'))}", end="")
    if results.get("cupy_error") and not results.get("cupy_functional"):
        print(f"  ({results['cupy_error']})", end="")
    print()

    # ORF backend
    backend = results.get("orf_backend", "unknown")
    print(f"\n  ORF finder:       {backend}")

    # TensorRT
    trt_ver = results.get("tensorrt_version")
    print(f"  TensorRT:         {trt_ver or 'not installed'}")

    # Overall
    print()
    print("-" * 60)
    if results.get("gpu_ready"):
        print("  Status: GPU inference READY")
    else:
        missing = []
        if not results.get("torch_cuda_available"):
            missing.append("PyTorch CUDA")
        if not results.get("cupy_functional"):
            missing.append("CuPy")
        if results.get("orf_backend") != "gpu":
            missing.append("GPU ORF finder")
        if results.get("torch_cuda_available"):
            # PyTorch sees the GPU: neural scoring runs there; only ORF extraction falls back to NumPy.
            print(f"  Status: GPU scoring, CPU ORF finding (missing: {', '.join(missing)})")
            print('  GPU ORF finding: pip install "deepgenefinder[gpu]"')
        else:
            print(f"  Status: CPU-only mode (missing: {', '.join(missing)})")
    print("=" * 60)


def build_parser():
    """The ``gene-finder check-gpu`` argument parser; built here so the CLI conventions can be tested."""
    import argparse

    from gene_finder.cli_common import finish

    return finish(
        argparse.ArgumentParser(
            prog="gene-finder check-gpu",
            description="Check GPU, CUDA, CuPy and TensorRT availability; exit 0 when the GPU path is ready, "
            "1 otherwise.",
        )
    )


def main(argv=None):
    """CLI entry point for GPU diagnostics."""
    from gene_finder.utils.runtime import configure_logging

    build_parser().parse_args(argv)
    configure_logging(logging.WARNING)
    results = check_gpu()
    print_gpu_report(results)
    sys.exit(0 if results["gpu_ready"] else 1)


if __name__ == "__main__":
    main()
