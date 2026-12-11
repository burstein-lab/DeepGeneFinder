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


def _version() -> str:
    """The installed distribution's version; in a source checkout without an install, pyproject.toml's."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("gene-finder")
    except PackageNotFoundError:
        import os
        import re

        pyproject = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pyproject.toml")
        try:
            with open(pyproject) as f:
                m = re.search(r'^version\s*=\s*"([^"]+)"', f.read(), re.M)
            return m.group(1) if m else "unknown"
        except OSError:
            return "unknown"


__version__ = _version()
__getattr__ = make_lazy_getattr(__name__, _SUBMODULES)
