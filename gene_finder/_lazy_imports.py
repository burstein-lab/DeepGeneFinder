"""Shared lazy-import utility for gene_finder sub-packages."""

import importlib
import importlib.util
from typing import Dict


def make_lazy_getattr(
    package_name: str,
    submodules: Dict[str, str],
    swallow_import_errors: bool = False,
):
    """Return a module-level ``__getattr__`` that lazily imports *submodules*.

    Args:
        package_name: The ``__name__`` of the calling package (used in the
            ``AttributeError`` message).
        submodules: Mapping of short name -> fully-qualified module path.
        swallow_import_errors: If ``True``, silently skip submodules that
            fail to import during attribute lookup (useful when optional
            dependencies may be missing).
    """

    def __getattr__(name: str):
        import sys

        # Private / dunder names (__path__, __version__, _foo, ...) are never submodule exports: searching every
        # submodule for them imported torch & co. for a plain hasattr() probe.
        if name.startswith("_"):
            raise AttributeError(f"module {package_name!r} has no attribute {name!r}")

        # Direct submodule access (e.g. gene_finder.data)
        if name in submodules:
            mod = importlib.import_module(submodules[name])
            # Cache in the caller's global namespace so __getattr__ is not
            # invoked again for the same name.
            pkg = sys.modules[package_name]
            setattr(pkg, name, mod)
            return mod
        # A real submodule that is not listed: import it directly instead of searching the listed submodules, which
        # may import an optional dependency (CuPy for preprocess.find_orf) that the caller never needs.
        pkg = sys.modules.get(package_name)
        if "." not in name and getattr(pkg, "__path__", None) is not None:
            try:
                spec = importlib.util.find_spec(f"{package_name}.{name}")
            except (ImportError, ValueError):
                spec = None
            if spec is not None:
                mod = importlib.import_module(f"{package_name}.{name}")
                setattr(pkg, name, mod)
                return mod
        # Attribute lookup across submodules
        for mod_path in submodules.values():
            try:
                mod = importlib.import_module(mod_path)
            except ImportError:
                if swallow_import_errors:
                    continue
                raise
            if hasattr(mod, name):
                val = getattr(mod, name)
                pkg = sys.modules[package_name]
                setattr(pkg, name, val)
                return val
        raise AttributeError(f"module {package_name!r} has no attribute {name!r}")

    return __getattr__
