"""Loss functions: focal and the stop-group listwise loss (``listwise``)."""

# Lazy imports to avoid circular dependencies between sub-packages.


def __getattr__(name):
    import importlib

    _EXPORTS = {
        "FocalLoss": ".focal_loss",
    }
    if name in _EXPORTS:
        mod = importlib.import_module(_EXPORTS[name], __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
