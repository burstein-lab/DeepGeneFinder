"""Inference post-processing: length-conditional thresholds + genome-wide WIS.

Both passes operate on flat numpy arrays so they can be exercised by tests
without constructing a full ``PredictionOutput``. A parity test checks them
against the C++ implementations.
"""

__all__ = ["apply_length_conditional_threshold", "apply_wis"]


def __getattr__(name):
    """The two passes, imported on first use."""
    if name == "apply_length_conditional_threshold":
        from .length_threshold import apply_length_conditional_threshold

        return apply_length_conditional_threshold
    if name == "apply_wis":
        from .wis import apply_wis

        return apply_wis
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
