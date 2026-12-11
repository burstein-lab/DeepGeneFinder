"""Inference post-processing: length-conditional thresholds + genome-wide WIS.

Both passes operate on flat numpy arrays so they can be exercised by tests
without constructing a full ``PredictionOutput``. A parity test checks them
against the C++ implementations.
"""

from .length_threshold import apply_length_conditional_threshold
from .wis import apply_wis

__all__ = ["apply_length_conditional_threshold", "apply_wis"]
