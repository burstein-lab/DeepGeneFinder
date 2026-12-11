"""Length-conditional score threshold filter.

The score distribution of the model is length-dependent: short ORFs cluster
near the operating point, long ORFs sit far above it. A single threshold
therefore either over-calls short or under-calls long. Bucketed thresholds
are the simplest fix; bins live in config so they can be retuned per
checkpoint.
"""

from typing import Sequence, Tuple

import numpy as np


def _bin_arrays(bins: Sequence[Tuple[int, float]]):
    """Validated ``(upper_bounds int64, thresholds float64)`` of a bin list (see
    :func:`apply_length_conditional_threshold`); raises ``ValueError`` on a malformed list."""
    if len(bins) == 0:
        raise ValueError("bins must contain at least one entry")
    for b in bins:
        try:
            _upper, _thr = b
        except (TypeError, ValueError):
            raise ValueError(f"each bin must be a (max_length, threshold) pair, got {b!r}") from None
    upper_bounds = []
    thresholds = []
    prev = None
    for i, (upper, thr) in enumerate(bins):
        is_last = i == len(bins) - 1
        if upper is None:
            if not is_last:
                raise ValueError("only the final bin may have max_length=None")
            value = np.iinfo(np.int64).max
        else:
            value = int(upper)
        if prev is not None and value <= prev:
            raise ValueError(f"bin max_length must be strictly increasing; got {value} after {prev}")
        prev = value
        upper_bounds.append(value)
        thresholds.append(float(thr))

    return np.asarray(upper_bounds, dtype=np.int64), np.asarray(thresholds, dtype=np.float64)


def validate_length_bins(bins: Sequence[Tuple[int, float]]) -> None:
    """Raise ``ValueError`` when ``bins`` is not a valid length-threshold bin list (checked up front by
    ``InferenceConfig``, so a bad ``--length-bins`` fails before a genome is scored)."""
    _bin_arrays(bins)


def apply_length_conditional_threshold(
    scores: np.ndarray,
    lengths: np.ndarray,
    bins: Sequence[Tuple[int, float]],
) -> np.ndarray:
    """Return a boolean keep-mask of shape ``[N]``.

    Args:
        scores: ``[N]`` float array, model class-1 probabilities (or any
            score; the comparison is ``score >= threshold``).
        lengths: ``[N]`` integer array of ORF lengths in bp.
        bins: ordered list of ``(max_length, threshold)`` pairs. The first
            bin matches ``length < max_length``; the last bin is the
            catch-all whatever its ``max_length`` (``None`` by convention):
            ORFs at or above a finite last ``max_length`` use the last bin's
            threshold, as the C++ ``apply_length_conditional_threshold`` does.

    Validation: bins must be non-empty and ``max_length`` strictly increasing
    (with the final entry's ``max_length`` permitted to be ``None``).
    """
    if scores.shape != lengths.shape:
        raise ValueError(f"scores {scores.shape} and lengths {lengths.shape} must match")
    if len(bins) == 0:
        raise ValueError("bins must contain at least one entry")

    upper_arr, thr_arr = _bin_arrays(bins)

    # searchsorted(side="right") returns the first index `j` where
    # length < upper_bounds[j] -- the first bin whose max_length is strictly
    # greater than the length (a length equal to a bin's max_length falls in
    # the next bin). Lengths >= a finite last max_length get j == len(bins):
    # clamp them into the last bin (the C++ backend's catch-all).
    bin_idx = np.minimum(np.searchsorted(upper_arr, lengths, side="right"), len(bins) - 1)
    return scores >= thr_arr[bin_idx]
