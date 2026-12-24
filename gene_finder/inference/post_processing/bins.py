"""Length-threshold bin lists, checked without numpy."""

from typing import List, Sequence, Tuple

INT64_MAX = 2**63 - 1


def bin_values(bins: Sequence[Tuple[int, float]]) -> Tuple[List[int], List[float]]:
    """Validated ``(upper_bounds, thresholds)`` of a bin list, the catch-all's ``None`` as :data:`INT64_MAX` (see
    ``length_threshold.apply_length_conditional_threshold``); raises ``ValueError`` on a malformed list."""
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
            value = INT64_MAX
        else:
            value = int(upper)
        if prev is not None and value <= prev:
            raise ValueError(f"bin max_length must be strictly increasing; got {value} after {prev}")
        prev = value
        upper_bounds.append(value)
        thresholds.append(float(thr))
    return upper_bounds, thresholds


def validate_length_bins(bins: Sequence[Tuple[int, float]]) -> None:
    """Raise ``ValueError`` when ``bins`` is not a valid length-threshold bin list (checked up front by
    ``InferenceConfig``, so a bad ``--length-bins`` fails before a genome is scored)."""
    bin_values(bins)
