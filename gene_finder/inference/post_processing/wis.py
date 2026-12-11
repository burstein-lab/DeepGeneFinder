"""Genome-wide Weighted Interval Scheduling overlap resolver.

Resolves cross-stop and (by default) cross-strand overlaps in a single ``O(n log n)`` sort + ``O(n)`` DP per
``sequence_id`` group. Cross-strand competition is the default; the per-strand variant (``cross_strand=False``)
is kept for ablations (``wiki/Post-Processing.md``).
"""

from typing import Optional

import numpy as np

# Single source of truth for the WIS overlap budget (60 bp keeps overlapping operon genes); the other callers import
# it (partial_genes.core keeps a frozen copy, pinned by a test).
DEFAULT_WIS_OVERLAP_BUDGET = 60


def _compute_weights(scores: np.ndarray, lengths: np.ndarray, weight_fn: str) -> np.ndarray:
    if weight_fn == "score_x_length":
        return scores * lengths.astype(np.float64)
    if weight_fn == "score":
        return scores.astype(np.float64)
    if weight_fn == "length":
        return lengths.astype(np.float64)
    raise ValueError(f"unknown weight_fn: {weight_fn!r}")


def _wis_dp(weights: np.ndarray, g_min: np.ndarray, g_max: np.ndarray, overlap_budget: int) -> np.ndarray:
    """Solve the WIS DP on a *single* group, returning the kept-mask in
    the input-order (caller passes already-sorted arrays).
    """
    n = weights.shape[0]
    if n == 0:
        return np.zeros(0, dtype=bool)

    # j_arr[i] = largest index j with g_max[j] <= g_min[i] + overlap_budget,
    # subject to j < i. ``side='right'`` then ``-1`` gives the last index
    # whose value is <= (the C++ wis_core.hpp uses the same rule).
    thresholds = g_min + overlap_budget
    j_arr = np.searchsorted(g_max, thresholds, side="right") - 1
    j_arr = np.minimum(j_arr, np.arange(n) - 1)

    dp = np.zeros(n, dtype=np.float64)
    take = np.zeros(n, dtype=bool)
    for i in range(n):
        j = int(j_arr[i])
        with_i = weights[i] + (dp[j] if j >= 0 else 0.0)
        without_i = dp[i - 1] if i > 0 else 0.0
        if with_i > without_i:
            dp[i] = with_i
            take[i] = True
        else:
            dp[i] = without_i

    keep = np.zeros(n, dtype=bool)
    i = n - 1
    while i >= 0:
        if take[i]:
            keep[i] = True
            i = int(j_arr[i])
        else:
            i -= 1
    return keep


def apply_wis(
    starts: np.ndarray,
    stops: np.ndarray,
    scores: np.ndarray,
    sequence_ids: np.ndarray,
    strands: Optional[np.ndarray] = None,
    overlap_budget: int = DEFAULT_WIS_OVERLAP_BUDGET,
    weight_fn: str = "score_x_length",
    cross_strand: bool = True,
) -> np.ndarray:
    """Return a boolean keep-mask of shape ``[N]``.

    Args:
        starts: ``[N]`` int array of genomic start coords (low end).
        stops: ``[N]`` int array of genomic stop coords (high end). Caller
            must ensure ``starts <= stops`` element-wise; ``PredictionOutput``
            stores positions this way already.
        scores: ``[N]`` float array.
        sequence_ids: ``[N]`` int/string array; predictions only compete
            within the same sequence.
        strands: ``[N]`` array (e.g. ``+1`` / ``-1``). Only used when
            ``cross_strand=False``.
        overlap_budget: max permitted overlap (bp) between two kept
            predictions before they're considered conflicting.
        weight_fn: one of ``"score_x_length"``, ``"score"``, ``"length"``.
        cross_strand: when True, all predictions on a sequence compete in
            one DP. When False, each ``(sequence_id, strand)`` is its own
            DP - useful for ablations.
    """
    n = starts.shape[0]
    if n == 0:
        return np.zeros(0, dtype=bool)
    if not (stops.shape == scores.shape == sequence_ids.shape == starts.shape):
        raise ValueError("starts, stops, scores, sequence_ids must have matching shape")
    if not cross_strand and strands is None:
        raise ValueError("strands required when cross_strand=False")

    lengths = stops - starts
    weights = _compute_weights(scores.astype(np.float64), lengths, weight_fn)

    keep_mask = np.zeros(n, dtype=bool)

    # Group membership via one np.unique(return_inverse) + one global sort by (group, stop, start): O(n log n)
    # for any number of contigs. lexsort is stable, so rows tied on (stop, start) keep input order within each
    # group (the tie order the keep-mask depends on; wiki/Post-Processing.md).
    if cross_strand:
        group_keys = sequence_ids
    else:
        # One "seq|strand" string key per row for unique-grouping.
        group_keys = np.array(
            [f"{s}|{int(t)}" for s, t in zip(sequence_ids, strands)],
            dtype=object,
        )

    _, group_inv = np.unique(group_keys, return_inverse=True)
    group_inv = group_inv.reshape(-1)
    order = np.lexsort((starts, stops, group_inv))
    bounds = np.flatnonzero(np.diff(group_inv[order])) + 1
    for sorted_idx in np.split(order, bounds):
        kept_local = _wis_dp(
            weights=weights[sorted_idx],
            g_min=starts[sorted_idx].astype(np.int64),
            g_max=stops[sorted_idx].astype(np.int64),
            overlap_budget=overlap_budget,
        )
        keep_mask[sorted_idx[kept_local]] = True

    return keep_mask
