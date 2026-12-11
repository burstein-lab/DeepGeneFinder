"""ORF-extraction helpers of the inference pipeline: the ORF backend label (and CuPy only when ``orf_api`` picked
the CUDA finder), per-strand ORF collection and the optional top-K-longest pre-filter."""

import numpy as np

from gene_finder.preprocess.orf_api import ORFFinder


def _get_orf_backend_label() -> str:
    """Return the active ORF extraction backend label for logs/UI."""
    module = ORFFinder.__module__
    return "CPU" if "find_orf_cpu" in module else "GPU"


BACKEND_LABEL = _get_orf_backend_label()

# CuPy is used only when ``orf_api`` actually picked the CUDA ORF finder. CuPy can be importable with no usable GPU
# (``CUDA_VISIBLE_DEVICES=``, no driver): orf_api then falls back to the NumPy finder, and the array code here must too.
if BACKEND_LABEL == "GPU":
    import cupy as cp

    _HAS_CUPY = True
else:
    cp = None
    _HAS_CUPY = False


def to_numpy(arr):
    """Convert a cupy or numpy array to numpy."""
    if hasattr(arr, "get"):  # cupy array
        return arr.get()
    return np.asarray(arr)


def apply_top_k_longest(orf_data: np.ndarray, k: int) -> np.ndarray:
    """Keep only the K longest ORFs per (seq_idx, strand, bio_stop) group.

    bio_stop = stop on + strand, start on - strand. Ties in length are broken by
    lower `start` position for determinism. All ORFs sharing a bio_stop share a
    frame by construction, so we group by three columns, not four.

    Args:
        orf_data: np.ndarray shape (N, 4), columns [seq_idx, start, stop, strand].
        k: keep up to K longest per group.

    Returns:
        Filtered orf_data with same dtype/layout.
    """
    if k <= 0 or len(orf_data) == 0:
        return orf_data
    seq_idx = orf_data[:, 0]
    start = orf_data[:, 1]
    stop = orf_data[:, 2]
    strand = orf_data[:, 3]
    bio_stop = np.where(strand == 1, stop, start)
    length = stop - start
    order = np.lexsort((start, -length, bio_stop, strand, seq_idx))
    sorted_rows = orf_data[order]
    sorted_seq = sorted_rows[:, 0]
    sorted_strand = sorted_rows[:, 3]
    sorted_bio_stop = np.where(sorted_strand == 1, sorted_rows[:, 2], sorted_rows[:, 1])
    group_id = np.empty(len(sorted_rows), dtype=np.int64)
    group_id[0] = 0
    new_group = (
        (sorted_seq[1:] != sorted_seq[:-1])
        | (sorted_strand[1:] != sorted_strand[:-1])
        | (sorted_bio_stop[1:] != sorted_bio_stop[:-1])
    )
    group_id[1:] = np.cumsum(new_group)
    _, first_idx = np.unique(group_id, return_index=True)
    rank_in_group = np.arange(len(sorted_rows)) - first_idx[group_id]
    keep_sorted = rank_in_group < k
    return sorted_rows[keep_sorted]


def process_strand_orfs(starts, stops, strand, offsets, lengths, batch_start, all_orf_batches):
    """Process ORFs from one strand, mapping global to local coords. Returns count of valid ORFs."""
    xp = cp if _HAS_CUPY and hasattr(starts, "__cuda_array_interface__") else np

    if starts.size == 0:
        return 0

    seq_idx = xp.searchsorted(offsets, starts, side="right") - 1
    last_base = stops - 1
    stop_seq_idx = xp.searchsorted(offsets, last_base, side="right") - 1

    valid_mask = seq_idx == stop_seq_idx
    if not bool(valid_mask.any()):
        return 0

    starts = starts[valid_mask]
    stops_ = stops[valid_mask]
    seq_idx = seq_idx[valid_mask]

    local_starts = starts - offsets[seq_idx]
    local_stops = stops_ - offsets[seq_idx]

    in_bounds = (
        (local_starts >= 0) & (local_stops >= 0) & (local_starts < lengths[seq_idx]) & (local_stops <= lengths[seq_idx])
    )
    if not bool(in_bounds.all()):
        local_starts = local_starts[in_bounds]
        local_stops = local_stops[in_bounds]
        seq_idx = seq_idx[in_bounds]

    if local_starts.size:
        frame_ok = ((local_stops - local_starts) % 3) == 0
        if not bool(frame_ok.all()):
            local_starts = local_starts[frame_ok]
            local_stops = local_stops[frame_ok]
            seq_idx = seq_idx[frame_ok]

    if local_starts.size == 0:
        return 0

    np_seq_idx = to_numpy(seq_idx).astype(np.int32, copy=False)
    np_local_starts = to_numpy(local_starts).astype(np.int32, copy=False)
    np_local_stops = to_numpy(local_stops).astype(np.int32, copy=False)
    strand_array = np.full_like(np_seq_idx, strand, dtype=np.int32)

    batch_data = np.stack(
        [batch_start + np_seq_idx, np_local_starts, np_local_stops, strand_array],
        axis=1,
    )
    all_orf_batches.append(batch_data)

    return len(np_seq_idx)
