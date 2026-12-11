"""Exact-match precision / recall / F1 - the single definition shared by every benchmark (`genome_eval`,
`altcode_eval`, `fragment_scoring`, the regression suite), so they can't drift in how they compute P/R/F1.

"Exact match" = a prediction counts as a true positive only if its coordinate tuple is in
the ground-truth set (the caller decides the tuple shape, e.g. ``(start, stop, strand)``).

Also the two protocol steps every benchmark shares before scoring: the length bins of the
length-conditional thresholds (:data:`LEN_EDGES`, :func:`len_bin`) and the per-stop start pick
(:func:`keep_best_per_stop`).
"""

from typing import Dict, Iterable, List, Set, Tuple

# Length-bin edges of the length-conditional thresholds, defined with the thresholds sidecar they are tuned into.
from gene_finder.inference.thresholds_sidecar import LEN_EDGES


def prf_from_counts(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    """Precision, recall, F1 from raw TP/FP/FN counts."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def tp_fp_fn(pred: Set, gt: Set) -> Tuple[int, int, int]:
    """(TP, FP, FN) from a predicted set vs a ground-truth set (exact-match)."""
    tp = len(pred & gt)
    return tp, len(pred - gt), len(gt - pred)


def prf(pred: Set, gt: Set) -> Tuple[float, float, float]:
    """Exact-match precision/recall/F1 from a predicted set vs a ground-truth set."""
    return prf_from_counts(*tp_fp_fn(pred, gt))


def len_bin(length: int) -> int:
    """Length-threshold bin of an ORF length (``stop - start``) under :data:`LEN_EDGES`."""
    return next(i for i in range(len(LEN_EDGES) - 1) if LEN_EDGES[i] <= length < LEN_EDGES[i + 1])


def bio_stop_coord(start: int, stop: int, strand: int) -> int:
    """The biological stop's coordinate: the high coordinate on +, the low coordinate on -."""
    return stop if strand == 1 else start


def bio_start_coord(start: int, stop: int, strand: int) -> int:
    """The biological start's coordinate: the low coordinate on +, the high coordinate on -."""
    return start if strand == 1 else stop


def bio_stop(start: int, stop: int, strand: int) -> Tuple[int, int]:
    """Biological-stop key ``(strand, bio_stop_coord)``."""
    return (strand, bio_stop_coord(start, stop, strand))


def keep_best_per_stop(positions: Iterable, strands: Iterable, scores: Iterable) -> List[Dict]:
    """One row ``{start, stop, strand, score, length}`` per (strand, biological stop): the argmax-score start (the
    first maximum wins ties); rows in first-seen key order. ``positions``: ``(start, stop)`` pairs, forward 0-based
    half-open."""
    best: Dict[Tuple[int, int], Tuple[Tuple[int, int, int], float]] = {}
    for (a, b), strand, v in zip(positions, strands, scores):
        key = bio_stop(a, b, strand)
        if key not in best or v > best[key][1]:
            best[key] = ((int(a), int(b), int(strand)), float(v))
    return [{"start": c[0], "stop": c[1], "strand": c[2], "score": v, "length": c[1] - c[0]} for c, v in best.values()]
