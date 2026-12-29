"""The tuned-thresholds sidecar ``<ckpt stem>.thresholds.json``: its length bins, reader and writer.

``gene-finder tune-reranker`` / ``benchmark-genome --save-thresholds`` write it (:func:`save_length_thresholds`);
inference (``GenePredictionPipeline``), the exporter, deploy, ``tune-partial`` and the benchmarks read it through
these helpers. :data:`LEN_EDGES` is the length binning every sidecar is tuned on (``evaluation.metrics`` uses it too).

The one auto-load rule lives in ``GenePredictionPipeline._load_threshold_sidecar``.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple

__all__ = [
    "LEN_EDGES",
    "gbm_tuning_mismatch",
    "gbm_tuning_rule",
    "has_gbm_bins",
    "load_bins_by_index",
    "load_checked_bins",
    "load_gbm_tuning_rule",
    "load_length_threshold_bins",
    "save_length_thresholds",
    "thr_to_length_bins",
    "thresholds_sidecar_path",
]

# Length-bin edges for length-conditional thresholds: bin i = [LEN_EDGES[i], LEN_EDGES[i+1]) nt (ORF length).
LEN_EDGES = [0, 150, 240, 360, 600, 10**9]


def thresholds_sidecar_path(ckpt_path: str) -> str:
    """The tuned-thresholds sidecar path for a checkpoint (``<ckpt stem>.thresholds.json``) - the single
    convention that ``gene-finder tune-reranker`` (or ``benchmark-genome --save-thresholds``) writes and inference /
    export / the benchmarks auto-load."""
    return os.path.splitext(ckpt_path)[0] + ".thresholds.json"


def load_length_threshold_bins(path: str, gbm: bool = False) -> List[Tuple]:
    """Load a thresholds JSON (from save_length_thresholds / --save-thresholds) into the
    InferenceConfig.length_threshold_bins format: [(max_length, threshold), ...] with None for the last bin.
    With ``gbm=True``, return the GBM-tuned set (``length_threshold_bins_gbm``) when present, else the plain set."""
    with open(path) as f:
        d = json.load(f)
    key = "length_threshold_bins_gbm" if gbm and "length_threshold_bins_gbm" in d else "length_threshold_bins"
    return [(None if u is None else int(u), float(t)) for u, t in d[key]]


def load_checked_bins(path: str, gbm: bool = False) -> List[Tuple]:
    """:func:`load_length_threshold_bins`, refusing a file whose bin count differs from :data:`LEN_EDGES`'s.

    The tuners key thresholds by bin index, so a loaded sidecar must share the current binning; a count mismatch
    means it was tuned against different edges (``ValueError``)."""
    bins = load_length_threshold_bins(path, gbm=gbm)
    if len(bins) != len(LEN_EDGES) - 1:
        raise ValueError(
            f"{path} has {len(bins)} bins but LEN_EDGES defines {len(LEN_EDGES) - 1}; "
            "re-tune the sidecar for the current length bins."
        )
    return bins


def load_bins_by_index(path: str, gbm: bool = False) -> Dict[int, float]:
    """A sidecar's thresholds as ``{bin_index: threshold}`` (the tuners' form), via :func:`load_checked_bins`."""
    return {i: t for i, (_u, t) in enumerate(load_checked_bins(path, gbm=gbm))}


# --------------------------------------------------------------------------------------------- write side
def thr_to_length_bins(thr_by_bin: Dict[int, float]) -> List[Tuple]:
    """Convert tune_length_cond's {bin_index: threshold} into InferenceConfig.length_threshold_bins:
    a list of (max_length, threshold) with the final bin's max_length = None (catch-all). Bin i covers
    [LEN_EDGES[i], LEN_EDGES[i+1]) nt, so its upper bound is LEN_EDGES[i+1] (None for the last)."""
    n = len(LEN_EDGES) - 1
    return [(None if i == n - 1 else int(LEN_EDGES[i + 1]), round(float(thr_by_bin[i]), 4)) for i in range(n)]


def save_length_thresholds(
    path: str,
    thr_by_bin: Dict[int, float],
    macro_f1=None,
    n_tune=None,
    n_eval=None,
    thr_by_bin_gbm: Optional[Dict[int, float]] = None,
    macro_f1_gbm=None,
    gbm_tuning: Optional[Dict] = None,
) -> None:
    """Persist tuned per-length-bin thresholds as a deployable JSON (drop-in for
    InferenceConfig.length_threshold_bins). See load_length_threshold_bins.

    ``thr_by_bin_gbm`` (optional): a SECOND bin set tuned on the GBM-reranked score, stored under
    ``length_threshold_bins_gbm``. Inference picks it when the GBM re-ranker is enabled; the plain
    ``length_threshold_bins`` stays the without-GBM default.

    ``gbm_tuning`` (optional, with ``thr_by_bin_gbm``): the rule that decided which contigs the GBM bins were
    tuned on (see :func:`gbm_tuning_rule`), stored under ``gbm_tuning`` so inference can warn when its own
    rule differs (:func:`gbm_tuning_mismatch`)."""
    bins = thr_to_length_bins(thr_by_bin)
    payload: Dict = {"len_edges": LEN_EDGES, "length_threshold_bins": bins}
    if macro_f1 is not None:
        payload["macro_f1"] = round(float(macro_f1), 4)
    if n_tune is not None:
        payload["n_tune"] = int(n_tune)
    if n_eval is not None:
        payload["n_eval"] = int(n_eval)
    if thr_by_bin_gbm is not None:
        payload["length_threshold_bins_gbm"] = thr_to_length_bins(thr_by_bin_gbm)
        if macro_f1_gbm is not None:
            payload["macro_f1_gbm"] = round(float(macro_f1_gbm), 4)
        if gbm_tuning is not None:
            payload["gbm_tuning"] = dict(gbm_tuning)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def gbm_tuning_rule(auto_gbm_min_len, **extra) -> Dict:
    """The rule that decides which contigs the GBM length bins are tuned on, as stored in the thresholds sidecar
    (``gbm_tuning``). ``auto_gbm_min_len``: contigs shorter than this were not re-ranked (gated with the plain
    bins) while the GBM bins were tuned; 0 (or None) = every contig was re-ranked. ``min_contig``: contigs shorter
    than this were left out of tuning altogether."""
    from gene_finder.preprocess.candidate_windows import MIN_CONTIG

    rule = {"auto_gbm_min_len": int(auto_gbm_min_len or 0), "min_contig": int(MIN_CONTIG)}
    rule.update(extra)
    return rule


def load_gbm_tuning_rule(path: str):
    """The ``gbm_tuning`` record of a thresholds JSON, or None (no file, or no record: the contig rule is then
    not checked)."""
    try:
        with open(path) as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None
    rule = d.get("gbm_tuning") if isinstance(d, dict) else None
    return rule if isinstance(rule, dict) else None


def gbm_tuning_mismatch(rule, auto_gbm: bool, auto_gbm_min_len: int, orf_min=None, orf_max=None):
    """Compare a stored ``gbm_tuning`` rule with the runtime one. Returns a human-readable description of
    every difference ('' when they agree or ``rule`` is None).

    Two things have to match for the stored bins to mean what they did when they were tuned: which contigs
    are re-ranked (every contig, or those >= ``auto_gbm_min_len`` when ``auto_gbm`` is on), and the ORF
    length window scored, ``orf_min`` / ``orf_max`` - bins tuned over 90 bp ORFs say nothing about a 60 bp
    one, and either end of the window changes the candidates the bins were fitted on.
    """
    if not rule:
        return ""
    problems = []
    runtime_min = int(auto_gbm_min_len or 0) if auto_gbm else 0
    tuned_min = rule.get("auto_gbm_min_len")

    def _desc(v):
        return "every contig" if v <= 0 else f"contigs >= {v:,} bp"

    if tuned_min is not None and int(tuned_min) != runtime_min:
        problems.append(
            f"GBM length bins were tuned with {_desc(int(tuned_min))} re-ranked, but inference re-ranks "
            f"{_desc(runtime_min)} (auto_gbm={bool(auto_gbm)}, auto_gbm_min_len={auto_gbm_min_len:,})"
        )
    for end, runtime, key, flag, word in (
        ("shortest", orf_min, "orf_min", "--orf-min", ">="),
        ("longest", orf_max, "orf_max", "--orf-max", "<="),
    ):
        tuned = rule.get(key)
        if runtime is not None and tuned is not None and int(tuned) != int(runtime):
            problems.append(
                f"the thresholds were tuned over ORFs {word} {int(tuned):,} bp, but inference scores ORFs "
                f"{word} {int(runtime):,} bp ({flag}), so the {end}-ORF bin was not fitted on this range"
            )
    return "; ".join(problems)


def has_gbm_bins(path: str) -> bool:
    """True when ``path`` is an existing thresholds JSON carrying re-ranker bins / a ``gbm_tuning`` record."""
    try:
        with open(path) as f:
            d: Dict = json.load(f)
    except (OSError, ValueError):
        return False
    return isinstance(d, dict) and ("length_threshold_bins_gbm" in d or "gbm_tuning" in d)
