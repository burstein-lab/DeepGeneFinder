"""``predict --partial-genes``: the glue between :class:`GenePredictionPipeline` and the partial-gene caller.

The pipeline hands over, per FASTA file,

* the per-stop argmax survivors of the complete candidates with their RAW network scores (snapshotted before the
  GBM re-ranker may rewrite them) -> the partial-gene step's ``C`` rows;
* the engine's final complete calls (after re-rank / WIS / length thresholds) -> the complete calls of re-ranked
  contigs (other locked contigs recompute them from the ``C`` rows);
* the scored 3'-open candidates -> best start per (contig, strand, frame-aligned 3' edge) -> ``P3`` rows;

and gets back a :class:`PartialGenesOutput` whose ``to_dataframe()`` is the usual prediction schema plus a
``partial`` column (Prodigal ``partial=XY``: ``00`` complete, ``10`` / ``01`` / ``11`` open ends in forward
coordinates). Row order mirrors the C++ engine (``dgf_infer --partial-genes``): contigs in input order; within a
contig the partial-gene output order with C rows in the engine's canonical order (strand -/+, stop, start), so the writers
produce byte-identical files for identical calls.
"""

from __future__ import annotations

import dataclasses
import logging
import os
from typing import Dict, List, Optional, Sequence

import numpy as np

from .assets import DEFAULT_BUNDLE_NAME, PartialGeneBundle, bundle_path_for_checkpoint
from .core import KIND_COMPLETE, MINLEN, PartialCall, PartialGeneCaller, _stop_key, as_rows

logger = logging.getLogger(__name__)


class PartialGenesBundleNotFoundError(FileNotFoundError):
    """The partial-gene assets were not found (a user error: ``predict`` reports it without a traceback)."""


class PartialGenesConfigError(ValueError):
    """The inference configuration is not one the partial-gene bundle was fitted under (a user error), or its
    files cannot be used."""


# With ``partial_genes=None`` these turn partial genes off, with this warning, instead of ending the run.
UNAVAILABLE = (PartialGenesBundleNotFoundError, PartialGenesConfigError)
OFF_WARNING = "Partial genes are off, complete genes only (--no-partial-genes: without this warning): %s"


def resolve_bundle_path(path: Optional[str], ckpt_path: Optional[str]) -> str:
    """``path`` (a bundle JSON, or a directory holding ``v3_bundle.json``), else the checkpoint's asset directory
    ``<ckpt stem>.partial/v3_bundle.json``."""
    if path:
        cand = os.path.join(path, DEFAULT_BUNDLE_NAME) if os.path.isdir(path) else path
    elif ckpt_path:
        cand = bundle_path_for_checkpoint(ckpt_path)
    else:
        cand = None
    if cand and os.path.exists(cand):
        return cand
    raise PartialGenesBundleNotFoundError(
        "partial genes need the model's partial-gene assets (v3_bundle.json + v3_hexamer.bin, built by `gene-finder "
        f"tune-partial`); not found: {cand or '<no checkpoint path>'} -- pass their directory or bundle JSON with "
        "--partial-genes-bundle (InferenceConfig.partial_genes_bundle)"
    )


def load_bundle(path: str) -> PartialGeneBundle:
    """``PartialGeneBundle.load``; damaged or unreadable files are a :class:`PartialGenesConfigError`."""
    try:
        return PartialGeneBundle.load(path)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as e:
        raise PartialGenesConfigError(f"partial genes: cannot use the assets {path}: {type(e).__name__}: {e}") from e


def check_config(cfg, bundle: PartialGeneBundle) -> None:
    """Refuse configurations the bundle was not fitted under (mirrors the C++ engine's checks)."""
    problems = []
    if not cfg.length_threshold_enabled:
        problems.append("length-conditional thresholds must be on")
    elif not bundle.check_length_thresholds(cfg.length_threshold_bins):
        problems.append(
            f"length_threshold_bins {cfg.length_threshold_bins} != the bundle's thresholds {bundle.thr_bins} "
            f"(bin edges {bundle.length_edges}, last bin open-ended)"
        )
    if not cfg.max_score_per_stop_frame:
        problems.append("the per-stop argmax (max_score_per_stop_frame) must be on")
    # the ORF length window shapes the C rows and the 3'-open features: min = the bundle's MINLEN, max >= the default
    # (a larger max only adds complete ORFs longer than the default -- giant genes, none in the fitting data -- so it
    # is accepted, as by the C++ engine's -M)
    minlen = int(bundle.constants.get("MINLEN", MINLEN))
    default_max = _default_orf_valid_length(cfg)[1]
    win = None if cfg.orf_valid_length is None else tuple(int(x) for x in cfg.orf_valid_length)
    if win is None or win[0] != minlen or win[1] < default_max:
        problems.append(
            f"orf_valid_length must be ({minlen}, >= {default_max}) (got {cfg.orf_valid_length}; "
            f"default ({minlen}, {default_max}))"
        )
    if cfg.top_k_per_stop_frame:
        problems.append("top_k_per_stop_frame must be 0")
    if not cfg.wis_enabled or not cfg.wis_cross_strand or cfg.wis_weight_fn != "score_x_length":
        problems.append("WIS must be on, cross-strand, weight score_x_length")
    budget = int(bundle.constants.get("WIS_BUDGET", 60))
    if int(cfg.wis_overlap_budget) != budget:
        problems.append(f"wis_overlap_budget must be {budget}")
    if problems:
        raise PartialGenesConfigError("partial genes: incompatible inference configuration: " + "; ".join(problems))
    base = bundle.base_model
    if base and cfg.ckpt_path and base not in os.path.basename(str(cfg.ckpt_path)):
        logger.warning("partial genes: the bundle was fitted for %r, the checkpoint is %s", base, cfg.ckpt_path)


def _default_orf_valid_length(cfg):
    """``cfg``'s dataclass default for ``orf_valid_length`` (the C++ engine's default min/max ORF length)."""
    return next(f.default for f in dataclasses.fields(cfg) if f.name == "orf_valid_length")


class PartialGenesOutput:
    """Final calls of a ``--partial-genes`` run (complete + partial), in output order."""

    def __init__(
        self,
        names: Sequence[str],
        seq_index,
        starts,
        stops,
        strands,
        frames,
        scores,
        partial,
        kinds,
        info: Optional[Dict] = None,
    ):
        self.sequence_names = np.asarray(names, dtype=object)
        self.sequence_ids = np.asarray(seq_index, dtype=np.int64)
        self.starts = np.asarray(starts, dtype=np.int64)
        self.stops = np.asarray(stops, dtype=np.int64)
        self.strands = np.asarray(strands, dtype=np.int8)
        self.frames = np.asarray(frames, dtype=np.int8)
        self.scores = np.asarray(scores, dtype=np.float32)
        self.partial = np.asarray(partial, dtype=object)
        self.kinds = np.asarray(kinds, dtype=object)
        self.info = info or {}

    def __len__(self) -> int:
        return len(self.starts)

    def __bool__(self) -> bool:
        return len(self) > 0

    def to_dataframe(self):
        """Unified prediction schema (``sequence_id, start, stop, strand, frame, score, length``) + ``partial``."""
        import pandas as pd

        return pd.DataFrame(
            {
                "sequence_id": pd.array(self.sequence_names.astype(str), dtype="string"),
                "start": self.starts.astype(np.int32),
                "stop": self.stops.astype(np.int32),
                "strand": pd.array(np.where(self.strands == 1, "+", "-"), dtype="string"),
                "frame": self.frames.astype(np.int8),
                "score": self.scores.astype(np.float32),
                "length": (self.stops - self.starts).astype(np.int32),
                "partial": pd.array(self.partial.astype(str), dtype="string"),
            }
        )

    def summary(self) -> Dict:
        from collections import Counter

        return dict(n_calls=len(self), kinds=dict(Counter(self.kinds.tolist())), **self.info)


def best_open3_rows(cand_rows: np.ndarray, scores: np.ndarray, n_seqs: int) -> List[np.ndarray]:
    """``P3`` rows per sequence: the best start per (sequence, strand, frame-aligned 3' edge) by raw score.

    ``cand_rows``: (N, 4) ``[seq, start, edge, strand]`` in enumeration order (strand +/-, frame 0..2, from the 3'
    edge inwards, as :func:`.candidates.open3_candidates`); ``scores``: their raw scores (NaN = not scored). Ties keep
    the first candidate (the one nearest the edge); rows come out in key first-seen order (the C++ order)."""
    best: Dict[tuple, tuple] = {}
    for (si, a, b, st), v in zip(cand_rows.tolist(), scores.tolist()):
        if v != v:  # not scored
            continue
        key = (si, st, _stop_key(a, b, st))
        if key not in best or v > best[key][1]:
            best[key] = ((a, b, st), v)
    per: List[list] = [[] for _ in range(n_seqs)]
    for (si, _st, _e), ((a, b, st), v) in best.items():
        per[si].append((a, b, st, v))
    return [as_rows(p) for p in per]


def _canonical(rows: np.ndarray) -> np.ndarray:
    """Engine canonical order within a contig: strand (-1 first), stop, start."""
    if len(rows) < 2:
        return np.arange(len(rows))
    return np.lexsort((rows[:, 0], rows[:, 1], rows[:, 2]))


def call_partial_genes(
    caller: PartialGeneCaller,
    sequences: Sequence[str],
    names: Sequence[str],
    c_rows: Dict[str, np.ndarray],
    engine_rows: Dict[str, np.ndarray],
    open3_rows: np.ndarray,
    open3_scores: np.ndarray,
    table,
    reranked: Optional[np.ndarray] = None,
    chunk: int = 4096,
) -> PartialGenesOutput:
    """Run the partial-gene step over every contig of one input file.

    ``c_rows`` / ``engine_rows``: dicts of flat arrays ``seq, start, stop, strand, score`` (argmax survivors with raw
    float32 scores / the engine's final complete calls with their final scores; only the re-ranked contigs' are
    used). ``table``: the NCBI table, or one per sequence. ``reranked``: per-sequence bool."""
    n_seqs = len(sequences)
    reranked = np.zeros(n_seqs, bool) if reranked is None else np.asarray(reranked, bool)

    def per_seq(d):
        out = [np.zeros((0, 4)) for _ in range(n_seqs)]
        if d is None or not len(d["seq"]):
            return out
        seq = np.asarray(d["seq"], np.int64)
        R = np.column_stack(
            [
                np.asarray(d["start"], np.float64),
                np.asarray(d["stop"], np.float64),
                np.asarray(d["strand"], np.float64),
                np.asarray(d["score"], np.float32).astype(np.float64),
            ]
        )
        order = np.argsort(seq, kind="stable")
        bounds = np.flatnonzero(np.diff(seq[order])) + 1
        for grp in np.split(order, bounds):
            if len(grp):
                rows = R[grp]
                out[int(seq[grp[0]])] = rows[_canonical(rows)]
        return out

    C = per_seq(c_rows)
    E = per_seq(engine_rows)
    P3 = best_open3_rows(np.asarray(open3_rows, np.int64).reshape(-1, 4), np.asarray(open3_scores, np.float64), n_seqs)
    tables = np.broadcast_to(np.asarray(table, np.int64), (n_seqs,)).tolist()
    unsupported = [t for t in sorted(set(tables)) if not caller.supports_table(t)]
    for t in unsupported:
        logger.warning("partial genes: genetic code %s is not supported by the bundle; complete calls only", t)
    S, IX, A, B, ST, FR, SC, PA, K = [], [], [], [], [], [], [], [], []
    stats = dict(lock_contigs=0, changed_contigs=0)
    for lo in range(0, n_seqs, chunk):
        idx = list(range(lo, min(n_seqs, lo + chunk)))
        # Only a re-ranked contig hands the partial-gene step the engine's complete calls (re-ranked scores + GBM bins); elsewhere the
        # engine's calls are v0 of the raw rows, which the step recomputes exactly (raw float32 scores, as the C++
        # engine writes them -- the Python re-ranker pass would otherwise round-trip untouched scores via logits).
        items = [
            dict(
                seq=sequences[i],
                C=C[i],
                P3=P3[i],
                table=tables[i],
                engine_complete=(
                    [(int(r[0]), int(r[1]), int(r[2]), float(np.float32(r[3]))) for r in E[i]] if reranked[i] else None
                ),
                reranked=bool(reranked[i]),
            )
            for i in idx
        ]
        for i, (calls, det) in zip(idx, caller.call_many(items)):
            stats["lock_contigs"] += bool(det.get("lock"))
            stats["changed_contigs"] += bool(det.get("changed"))
            n = len(sequences[i])
            for c in calls:
                S.append(names[i])
                IX.append(i)
                A.append(c.start)
                B.append(c.stop)
                ST.append(c.strand)
                FR.append(c.frame(n))
                SC.append(c.score)
                PA.append(c.partial)
                K.append(c.kind)
    codes = sorted(set(tables))
    stats["genetic_code"] = int(table) if np.ndim(table) == 0 else {t: tables.count(t) for t in codes}
    stats["supported"] = not unsupported
    return PartialGenesOutput(S, IX, A, B, ST, FR, SC, PA, K, info=stats)


__all__ = [
    "PartialGenesOutput",
    "call_partial_genes",
    "best_open3_rows",
    "PartialGenesBundleNotFoundError",
    "PartialGenesConfigError",
    "check_config",
    "resolve_bundle_path",
    "PartialCall",
    "KIND_COMPLETE",
]
