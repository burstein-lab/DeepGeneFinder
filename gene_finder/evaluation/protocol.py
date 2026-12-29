"""The genome-benchmark protocol steps shared by every benchmark and tuning tool.

``benchmark-genome`` (:mod:`.genome_eval`), ``benchmark-altcode``, ``tune-reranker``, ``tune-partial``,
``train-two-phase``'s held-out evaluation and the C++ fidelity check share these steps (each uses the ones it needs):

1. list the genomes of a directory (:func:`genome_files`: sorted ``*.fasta``);
2. read each FASTA record's RefSeq ground truth (:func:`gt_by_record`: a call matches only its own contig's genes);
3. score every candidate ORF of a contig through the shared inference core (:func:`build_pipeline` +
   :func:`score_contig`: the same scoring path as ``predict``; table 11, or 4/25 for ``benchmark-altcode``) and keep
   one start per biological stop;
4. de-overlap the per-stop rows with WIS per contig (:func:`wis_keep` / :func:`wis_survivors`).

:func:`iter_annotated_genomes` + :func:`iter_scored_contigs` are steps 1-3 as one loop (genomes with a GFF, contigs
>= ``MIN_CONTIG`` with candidates, in file order); each tool keeps only its own collect step.

The thresholds sidecar these tools write and read is :mod:`gene_finder.inference.thresholds_sidecar`; the length
bins, P/R/F1 and keep-best-per-stop step are :mod:`.metrics`.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from gene_finder.data.ground_truth import gff_or_warn, ground_truth_for_record, load_ground_truth_by_seqid
from gene_finder.evaluation.metrics import keep_best_per_stop
from gene_finder.inference.inference_config import InferenceConfig
from gene_finder.inference.pipeline import GenePredictionPipeline
from gene_finder.inference.post_processing.wis import DEFAULT_WIS_OVERLAP_BUDGET, apply_wis
from gene_finder.preprocess.candidate_windows import MIN_CONTIG, MINLEN, enumerate_candidates
from gene_finder.preprocess.fasta import list_genomes, read_fasta

# The longest ORF the shipped configuration scores, so a pipeline built with ``orf_min`` keeps the same ceiling.
ORF_MAX = InferenceConfig.__dataclass_fields__["orf_valid_length"].default[1]

__all__ = [
    "build_pipeline",
    "contig_candidates",
    "contig_logits",
    "genome_files",
    "gt_by_record",
    "iter_annotated_genomes",
    "iter_scored_contigs",
    "score_contig",
    "wis_keep",
    "wis_survivors",
]

logger = logging.getLogger(__name__)


def genome_files(d: str) -> List[str]:
    """The genomes of a benchmark directory: its ``*.fasta`` files, sorted (``<stem>.gff`` is the ground truth)."""
    return list_genomes(d, ".fasta")


def gt_by_record(fasta_path: str, gff_path: str, gt_opts: Optional[Dict] = None) -> Dict[str, set]:
    """RefSeq GFF CDS per FASTA record: ``{record_id: {(start0, stop, strand)}}`` for every record of
    ``fasta_path``. Calls are matched against their own record's genes only (pooling the GFF over all
    seqids let a call on one contig match a gene at the same coordinates on another). ``gt_opts``: the opt-in
    ``exclude_pseudo`` / ``merge_segments`` of :func:`~gene_finder.data.ground_truth.read_gff_genes`
    (default: every CDS line is a gene)."""
    ids = list(read_fasta(fasta_path))
    by_seq = load_ground_truth_by_seqid(gff_path, "gff", **(gt_opts or {}))
    if len(by_seq) > 1 and not any(k in by_seq for rid in ids for k in (rid, (rid.split() or [rid])[0])):
        logger.warning(
            f"{gff_path}: none of its seqids ({', '.join(sorted(map(str, by_seq))[:3])}, ...) names a record of "
            f"{fasta_path} ({', '.join(ids[:3])}, ...): every record gets empty ground truth"
        )
    return {rid: ground_truth_for_record(by_seq, rid, ids) for rid in ids}


def build_pipeline(
    model, dev, precision: str = "fp16", orf_min: int | None = None, orf_max: int | None = None
) -> GenePredictionPipeline:
    """Wrap an in-memory ``GeneModel`` for benchmark scoring (provides the loaded model +
    device to :func:`score_contig`).

    The benchmark does its own keep-best-per-stop + WIS + length-conditional tuning, so the
    pipeline is configured as a bare scorer (no thresholding / NMS / pre-scoring filter).
    ``precision`` is the autocast dtype on GPU (fp16 by default); pass ``"fp32"`` for a deterministic parity check
    (true fp32: TF32 tensor-core math is off, so it is a valid reference for the C++ fidelity check).

    ``orf_min`` / ``orf_max`` set the ORF length window enumerated and scored (defaults: the enumeration
    floor, 90 bp, and 100,000 bp), so a tuning run can reach ORFs the shipped bins never saw. Giving neither
    keeps the bare scorer, with no length window at all.
    """
    cfg = InferenceConfig(
        device=str(dev),
        precision=precision,
        use_tensor_cores=precision != "fp32",
        tqdm_bar=False,
        orf_valid_length=(
            None if orf_min is None and orf_max is None else (int(orf_min or MINLEN), int(orf_max or ORF_MAX))
        ),
        max_score_per_stop_frame=False,
        top_k_per_stop_frame=0,
        genetic_code=11,
    )
    return GenePredictionPipeline(cfg=cfg, model=model)


def contig_candidates(seq: str, table: int = 11, min_len: int = MINLEN) -> List[Tuple[int, int, int]]:
    """Every ``(start, stop, strand)`` candidate ORF >= ``min_len`` of a contig (forward 0-based half-open) under NCBI
    ``table``: table 11 = the ORF finder's defaults (stops TAA/TAG/TGA), 4/25 = their own codon sets
    (``start_set_for`` / ``stop_set_for``: TGA reads through)."""
    if int(table) == 11:
        return enumerate_candidates(seq, min_len)
    from gene_finder.codon_table.classifier import start_set_for, stop_set_for

    t = int(table)
    return enumerate_candidates(seq, min_len, start_codons=start_set_for(t), stop_codons=stop_set_for(t))


def contig_logits(pipeline: GenePredictionPipeline, seq: str, table: int = 11):
    """Raw scores of every candidate of a contig (:func:`contig_candidates`) through the shared inference core:
    ``(logits, positions, strands)`` (logits ``(n, 2)``, positions ``(n, 2)`` start/stop, strands ``(n,)``), or
    ``None`` when the contig has no candidate.

    The candidates go to :meth:`GenePredictionPipeline.score_candidates` as precomputed ``orf_data``, so scoring
    takes the **exact same path as ``predict``**: the memory-bounded single-pass scorer (``_score_single_pass`` ->
    ``score_orfs_single_pass_streamed``), which encodes the upstream map in budget-bounded segments (multi-Mb
    chromosomes are amortized without materializing a whole-contig ``(L, C)`` map).

    The enumeration floor follows the pipeline's own ORF window (``cfg.orf_valid_length``), so a pipeline
    built with a lowered ``orf_min`` really does score the shorter ORFs rather than silently keeping 90 bp."""
    window = pipeline.cfg.orf_valid_length
    cands = contig_candidates(seq, table, min_len=window[0] if window else MINLEN)
    if window:
        cands = [c for c in cands if abs(c[1] - c[0]) + 1 <= window[1]]
    if not cands:
        return None
    orf_data = np.array([[0, a, b, strand] for (a, b, strand) in cands], dtype=np.int64)
    logits, positions, _seq_ids, strands, _frames, _ns = pipeline.score_candidates([seq], orf_data=orf_data)
    if logits is None or len(positions) == 0:
        return None
    return logits, positions, strands


@torch.inference_mode()
def score_contig(pipeline: GenePredictionPipeline, seq: str, table: int = 11) -> Optional[List[Dict]]:
    """Score all candidate ORFs of a contig (:func:`contig_logits`) and keep one start per (strand, biological stop)
    by argmax (:func:`~gene_finder.evaluation.metrics.keep_best_per_stop`). Returns a list of dicts
    ``{start, stop, strand, score, length}``, or ``None`` when the contig has no candidate."""
    out = contig_logits(pipeline, seq, table)
    if out is None:
        return None
    logits, positions, strands = out
    sc = torch.softmax(logits.float(), dim=1)[:, 1].numpy()
    return keep_best_per_stop(positions.tolist(), strands.tolist(), sc)


def iter_annotated_genomes(files, gt_opts: Optional[Dict] = None, log: Optional[logging.Logger] = None):
    """Yield ``(gi, fasta, gt_rec)`` for each ``(gi, fasta)`` of ``files`` that has a ground-truth GFF
    (``<stem>.gff``; a genome without one is skipped with a warning on ``log``). ``gt_rec``: :func:`gt_by_record`."""
    for gi, fa in files:
        gff = gff_or_warn(fa, log)
        if gff is None:
            continue
        yield gi, fa, gt_by_record(fa, gff, gt_opts)


def iter_scored_contigs(
    pipeline: GenePredictionPipeline, fasta: str, min_contig: int = MIN_CONTIG, table: int = 11, scorer=None
):
    """Yield ``(ci, record_id, seq, scored)`` for each record of ``fasta`` (``ci``: its index in the file) at least
    ``min_contig`` long whose candidates score: ``scored`` = ``scorer(pipeline, seq, table)``, by default
    :func:`score_contig` (per-stop rows; :func:`contig_logits` for the raw candidates). Records without a candidate
    are skipped."""
    scorer = score_contig if scorer is None else scorer
    for ci, (rid, seq) in enumerate(read_fasta(fasta).items()):
        if len(seq) < min_contig:
            continue
        scored = scorer(pipeline, seq, table)
        if not scored:
            continue
        yield ci, rid, seq, scored


def wis_survivors(rows: List[Dict], contig: int = 0, overlap_budget: int = DEFAULT_WIS_OVERLAP_BUDGET) -> List[Dict]:
    """The rows of one contig that survive :func:`wis_keep` (each row's ``contig`` set to ``contig``), in order."""
    for r in rows:
        r["contig"] = contig
    return [r for r, k in zip(rows, wis_keep(rows, overlap_budget)) if k]


def wis_keep(rows, overlap_budget: int = DEFAULT_WIS_OVERLAP_BUDGET) -> np.ndarray:
    """WIS de-overlap per contig (cross-strand, ``score_x_length``). rows: dicts with start/stop/strand/score and
    ``contig`` (the WIS group; 0 when absent). Returns the keep mask, aligned with ``rows``."""
    starts = np.array([r["start"] for r in rows], np.int64)
    stops = np.array([r["stop"] for r in rows], np.int64)
    scores = np.array([r["score"] for r in rows], np.float64)
    strands = np.array([r["strand"] for r in rows], np.int64)
    seqids = np.array([r.get("contig", 0) for r in rows], np.int64)
    return apply_wis(
        starts,
        stops,
        scores,
        seqids,
        strands,
        overlap_budget=overlap_budget,
        weight_fn="score_x_length",
        cross_strand=True,
    )
