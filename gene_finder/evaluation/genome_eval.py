"""Genome-level exact-match F1 benchmark - a thin CONSUMER of the shared inference core.

  1. enumerate ALL candidate ORFs with the shared ORF finder (forward 0-based half-open
     ``(start, stop, strand)`` - same convention as ``load_ground_truth_gff``),
  2. score them via the inference core (the same windows, codon-GC features and batched scoring as
     ``predict``),
  3. keep ONE start per ``(strand, biological-stop)`` (argmax),
  4. WIS de-overlap (per contig) + length-conditional thresholds tuned on held-out genomes,
     then exact-``(start, stop)``-match against the RefSeq GFF ground truth of the same contig
     (``gt_by_record``: a gene only matches a call on its own FASTA record).

Steps 1-3 and the per-contig WIS are the shared protocol steps of :mod:`gene_finder.evaluation.protocol`.
Reports micro (pooled over genomes) and macro (per-genome mean) precision/recall/F1.
Regression coverage: ``tests/evaluation/test_genome_eval.py``.

CLI:  python -m gene_finder benchmark-genome --ckpt model.pt \
          --eval-dir /path/ncbi_eval_v3 --tune-dir /path/ncbi_train_v3
"""

from __future__ import annotations

import argparse
import logging
import os
from typing import Dict, List

import numpy as np

from gene_finder.cli_common import add_model_or_ckpt, device_name, finish, output_file, resolved_ckpt
from gene_finder.data.ground_truth import gff_or_warn
from gene_finder.evaluation.metrics import LEN_EDGES, len_bin, prf
from gene_finder.evaluation.protocol import (
    build_pipeline,
    genome_files,
    gt_by_record,
    iter_annotated_genomes,
    iter_scored_contigs,
    wis_survivors,
)
from gene_finder.inference.checkpoint_loader import load_model
from gene_finder.inference.inference_config import InferenceConfig
from gene_finder.inference.post_processing.wis import DEFAULT_WIS_OVERLAP_BUDGET
from gene_finder.inference.thresholds_sidecar import (
    has_gbm_bins,
    load_bins_by_index,
    load_gbm_tuning_rule,
    save_length_thresholds,
    thresholds_sidecar_path,
)
from gene_finder.preprocess.candidate_windows import MIN_CONTIG
from gene_finder.preprocess.fasta import read_fasta
from gene_finder.utils import default_paths
from gene_finder.utils.runtime import torch_device

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
#  Length-conditional thresholds + exact-match scoring
# --------------------------------------------------------------------------- #
def tune_length_cond(survivors, gt, grid=None, fixed=None, fallback=None):
    """Per-length-bin threshold maximizing local exact-match F1 on the tuning survivors.
    survivors: list of (key, start, stop, strand, length, score). gt: set of (key, start, stop, strand). ``key`` is
    opaque (the benchmark uses ``(genome_index, record_id)`` so calls only match their own contig's genes).
    fixed: optional set of (key, start, stop, strand) calls made regardless of the threshold being tuned
    (e.g. contigs gated by another bin set); they count in every bin's F1.
    fallback: optional {bin_index: threshold} used for a bin with no survivors (its F1 does not depend on the
    threshold, so the search would return the grid floor); e.g. the plain bins when tuning the GBM bins."""
    if grid is None:
        grid = np.linspace(0.05, 0.98, 40)
    fixed = fixed or set()
    thr_by_bin: Dict[int, float] = {}
    sv_bin = [len_bin(s[4]) for s in survivors]
    gt_bin = {g: len_bin(g[2] - g[1]) for g in gt}
    for bi in range(len(LEN_EDGES) - 1):
        sv = [s for s, b in zip(survivors, sv_bin) if b == bi]
        if not sv and fallback is not None:
            thr_by_bin[bi] = fallback[bi]
            continue
        gt_b = {g for g, b in gt_bin.items() if b == bi}
        fixed_b = {f for f in fixed if len_bin(f[2] - f[1]) == bi}
        best_t, best_f = 0.5, -1.0
        for t in grid:
            pred = {(s[0], s[1], s[2], s[3]) for s in sv if s[5] >= t} | fixed_b
            _, _, f = prf(pred, gt_b)
            if f > best_f:
                best_f, best_t = f, t
        thr_by_bin[bi] = best_t
    return thr_by_bin


def called_rows(rows, thr_by_bin: Dict[int, float]) -> List[Dict]:
    """The rows whose score clears their length bin's threshold (``thr_by_bin``: ``{bin_index: threshold}``)."""
    return [r for r in rows if r["score"] >= thr_by_bin[len_bin(r["length"])]]


def collect_survivors(pipeline, files, overlap_budget, gt_opts=None):
    """Score genomes -> WIS survivors + ground-truth, for threshold tuning."""
    survivors, gt_all = [], set()
    for gi, fa, gt_rec in iter_annotated_genomes(files, gt_opts, log=logger):
        gt_all |= {((gi, rid), *c) for rid, g in gt_rec.items() for c in g}
        for ci, rid, _seq, rows in iter_scored_contigs(pipeline, fa):
            for r in wis_survivors(rows, ci, overlap_budget):
                survivors.append(((gi, rid), r["start"], r["stop"], r["strand"], r["length"], r["score"]))
    return survivors, gt_all


def _rerank_rows(pipeline, seq, rows, reranker, gbm_min_len) -> bool:
    """Re-score per-stop ``rows`` in place with the GBM re-ranker, as ``predict`` does (contigs shorter than
    ``gbm_min_len`` keep the plain score, the ``auto_gbm`` rule). Returns whether the contig was re-ranked."""
    if reranker is None or len(seq) < gbm_min_len:
        return False
    coords = np.array([(r["start"], r["stop"], r["strand"]) for r in rows], np.int64)
    nn_score = np.array([r["score"] for r in rows], np.float32)
    new = reranker.rescore(coords, nn_score, seq, pipeline.device, table=11)
    for r, s in zip(rows, new):
        r["score"] = float(s)
    return True


def _predict_set(
    pipeline, files, thr_by_bin, overlap_budget, reranker=None, thr_by_bin_gbm=None, gbm_min_len=0, gt_opts=None
):
    """Length-conditional predicted ((gi, record_id), start, stop, strand) set + per-genome (pred, gt) for macro.
    With ``reranker``, contigs >= ``gbm_min_len`` are GBM re-ranked before WIS and gated with ``thr_by_bin_gbm``
    (else ``thr_by_bin``)."""
    pred_all, gt_all = set(), set()
    per_genome = []
    for gi, fa, gt_rec in iter_annotated_genomes(files, gt_opts, log=logger):
        gt = {(rid, *c) for rid, g in gt_rec.items() for c in g}
        gpred = set()
        for ci, rid, seq, rows in iter_scored_contigs(pipeline, fa):
            thr = thr_by_bin
            if _rerank_rows(pipeline, seq, rows, reranker, gbm_min_len) and thr_by_bin_gbm is not None:
                thr = thr_by_bin_gbm
            for r in called_rows(wis_survivors(rows, ci, overlap_budget), thr):
                gpred.add((rid, r["start"], r["stop"], r["strand"]))
        pred_all |= {((gi, p[0]), *p[1:]) for p in gpred}
        gt_all |= {((gi, g[0]), *g[1:]) for g in gt}
        per_genome.append(prf(gpred, gt))
    return pred_all, gt_all, per_genome


def evaluate(
    model,
    dev,
    eval_dir,
    tune_dir,
    n_tune=32,
    n_eval=98,
    overlap_budget=DEFAULT_WIS_OVERLAP_BUDGET,
    precision="fp16",
    thresholds=None,
    eval_paths=None,
    tune_paths=None,
    reranker=None,
    thresholds_gbm=None,
    gbm_min_len=0,
    gt_opts=None,
):
    """Tune length-conditional thresholds on held-out TUNE genomes, then exact-match
    evaluate on EVAL genomes (``eval_paths`` / ``tune_paths``: explicit FASTA lists instead of the first
    ``n_eval`` of ``eval_dir`` / last ``n_tune`` of ``tune_dir``). Returns dict with micro + macro P/R/F1 + thresholds. The
    pipeline reads context-window sizes and feature usage from the model itself.

    ``thresholds`` (a ``{bin_index: threshold}`` dict) skips tuning and evaluates at those
    fixed thresholds instead - the saved-sidecar path that reproduces a model's F1 at its persisted bins (without
    ``reranker`` that is the no-re-ranker F1; production adds the re-ranker) (``tune_dir`` is then unused).

    ``reranker`` (a :class:`~gene_finder.inference.reranker.Reranker`, needs ``thresholds``): GBM re-ranking as in
    ``predict`` - contigs >= ``gbm_min_len`` are re-scored and gated with ``thresholds_gbm``.

    ``gt_opts``: opt-in ground-truth filters (``exclude_pseudo`` / ``merge_segments``, see :func:`gt_by_record`).

    Raises ``ValueError`` when there is no evaluation genome, no tuning genome (when tuning), or no genome
    with a ground-truth GFF: an empty set is a wrong directory, not an F1 of 0.
    """
    if reranker is not None and thresholds is None:
        raise ValueError("the re-ranked benchmark evaluates at fixed (deployed) thresholds; pass thresholds")
    pipeline = build_pipeline(model, dev, precision=precision)
    eval_files = list(enumerate(eval_paths if eval_paths is not None else genome_files(eval_dir)[:n_eval]))
    if not eval_files:
        raise ValueError(f"no evaluation genomes (*.fasta) in {eval_dir}")
    if thresholds is None:
        tune_list = tune_paths if tune_paths is not None else genome_files(tune_dir)[-n_tune:]
        if not tune_list:
            raise ValueError(f"no threshold-tuning genomes (*.fasta) in {tune_dir}")
        tune_files = list(enumerate(tune_list, start=10_000))
        sv, gt = collect_survivors(pipeline, tune_files, overlap_budget, gt_opts)
        if not gt:
            raise ValueError(f"no threshold-tuning genome in {tune_dir} has a ground-truth GFF (<stem>.gff)")
        thr = tune_length_cond(sv, gt)
    else:
        thr = dict(thresholds)
    pred_all, gt_all, per_genome = _predict_set(
        pipeline,
        eval_files,
        thr,
        overlap_budget,
        reranker=reranker,
        thr_by_bin_gbm=dict(thresholds_gbm) if thresholds_gbm is not None else None,
        gbm_min_len=gbm_min_len,
        gt_opts=gt_opts,
    )
    if not per_genome:
        raise ValueError(f"no evaluation genome in {eval_dir} has a ground-truth GFF (<stem>.gff)")
    micro = prf(pred_all, gt_all)
    macro = tuple(float(np.mean([g[i] for g in per_genome])) for i in range(3))
    # Per-length-bin exact-match P/R/F1 (binned by gene length) for the benchmark report.
    per_length_bin = []
    pred_bin = {p: len_bin(p[2] - p[1]) for p in pred_all}
    gt_bin = {g: len_bin(g[2] - g[1]) for g in gt_all}
    for bi in range(len(LEN_EDGES) - 1):
        lo, hi = LEN_EDGES[bi], LEN_EDGES[bi + 1]
        pb = {p for p, b in pred_bin.items() if b == bi}
        gb = {g for g, b in gt_bin.items() if b == bi}
        bp, br, bf = prf(pb, gb)
        per_length_bin.append(
            {
                "bin": f"{lo}-{hi}" if hi < 10**9 else f">={lo}",
                "precision": bp,
                "recall": br,
                "f1": bf,
                "n_gt": len(gb),
                "threshold": float(thr[bi]),
            }
        )
    return {
        "micro": micro,
        "macro": macro,
        "thresholds": thr,
        "per_genome": per_genome,
        "per_length_bin": per_length_bin,
        "n_eval": len(per_genome),
        "n_pred": len(pred_all),
        "n_gt": len(gt_all),
    }


def evaluate_cpp(sidecar, dgf_infer, eval_dir, n_eval=98, pipelines="auto", out_dir=None, rerank=False, gt_opts=None):
    """The :func:`evaluate` protocol through the C++/TensorRT backend (``dgf_infer``) instead of PyTorch.

    Same candidates (>= MINLEN, table 11), per-stop argmax -> WIS (budget/weight from
    the sidecar defaults, cross-strand) -> length-bin thresholds, no GBM re-ranker (``rerank=True``: the sidecar's re-ranker, as
    ``dgf_infer`` runs by default), predictions on contigs < MIN_CONTIG dropped, and the same exact-match
    micro / macro scoring. Thresholds come from the engine sidecar (no re-tuning). Returns
    ``{"micro", "macro", "per_genome", "n_eval", "n_pred", "n_gt", "infer_ms"}``.
    """
    import tempfile

    from gene_finder.inference.cpp_manifest import predictions_ms, read_cds_calls, run_manifest

    files = genome_files(eval_dir)[:n_eval]
    if not files:
        raise ValueError(f"no evaluation genomes (*.fasta) in {eval_dir}")
    flags = ["--wis", "--length-threshold", "--keep-argmax-with-wis", "--genetic-code", "11", "--no-partial-genes"]
    flags += [*([] if rerank else ["--no-gbm"]), "-f", "gff3", "--pipelines", pipelines]
    with tempfile.TemporaryDirectory(dir=out_dir) as td:
        r, outs = run_manifest(dgf_infer, sidecar, files, td, flags)
        pred_all, gt_all, per_genome = set(), set(), []
        for gi, fa in enumerate(files):
            gff = gff_or_warn(fa, logger)
            if gff is None:
                continue
            keep = {name.split()[0] for name, seq in read_fasta(fa).items() if len(seq) >= MIN_CONTIG}
            gpred = read_cds_calls(outs[gi], keep)
            gt = {(rid, *c) for rid, g in gt_by_record(fa, gff, gt_opts).items() for c in g}
            pred_all |= {((gi, x[0]), *x[1:]) for x in gpred}
            gt_all |= {((gi, g[0]), *g[1:]) for g in gt}
            per_genome.append(prf(gpred, gt))
    if not per_genome:
        raise ValueError(f"no evaluation genome in {eval_dir} has a ground-truth GFF (<stem>.gff)")
    micro = prf(pred_all, gt_all)
    macro = tuple(float(np.mean([g[i] for g in per_genome])) for i in range(3))
    return {
        "micro": micro,
        "macro": macro,
        "per_genome": per_genome,
        "n_eval": len(per_genome),
        "n_pred": len(pred_all),
        "n_gt": len(gt_all),
        "infer_ms": predictions_ms(r.stdout),
    }


# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    """The ``gene-finder benchmark-genome`` argument parser."""
    ap = argparse.ArgumentParser(description="Genome-level exact-match F1 benchmark (shared inference core).")
    add_model_or_ckpt(ap, ckpt_help="Path to a model checkpoint (.pt). Required unless --model or --cpp-sidecar "
                      "is given.")  # fmt: skip
    ap.add_argument(
        "--eval-dir",
        default=default_paths.EVAL_DIR,
        help="held-out genomes (default: $DGF_EVAL_DIR, see utils.default_paths)",
    )
    ap.add_argument(
        "--tune-dir",
        default=default_paths.TUNE_DIR,
        help="threshold-tuning genomes (default: $DGF_TUNE_DIR, see utils.default_paths)",
    )
    ap.add_argument("--n-eval", type=int, default=98, help="genomes of --eval-dir to score (the first N)")
    ap.add_argument(
        "--n-tune", type=int, default=32, help="genomes the thresholds are tuned on (the last N of --tune-dir)"
    )
    ap.add_argument("--overlap-budget", type=int, default=DEFAULT_WIS_OVERLAP_BUDGET, help="WIS budget")
    ap.add_argument(
        "--precision", default="fp16", choices=["fp32", "fp16", "bf16"], help="autocast precision for scoring"
    )
    ap.add_argument("--device", type=device_name, default="cuda", help="torch device to score on")
    ap.add_argument(
        "--save-thresholds",
        default=None,
        help="write the tuned per-length-bin thresholds (+ len_edges + macro F1) to this JSON path, "
        "so they can be reused/deployed via InferenceConfig.length_threshold_bins (plain bins only: refused with "
        "--load-thresholds / --rerank, or onto a sidecar that holds re-ranker bins)",
    )
    ap.add_argument(
        "--load-thresholds",
        default=None,
        help="evaluate at the thresholds saved in this sidecar JSON (from --save-thresholds) instead of "
        "re-tuning - reproduces the model's F1 at its persisted bins without the re-ranker (skips --tune-dir); "
        "add --rerank for the production (re-ranked) F1",
    )
    ap.add_argument(
        "--cpp-sidecar",
        default=None,
        help="evaluate a C++/TensorRT engine (<x>.singlepass.json) with the same protocol instead of a checkpoint "
        "(thresholds from the sidecar; --ckpt / --tune-dir unused)",
    )
    ap.add_argument(
        "--dgf-infer",
        default=default_paths.default_dgf_infer(),
        help="dgf_infer binary for --cpp-sidecar (default: $DGF_INFER, the pip-installed dgf_infer, "
        "else gene_finder_cpp/build/dgf_infer)",
    )
    ap.add_argument(
        "--rerank",
        action="store_true",
        help="run the GBM re-ranker (predict's and dgf_infer's default). With --cpp-sidecar: the sidecar's re-ranker "
        "instead of dgf_infer --no-gbm. With --ckpt: <ckpt stem>.reranker.bin, at the deployed thresholds (--load-thresholds, default "
        "<ckpt stem>.thresholds.json; its GBM bins for re-ranked contigs) and its auto_gbm contig-length rule",
    )
    ap.add_argument(
        "--gt-exclude-pseudo",
        action="store_true",
        help="analysis only (changes F1): drop pseudo=true CDS from the ground truth. Default: every CDS line is a "
        "gene (wiki/Reproduce.md#accuracy)",
    )
    ap.add_argument(
        "--gt-merge-segments",
        action="store_true",
        help="analysis only (changes F1): merge the segments of a multi-segment CDS (one ID on several lines: "
        "ribosomal slippage, joins) into one gene spanning them. Default: each segment is a gene",
    )
    return finish(ap)


def print_result(title: str, res: Dict) -> None:
    """The micro / macro P/R/F1 block every benchmark-genome run prints (stdout; keep the format stable)."""
    (mp, mr, mf), (Mp, Mr, Mf) = res["micro"], res["macro"]
    print(title)
    print(f"  micro  P/R/F1 = {mp:.4f}/{mr:.4f}/{mf:.4f}")
    print(f"  macro  P/R/F1 = {Mp:.4f}/{Mr:.4f}/{Mf:.4f}")


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    args.ckpt = resolved_ckpt(args, args.ckpt)
    gt_opts = {"exclude_pseudo": args.gt_exclude_pseudo, "merge_segments": args.gt_merge_segments}
    eval_list = genome_files(args.eval_dir)[: args.n_eval]
    if not eval_list:
        ap.error(
            f"no evaluation genomes (*.fasta + <stem>.gff) in --eval-dir {args.eval_dir} "
            "(set it, or $DGF_EVAL_DIR / $DGF_WORK_DIR)"
        )
    if args.cpp_sidecar:
        try:
            res = evaluate_cpp(
                args.cpp_sidecar,
                os.path.abspath(args.dgf_infer),
                args.eval_dir,
                n_eval=args.n_eval,
                rerank=args.rerank,
                gt_opts=gt_opts,
            )
        except ValueError as e:
            ap.error(str(e))
        print_result(
            f"=== C++ engine {args.cpp_sidecar}: {res['n_eval']} genomes, {res['n_pred']} pred / {res['n_gt']} GT ===",
            res,
        )
        if res["infer_ms"] is not None:
            print(f"  inference {res['infer_ms'] / 1000:.2f} s")
        return res
    if not args.ckpt:
        ap.error("--ckpt is required (or pass --cpp-sidecar)")
    if args.save_thresholds:
        # --load-thresholds / --rerank evaluate at persisted bins (nothing is tuned), and save_length_thresholds
        # writes plain bins only: saving would strip a deployed sidecar's re-ranker bins + gbm_tuning record.
        if args.load_thresholds or args.rerank:
            ap.error(
                "--save-thresholds tunes new plain bins; it cannot be combined with --load-thresholds / --rerank "
                "(they evaluate at the persisted bins, nothing is tuned)"
            )
        if has_gbm_bins(args.save_thresholds):
            ap.error(
                f"--save-thresholds {args.save_thresholds}: that file holds re-ranker bins (length_threshold_bins_gbm"
                " / gbm_tuning) which a plain re-tune would drop; write to another path, or re-tune both with "
                "gene-finder tune-reranker"
            )
    if args.save_thresholds:
        output_file(args.save_thresholds, "--save-thresholds")  # before the run: it is written when scoring is over
    dev = torch_device(args.device)

    model = load_model(args.ckpt, device=dev)
    up_w = int(getattr(model, "upstream_bp"))
    head_w = int(getattr(model, "orf_head_bp"))
    uses_features = bool(getattr(model, "uses_features", False))
    print(
        f"model: up={up_w} head={head_w} uses_features={uses_features} | "
        f"eval={args.n_eval}g tune={args.n_tune}g WIS_budget={args.overlap_budget}"
    )

    thresholds = thresholds_gbm = reranker = None
    gbm_min_len = 0
    if args.rerank:
        from gene_finder.inference.reranker import Reranker, reranker_sidecar_path

        args.load_thresholds = args.load_thresholds or thresholds_sidecar_path(args.ckpt)
        rr_path = reranker_sidecar_path(args.ckpt)
        reranker = Reranker.load(rr_path)
        thresholds_gbm = load_bins_by_index(args.load_thresholds, gbm=True)
        rule = load_gbm_tuning_rule(args.load_thresholds)
        # No gbm_tuning record (or no auto_gbm_min_len in it): use predict's default.
        gbm_min_len = int((rule or {}).get("auto_gbm_min_len", InferenceConfig.auto_gbm_min_len))
        print(f"GBM re-ranker {rr_path}: contigs >= {gbm_min_len} bp, GBM bins {thresholds_gbm}")
    if args.load_thresholds:
        thresholds = load_bins_by_index(args.load_thresholds)
        print(f"loaded thresholds (no re-tune) from {args.load_thresholds}: {thresholds}")
    elif not genome_files(args.tune_dir)[-args.n_tune :]:
        ap.error(
            f"no threshold-tuning genomes (*.fasta + <stem>.gff) in --tune-dir {args.tune_dir} "
            "(set it, or $DGF_TUNE_DIR / $DGF_WORK_DIR; or evaluate at saved bins with --load-thresholds)"
        )

    try:
        res = evaluate(
            model,
            dev,
            args.eval_dir,
            args.tune_dir,
            n_tune=args.n_tune,
            n_eval=args.n_eval,
            overlap_budget=args.overlap_budget,
            precision=args.precision,
            thresholds=thresholds,
            reranker=reranker,
            thresholds_gbm=thresholds_gbm,
            gbm_min_len=gbm_min_len,
            gt_opts=gt_opts,
        )
    except ValueError as e:
        ap.error(str(e))
    print_result(
        f"\n=== genome-level exact-match F1 ({res['n_eval']} genomes, {res['n_pred']} pred / {res['n_gt']} GT) ===", res
    )

    if args.save_thresholds:
        save_length_thresholds(
            args.save_thresholds, res["thresholds"], macro_f1=res["macro"][2], n_tune=args.n_tune, n_eval=args.n_eval
        )
        print(f"  thresholds -> {args.save_thresholds}")

    return res


if __name__ == "__main__":
    main()
