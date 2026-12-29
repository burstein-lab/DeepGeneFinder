"""Alternative-genetic-code benchmark (NCBI tables 4 and 25) - ``benchmark-altcode``.

``benchmark-genome`` enumerates candidates with the table-11 stop set {TAA, TAG, TGA}; on a table-4/25 genome
(TGA = Trp, or Gly in table 25) that splits every gene at its in-frame TGA. This benchmark reuses the same scoring
core (:meth:`GenePredictionPipeline.score_candidates`), WIS, length-conditional tuner and exact-match metric
unchanged, and only swaps the candidate enumeration to the table's own stop set
(``ORFFinder(stop_codons=stop_set_for(table))``). Per genome and pooled it reports:

* **stop recall** - fraction of true genes whose biological stop is enumerated, scored and survives WIS;
* **start accuracy** - of those, the fraction whose kept (argmax-score) start is the annotated one
  (threshold-free start quality);
* **exact-match F1** - (contig, start, stop, strand) P/R/F1 at (a) the checkpoint's own length bins (its
  ``<ckpt stem>.thresholds.json`` sidecar when present, as inference uses; ``--load-thresholds`` for another sidecar,
  ``--default-bins`` for the shipped ``DEFAULT_LENGTH_THRESHOLD_BINS``, also the fallback without a sidecar) and
  (b) 2-fold cross-tuned bins (tune on one half of the genomes, evaluate the other; isolates threshold calibration);
* **Prodigal** single mode (pyrodigal, trained on the genome with the matching translation table) as the reference,
  same metrics.

Test sets: the ``split=test`` genomes of ``scripts/data/full_table/full_table_genomes.tsv``, fetched by
``scripts/data/full_table/download_full_table.sh``. A genome directory holds ``{acc}.fna`` + ``{acc}.gff``.

Differences from ``benchmark-genome``: contigs >= 200 bp are scored (not >= 20 kb), and the tuned bins of (b) come
from a 2-fold split of the test genomes rather than a separate tuning set. Ground truth is keyed by contig id in both.

CLI::

    python -m gene_finder benchmark-altcode --dir genomes/t4 --table 4 \
        --ckpt models/genemodel/lean_cl1_edge.pt -o t4.json [--rows-cache t4_rows.pkl] [--default-bins]

Regression coverage: ``tests/evaluation/test_altcode_eval.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from gene_finder.cli_common import add_model_or_ckpt, device_name, finish, output_file, removed_option, resolved_ckpt
from gene_finder.data.ground_truth import gff_for, gff_or_warn, read_gff_genes
from gene_finder.evaluation.genome_eval import tune_length_cond
from gene_finder.evaluation.metrics import bio_stop, len_bin, prf
from gene_finder.evaluation.protocol import iter_scored_contigs, wis_survivors
from gene_finder.inference.inference_config import DEFAULT_LENGTH_THRESHOLD_BINS
from gene_finder.inference.post_processing.wis import DEFAULT_WIS_OVERLAP_BUDGET
from gene_finder.inference.thresholds_sidecar import load_checked_bins, thresholds_sidecar_path
from gene_finder.preprocess.candidate_windows import MINLEN
from gene_finder.preprocess.fasta import list_genomes, read_fasta
from gene_finder.utils import default_paths
from gene_finder.utils.runtime import torch_device

MIN_CONTIG_ALT = 200  # shortest contig this benchmark scores (DGF and Prodigal)
ALT_TABLES = (4, 25)

GT = Tuple[str, int, int, int]  # (seqid, start0, stop, strand), forward 0-based half-open


# --------------------------------------------------------------------------- #
#  Candidates + scoring
# --------------------------------------------------------------------------- #
def load_gt(gff: str) -> Set[GT]:
    """Ground-truth CDS as ``{(seqid, start0, stop, strand)}`` (seqid kept so multi-contig genomes are exact)."""
    return {(sid, *g) for sid, genes in read_gff_genes(gff).items() for g in genes}


def dgf_predict_genome(pipeline, fa: str, table: int) -> Tuple[List[Dict], Set[GT]]:
    """Score every contig, keep the best start per stop, WIS de-overlap per contig.
    Returns ``(rows, gt)``; rows carry ``contig`` (index) and ``seqid``."""
    gt = load_gt(gff_for(fa))
    all_rows: List[Dict] = []
    for ci, sid, _seq, rows in iter_scored_contigs(pipeline, fa, min_contig=MIN_CONTIG_ALT, table=table):
        for r in rows:
            r["contig"] = ci  # contig before seqid: the rows' key order, as written to the rows cache
            r["seqid"] = sid
        all_rows.extend(wis_survivors(rows, ci))
    return all_rows, gt


# --------------------------------------------------------------------------- #
#  Metrics
# --------------------------------------------------------------------------- #
def start_stats(pred_by_stop: Dict, gt: Iterable[GT]) -> Dict:
    """Stop recall + start accuracy. ``pred_by_stop``: {(seqid, bio_stop): (start, stop, strand)}."""
    gt = list(gt)
    found = correct = 0
    for sid, s, e, st in gt:
        call = pred_by_stop.get((sid, bio_stop(s, e, st)))
        if call is not None:
            found += 1
            correct += call == (s, e, st)
    n = len(gt)
    return {
        "n_gt": n,
        "stop_found": found,
        "start_correct": correct,
        "stop_recall": found / n if n else 0.0,
        "start_acc": correct / found if found else 0.0,
    }


def rows_by_stop(rows: Sequence[Dict]) -> Dict:
    return {
        (r["seqid"], bio_stop(r["start"], r["stop"], r["strand"])): (r["start"], r["stop"], r["strand"]) for r in rows
    }


def predset_at_bins(rows: Sequence[Dict], thr_by_bin: Dict[int, float]) -> Set[GT]:
    """Rows passing their length bin's threshold -> ``{(seqid, start, stop, strand)}``."""
    return {
        (r["seqid"], r["start"], r["stop"], r["strand"]) for r in rows if r["score"] >= thr_by_bin[len_bin(r["length"])]
    }


def cross_tuned_thresholds(per: Dict[str, Dict], per_contig: bool = False) -> Dict[str, Dict[int, float]]:
    """2-fold cross-tuned length bins: tune on the first half of the genomes (dict order), apply to the second, and
    vice versa (a single genome is its own fold). By default survivors are keyed by genome index without the contig
    id: a survivor on one contig can then match a gene at the same coordinates on another contig of the genome while
    the bins are tuned. ``per_contig`` (opt-in,
    ``benchmark-altcode --per-contig-tuning``) keys them by ``(genome, contig)`` as ``benchmark-genome`` does; it
    moves the tuned bins (and ``*_f1_tuned``) only on multi-contig genomes. The default-bin F1 is never affected."""
    accs = list(per)
    half = len(accs) // 2
    folds = [accs[:half] or accs, accs[half:] or accs]
    tuned: Dict[str, Dict[int, float]] = {}
    for tune_accs, eval_accs in ((folds[0], folds[1]), (folds[1], folds[0])):
        survivors, gtset = [], set()
        for gi, acc in enumerate(tune_accs):
            if per_contig:
                gtset |= {((gi, x[0]), x[1], x[2], x[3]) for x in per[acc]["gt"]}
                survivors += [
                    ((gi, r["seqid"]), r["start"], r["stop"], r["strand"], r["length"], r["score"])
                    for r in per[acc]["rows"]
                ]
                continue
            gtset |= {(gi, x[1], x[2], x[3]) for x in per[acc]["gt"]}
            survivors += [(gi, r["start"], r["stop"], r["strand"], r["length"], r["score"]) for r in per[acc]["rows"]]
        thr = tune_length_cond(survivors, gtset)
        for acc in eval_accs:
            tuned[acc] = thr
    return tuned


# --------------------------------------------------------------------------- #
#  Prodigal reference
# --------------------------------------------------------------------------- #
def prodigal_predict(fa: str, table: int) -> Tuple[Set[GT], Dict]:
    """Prodigal single mode (pyrodigal), trained on all contigs >= 200 bp with ``translation_table=table``."""
    import pyrodigal

    recs = read_fasta(fa)
    seqs = [s for s in recs.values() if len(s) >= MIN_CONTIG_ALT]
    if not seqs:
        return set(), {}
    gf = pyrodigal.GeneFinder(meta=False)
    gf.train(*seqs, translation_table=table)  # single mode needs >= 20 kb of training sequence
    pred: Set[GT] = set()
    by_stop: Dict = {}
    for sid, seq in recs.items():
        if len(seq) < MIN_CONTIG_ALT:
            continue
        for g in gf.find_genes(seq):
            a, b, st = g.begin - 1, g.end, g.strand
            pred.add((sid, a, b, st))
            by_stop[(sid, bio_stop(a, b, st))] = (a, b, st)
    return pred, by_stop


# --------------------------------------------------------------------------- #
#  Driver
# --------------------------------------------------------------------------- #
def score_genomes(
    ckpt: str, fastas: Sequence[str], table: int, device: str = "cuda", precision: str = "fp16", log=None
):
    """Score every genome with the checkpoint -> ``{acc: {"rows": [...], "gt": sorted([...])}}``."""

    from gene_finder.evaluation.protocol import build_pipeline
    from gene_finder.inference.checkpoint_loader import load_model

    dev = torch_device(device)
    pipe = build_pipeline(load_model(ckpt, device=dev), dev, precision=precision)
    per = {}
    for fa in fastas:
        acc = os.path.basename(fa).rsplit(".", 1)[0]
        rows, gt = dgf_predict_genome(pipe, fa, table)
        per[acc] = {"rows": rows, "gt": sorted(gt)}
        if log:
            log(f"  scored {acc}: {len(rows)} WIS rows, {len(gt)} GT CDS")
    return per


def evaluate_rows(
    per: Dict[str, Dict],
    table: int,
    genome_dir: Optional[str] = None,
    default_bins: Sequence[Tuple] = DEFAULT_LENGTH_THRESHOLD_BINS,
    prodigal: bool = True,
    log=None,
    per_contig_tuning: bool = False,
) -> Dict:
    """Metrics from scored rows (``per``, as returned by :func:`score_genomes`). With ``prodigal`` (needs
    ``genome_dir``), Prodigal single mode is run on each ``{acc}.fna`` and scored the same way.
    ``per_contig_tuning``: see :func:`cross_tuned_thresholds` (off = the default protocol; on, the summary records
    ``"tuning": "per_contig"``)."""
    tuned_thr = cross_tuned_thresholds(per, per_contig=per_contig_tuning)
    default_thr = {i: t for i, (_u, t) in enumerate(default_bins)}
    dgf_def, dgf_tun, gt_all, prod_all = set(), set(), set(), set()
    per_genome = []
    for gi, (acc, d) in enumerate(per.items()):
        rows = d["rows"]
        gt = {tuple(x) for x in d["gt"]}
        gt_all |= {(gi, *x) for x in gt}
        pdef, ptun = predset_at_bins(rows, default_thr), predset_at_bins(rows, tuned_thr[acc])
        dgf_def |= {(gi, *p) for p in pdef}
        dgf_tun |= {(gi, *p) for p in ptun}
        g = {
            "acc": acc,
            "n_gt": len(gt),
            "dgf": {
                **start_stats(rows_by_stop(rows), gt),
                "f1_default": prf(pdef, gt)[2],
                "f1_tuned": prf(ptun, gt)[2],
            },
        }
        if prodigal:
            ppred, pstop = prodigal_predict(os.path.join(genome_dir, acc + ".fna"), table)
            prod_all |= {(gi, *p) for p in ppred}
            g["prodigal"] = {**start_stats(pstop, gt), "f1": prf(ppred, gt)[2]}
        per_genome.append(g)
        if log:
            x = g["dgf"]
            msg = (
                f"  {acc}: DGF startAcc={x['start_acc']:.3f} stopRec={x['stop_recall']:.3f} "
                f"F1def={x['f1_default']:.3f} F1tun={x['f1_tuned']:.3f}"
            )
            if prodigal:
                p = g["prodigal"]
                msg += f" | Prod startAcc={p['start_acc']:.3f} stopRec={p['stop_recall']:.3f} F1={p['f1']:.3f}"
            log(msg)

    def macro(key, sub):
        return float(np.mean([g[key][sub] for g in per_genome]))

    def pooled(key, num, den):
        return sum(g[key][num] for g in per_genome) / max(1, sum(g[key][den] for g in per_genome))

    m_def, m_tun = prf(dgf_def, gt_all), prf(dgf_tun, gt_all)
    summary = {
        "table": table,
        "n_genomes": len(per),
        "dgf": {
            "micro_f1_default": m_def[2],
            "micro_f1_tuned": m_tun[2],
            "micro_prf_default": m_def,
            "micro_prf_tuned": m_tun,
            "macro_start_acc": macro("dgf", "start_acc"),
            "macro_stop_recall": macro("dgf", "stop_recall"),
            "macro_f1_default": macro("dgf", "f1_default"),
            "macro_f1_tuned": macro("dgf", "f1_tuned"),
            "pooled_start_acc": pooled("dgf", "start_correct", "stop_found"),
            "pooled_stop_recall": pooled("dgf", "stop_found", "n_gt"),
        },
    }
    if prodigal:
        m_p = prf(prod_all, gt_all)
        summary["prodigal"] = {
            "micro_f1": m_p[2],
            "micro_prf": m_p,
            "macro_start_acc": macro("prodigal", "start_acc"),
            "macro_stop_recall": macro("prodigal", "stop_recall"),
            "macro_f1": macro("prodigal", "f1"),
            "pooled_start_acc": pooled("prodigal", "start_correct", "stop_found"),
        }
    if per_contig_tuning:
        summary["tuning"] = "per_contig"
    summary["per_genome"] = per_genome
    return summary


def rows_cache_key(ckpt: str, fastas: Sequence[str], table: int, device: str, precision: str) -> Dict:
    """What the scored rows depend on: the checkpoint bytes, the genomes, the table, the device type, the autocast
    precision (fp16 and bf16 rows differ), and the protocol constants baked into the rows -- the candidate floor
    (``MINLEN``), the shortest scored contig (``MIN_CONTIG_ALT``) and the per-contig WIS overlap budget."""
    from gene_finder.utils.hashing import sha256_file

    return dict(
        # None when the checkpoint file is absent
        ckpt_sha256=sha256_file(ckpt) if os.path.exists(ckpt) else None,
        genomes=sorted(os.path.basename(f) for f in fastas),
        table=int(table),
        device=str(device).split(":")[0],
        precision=str(precision),
        minlen=int(MINLEN),
        min_contig=int(MIN_CONTIG_ALT),
        wis_overlap_budget=int(DEFAULT_WIS_OVERLAP_BUDGET),
    )


def read_rows_cache(path: str, key: Dict, log=None):
    """The rows of a ``--rows-cache`` pickle, else None (absent, written under a different :func:`rows_cache_key`, or
    not a keyed rows cache at all: rescored)."""
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        d = pickle.load(f)
    if not (isinstance(d, dict) and "rows_cache_key" in d):
        if log:
            log(f"{path} is not a keyed rows cache; rescoring")
        return None
    if d["rows_cache_key"] == key:
        return d["per"]
    diff = sorted(k for k in key if d["rows_cache_key"].get(k) != key[k])
    if log:
        log(f"rows cache {path} is stale (differs in {diff}); rescoring")
    return None


def write_rows_cache(path: str, key: Dict, per) -> None:
    with open(path, "wb") as f:
        pickle.dump({"rows_cache_key": key, "per": per}, f)


def resolve_default_bins(ckpt: str, load_thresholds: Optional[str], force_default: bool, log=None) -> List[Tuple]:
    """Length bins of the 'default' F1: ``--load-thresholds``, else the checkpoint's thresholds sidecar when it exists
    (``--default-bins`` skips it), else ``DEFAULT_LENGTH_THRESHOLD_BINS``. A loaded sidecar must have one threshold
    per ``LEN_EDGES`` bin (as in ``benchmark-genome``)."""
    path = load_thresholds
    if path is None and not force_default and ckpt and os.path.exists(thresholds_sidecar_path(ckpt)):
        path = thresholds_sidecar_path(ckpt)
    if path is None:
        if log:
            log("default length bins: DEFAULT_LENGTH_THRESHOLD_BINS")
        return DEFAULT_LENGTH_THRESHOLD_BINS
    bins = load_checked_bins(path)
    if log:
        log(f"default length bins from {path}: {bins}")
    return bins


def build_parser() -> argparse.ArgumentParser:
    """The ``gene-finder benchmark-altcode`` argument parser; built here so the CLI conventions can be tested."""
    ap = argparse.ArgumentParser(
        description="Alternative-genetic-code (NCBI table 4/25) exact-match benchmark of a checkpoint vs RefSeq GFF, "
        "with Prodigal single mode (matching table) as the reference."
    )
    ap.add_argument("--dir", required=True, help="directory of {acc}.fna + {acc}.gff (one genome per pair)")
    ap.add_argument("--table", type=int, required=True, choices=list(ALT_TABLES), help="NCBI translation table")
    add_model_or_ckpt(ap, ckpt_default=default_paths.DEFAULT_CKPT)
    ap.add_argument(
        "-o", "--output", dest="out", metavar="PATH", required=True, help="output JSON (summary + per-genome)"
    )
    removed_option(ap, "--out", instead="-o/--output")
    ap.add_argument(
        "--rows-cache",
        "--cache",
        metavar="PATH",
        dest="rows_cache",
        default=None,
        help="pickle of the scored WIS rows, keyed by checkpoint / genomes / table / device / precision: loaded if it "
        "exists under the same key (skips scoring), else (re)written after scoring",
    )
    ap.add_argument("--device", type=device_name, default="cuda", help="cuda or cpu (falls back to cpu without CUDA)")
    ap.add_argument(
        "--precision", default="fp16", choices=["fp32", "fp16", "bf16"], help="autocast dtype (as benchmark-genome)"
    )
    bins_src = ap.add_mutually_exclusive_group()
    bins_src.add_argument(
        "--load-thresholds",
        metavar="PATH",
        default=None,
        help="evaluate the 'default' F1 at this thresholds sidecar's bins (default: the checkpoint's "
        "<ckpt stem>.thresholds.json when it exists, else DEFAULT_LENGTH_THRESHOLD_BINS)",
    )
    bins_src.add_argument(
        "--default-bins",
        action="store_true",
        help="evaluate the 'default' F1 at the shipped DEFAULT_LENGTH_THRESHOLD_BINS even if the checkpoint has a "
        "thresholds sidecar",
    )
    ap.add_argument("--no-prodigal", action="store_true", help="skip the Prodigal reference")
    ap.add_argument(
        "--per-contig-tuning",
        action="store_true",
        help="cross-tune the length bins with survivors keyed by (genome, contig), as benchmark-genome does. Default: "
        "keyed by genome only; changes only the *_f1_tuned numbers on multi-contig genomes",
    )
    return finish(ap)


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    args.ckpt = resolved_ckpt(args, args.ckpt)
    output_file(args.out)

    def log(msg):
        print(msg, file=sys.stderr, flush=True)

    fastas = [fa for fa in list_genomes(args.dir, ".fna") if gff_or_warn(fa)]
    log(f"[table {args.table}] {len(fastas)} genomes in {args.dir}")
    per, key = None, None
    if args.rows_cache:
        key = rows_cache_key(args.ckpt, fastas, args.table, str(torch_device(args.device)), args.precision)
        per = read_rows_cache(args.rows_cache, key, log=log)
        if per is not None:
            log(f"loaded rows cache {args.rows_cache}")
    if per is None:
        if not fastas:
            ap.error(f"no *.fna genomes with a <stem>.gff in {args.dir}")
        per = score_genomes(args.ckpt, fastas, args.table, args.device, args.precision, log=log)
        if args.rows_cache:
            write_rows_cache(args.rows_cache, key, per)

    bins = resolve_default_bins(args.ckpt, args.load_thresholds, args.default_bins, log=log)
    summary = evaluate_rows(
        per,
        args.table,
        args.dir,
        default_bins=bins,
        prodigal=not args.no_prodigal,
        log=log,
        per_contig_tuning=args.per_contig_tuning,
    )
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)

    d = summary["dgf"]
    print(f"\n==== table {args.table}: {summary['n_genomes']} genomes ====")
    print(
        f"DGF     : startAcc pooled={d['pooled_start_acc']:.4f} macro={d['macro_start_acc']:.4f} | "
        f"stopRecall pooled={d['pooled_stop_recall']:.4f} | "
        f"micro-F1 default={d['micro_f1_default']:.4f} tuned={d['micro_f1_tuned']:.4f} | "
        f"macro-F1 default={d['macro_f1_default']:.4f} tuned={d['macro_f1_tuned']:.4f}"
    )
    if "prodigal" in summary:
        p = summary["prodigal"]
        print(
            f"Prodigal: startAcc pooled={p['pooled_start_acc']:.4f} macro={p['macro_start_acc']:.4f} | "
            f"stopRecall macro={p['macro_stop_recall']:.4f} | micro-F1={p['micro_f1']:.4f} macro-F1={p['macro_f1']:.4f}"
        )
    print("wrote", args.out)
    return summary


if __name__ == "__main__":
    main()
