"""Coding-potential GBM re-ranker - the optional post-process that rescreens the network's per-stop survivors.

Placement (wiki/How-It-Works.md#the-re-ranker): argmax (keep-best-per-stop) -> RE-RANK -> WIS -> length threshold. The re-ranker
recomputes each survivor's score from six single-genome features (the network score, named ``cl1`` in
``FEAT_NAMES``; coding_adapt; gc1, gc2, gc3; loglen) with a gradient-boosted tree model, giving the whole-ORF
coding signal (which the network's boundary towers miss) full weight.

One feature-assembly function (`assemble_features`) is shared by training, threshold tuning, and inference
so train-time and serve-time features are identical. `tune-reranker` saves the GBM per checkpoint as
`<ckpt stem>.reranker.bin` (flat trees, :class:`FlatForest`, what inference and the C++ engine load), next to the
thresholds sidecar, which carries a second, GBM-tuned length-threshold set.
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional

import numpy as np

from gene_finder.preprocess import coding_potential as CP
from gene_finder.preprocess.candidate_windows import MINLEN, candidate_feats, genome_candidates
from gene_finder.utils import default_paths
from gene_finder.utils.runtime import configure_logging, torch_device

logger = logging.getLogger(__name__)

FEAT_NAMES = ["cl1", "coding_adapt", "gc1", "gc2", "gc3", "loglen"]
ENUM_MINLEN = MINLEN  # candidate enumeration floor for the coding table (must include ORFs >= 900 bp)


def longest_contig(path: str, stop_at: int) -> int:
    """Longest record of a FASTA, giving up as soon as one reaches ``stop_at``.

    The caller only needs to know whether a genome holds a contig the scorer will keep, and a bacterial
    genome answers that within its first lines, so this does not read whole genomes."""
    best = cur = 0
    with open(path) as fh:
        for line in fh:
            if line.startswith(">"):
                best = max(best, cur)
                cur = 0
            else:
                cur += len(line.strip())
                if cur >= stop_at:
                    return cur
    return max(best, cur)


def usable_genomes(paths, min_contig: int):
    """Split ``paths`` into the genomes the tuner can learn from and the ones it cannot: ``(usable, no_gff,
    too_short)``. A genome is usable with a ``<stem>.gff`` beside it and a contig of at least ``min_contig``
    bp, the floor :func:`~gene_finder.evaluation.protocol.iter_scored_contigs` scores.

    The tuning and GBM sets are slices of the end of this list, so without the split they are taken from
    whatever sorts last: a directory whose tail is tiny genomes (RefSeq's newest phage accessions are 4 kbp
    microviruses) would train on a handful of candidates and say nothing about it."""
    from gene_finder.data.ground_truth import gff_for

    usable, no_gff, too_short = [], [], []
    for p in paths:
        if not os.path.exists(gff_for(p)):
            no_gff.append(p)
        elif longest_contig(p, min_contig) < min_contig:
            too_short.append(p)
        else:
            usable.append(p)
    return usable, no_gff, too_short


def reranker_sidecar_path(ckpt_path: str) -> str:
    """Per-checkpoint GBM sidecar path, ``<ckpt stem>.reranker.bin`` - mirrors thresholds_sidecar_path."""
    return os.path.splitext(ckpt_path)[0] + ".reranker.bin"


def find_reranker_sidecar(ckpt_path: str) -> Optional[str]:
    """The re-ranker sidecar to auto-load next to ``ckpt_path``: ``<ckpt stem>.reranker.bin`` when it exists, else
    None."""
    path = reranker_sidecar_path(ckpt_path)
    return path if os.path.exists(path) else None


class FlatForest:
    """The ``DGFRRNK2`` flat-tree re-ranker (``Reranker.save_binary``; the C++ ``GbmForest``) as a
    pickle-free, scikit-learn-free stand-in for the fitted GBM: ``predict_proba(X)[:, 1]`` = sigmoid(baseline + one
    leaf value per tree, summed in tree order), each split ``x[feat] <= thr`` compared in float64.

    The margin is bit-exact with sklearn's ``_raw_predict`` (float64 thresholds and leaf
    values; ``tests/inference/test_reranker_binary.py``) and the sigmoid is scipy's ``expit``, which sklearn's
    binomial loss uses, so the probabilities match. Missing values (NaN features) are not supported (as in C++)."""

    def __init__(self, baseline, thr, value, feat, left, right, root):
        self.baseline, self.thr, self.value = float(baseline), thr, value
        self.feat, self.left, self.right, self.root = feat, left, right, root

    @classmethod
    def load(cls, path: str) -> "FlatForest":
        import struct

        with open(path, "rb") as f:
            b = f.read()
        magic = b[:8]
        if magic != b"DGFRRNK2":
            raise ValueError(
                f"{path}: not a DGF re-ranker binary (magic {magic!r}, expected b'DGFRRNK2'); "
                "re-create it with gene-finder tune-reranker"
            )
        (base,) = struct.unpack("<d", b[8:16])
        n, t = struct.unpack("<ii", b[16:24])
        o = 24

        def arr(dt, k):
            nonlocal o
            a = np.frombuffer(b, dt, k, o)
            o += a.nbytes
            return a

        thr, val = arr("<f8", n).astype(np.float64), arr("<f8", n).astype(np.float64)
        feat, left, right, root = (arr("<i4", k).astype(np.int64) for k in (n, n, n, t))
        if o != len(b):
            raise ValueError(f"{path}: {len(b) - o} trailing bytes; truncated or corrupt re-ranker binary")
        return cls(base, thr, val, feat, left, right, root)

    def raw_predict(self, X) -> np.ndarray:
        """The float64 margin per row (all rows walk each tree together; trees summed in order)."""
        X = np.asarray(X, dtype=np.float64)
        rows = np.arange(len(X))
        out = np.full(len(X), self.baseline, dtype=np.float64)
        for r in self.root:
            nd = np.full(len(X), r, dtype=np.int64)
            f = self.feat[nd]
            inner = f >= 0
            while inner.any():
                i = np.flatnonzero(inner)
                go_left = X[rows[i], f[i]] <= self.thr[nd[i]]
                nd[i] = np.where(go_left, self.left[nd[i]], self.right[nd[i]])
                f = self.feat[nd]
                inner = f >= 0
            out += self.value[nd]
        return out

    def predict_proba(self, X) -> np.ndarray:
        from scipy.special import expit

        p1 = expit(self.raw_predict(X))
        return np.column_stack([1.0 - p1, p1])


def _table_candidates(seq: str, table: int):
    """``genome_candidates`` under NCBI ``table``: the full candidate enumeration (>= ENUM_MINLEN) whose >= 900 bp
    ORFs self-train the coding table, plus the forward/reverse token encodings. Table 11 is the shared default
    enumeration; tables 4/25 use their own stop (TGA read through) and start sets, as the C++ re-ranker does
    (it trains on the pipeline's ORFs under the resolved table)."""
    if int(table) == 11:
        return genome_candidates(seq, ENUM_MINLEN)
    from gene_finder.codon_table.classifier import start_set_for, stop_set_for

    t = int(table)
    return genome_candidates(seq, ENUM_MINLEN, start_codons=start_set_for(t), stop_codons=stop_set_for(t))


def assemble_features(
    coords: np.ndarray,
    nn_scores: np.ndarray,
    seq: str,
    device=None,
    table: int = 11,
) -> np.ndarray:
    """Six-feature matrix for candidates on one contig. coords: (N,3) int (start, stop, strand);
    nn_scores: (N,) network P(coding). Coding table self-trained from the contig's full enumeration under NCBI
    ``table`` (the resolved genetic code)."""
    coords = np.asarray(coords, np.int64)
    full, fwd, rcv, n = _table_candidates(seq, table)
    cod = CP.score_candidates_adaptive(seq, coords, table_cands=np.asarray(full, np.int64), device=device)
    base = candidate_feats([tuple(c) for c in coords], fwd, rcv, n)  # gc1, gc2, gc3, loglen
    return np.column_stack([np.asarray(nn_scores, np.float32), np.asarray(cod, np.float32), base.astype(np.float32)])


class Reranker:
    """Wraps a fitted GBM (sklearn HistGradientBoostingClassifier). ``rescore`` returns P(gene) per
    candidate from the assembled features."""

    def __init__(self, gbm):
        self.gbm = gbm

    def rescore(self, coords: np.ndarray, nn_scores: np.ndarray, seq: str, device=None, table: int = 11) -> np.ndarray:
        """``table``: the NCBI genetic code the candidates were called under (its ORFs train the coding table)."""
        if len(nn_scores) == 0:
            return np.empty(0, np.float32)
        X = assemble_features(coords, nn_scores, seq, device, table=table)
        return self.gbm.predict_proba(X)[:, 1].astype(np.float32)

    def save_binary(self, path: str):
        """Serialize the GBM to a portable flat-tree binary the C++ engine loads (see coding_reranker.cu).
        Layout (little-endian): magic 'DGFRRNK2'(8) | baseline f64 | n_nodes i32 | n_trees i32 |
        thr f64[n] | value f64[n] | feat i32[n] (leaf=-1) | left i32[n] | right i32[n] | root i32[n_trees].
        Node routing: leaf if feat<0 (add value); else go left if x[feat] <= thr (the float32 feature compared
        in double, as sklearn compares its float64-converted X). Prediction = sigmoid(baseline + sum of one leaf
        value per tree, in tree order). Thresholds and leaf values are sklearn's float64 values, so the routing and
        the margin are bit-exact with sklearn's ``_raw_predict``."""
        import struct

        trees = [t for it in self.gbm._predictors for t in it]
        feat, thr, left, right, value, root = [], [], [], [], [], []
        base = 0
        for tr in trees:
            root.append(base)
            for nd in tr.nodes:
                leaf = int(nd["is_leaf"])
                feat.append(-1 if leaf else int(nd["feature_idx"]))
                thr.append(0.0 if leaf else float(nd["num_threshold"]))
                left.append(-1 if leaf else base + int(nd["left"]))
                right.append(-1 if leaf else base + int(nd["right"]))
                value.append(float(nd["value"]) if leaf else 0.0)
            base += len(tr.nodes)
        n = len(feat)
        with open(path, "wb") as f:
            f.write(b"DGFRRNK2")
            f.write(struct.pack("<d", float(np.ravel(self.gbm._baseline_prediction)[0])))
            f.write(struct.pack("<ii", n, len(root)))
            f.write(np.asarray(thr, "<f8").tobytes())
            f.write(np.asarray(value, "<f8").tobytes())
            f.write(np.asarray(feat, "<i4").tobytes())
            f.write(np.asarray(left, "<i4").tobytes())
            f.write(np.asarray(right, "<i4").tobytes())
            f.write(np.asarray(root, "<i4").tobytes())

    @classmethod
    def load(cls, path: str) -> "Reranker":
        """The flat-tree ``.reranker.bin`` sidecar."""
        return cls(FlatForest.load(path))


def train_gbm(
    pipeline,
    fasta_files: List[str],
    device=None,
    max_iter: int = 400,
    max_depth: int = 4,
    learning_rate: float = 0.05,
    l2: float = 1.0,
    log=logger.info,
):
    """Fit the GBM on keep-best-per-stop survivors of ``fasta_files`` (must be disjoint from the genomes
    used to tune thresholds and to evaluate). Labels: exact (start, stop, strand) match to the RefSeq GFF."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    from gene_finder.evaluation import protocol as P
    from gene_finder.preprocess.candidate_windows import MIN_CONTIG

    Xs, ys = [], []
    for k, fa, gt_rec in P.iter_annotated_genomes(enumerate(fasta_files)):
        for _ci, rid, seq, rows in P.iter_scored_contigs(pipeline, fa):
            gt = gt_rec[rid]
            coords = np.array([(r["start"], r["stop"], r["strand"]) for r in rows], np.int64)
            nn_score = np.array([r["score"] for r in rows], np.float32)
            Xs.append(assemble_features(coords, nn_score, seq, device))
            ys.append(np.array([1 if (r["start"], r["stop"], r["strand"]) in gt else 0 for r in rows], np.int8))
        if log and (k + 1) % 10 == 0:
            log(f"  [reranker-train] {k + 1}/{len(fasta_files)} genomes")
    if not Xs:
        raise ValueError(
            f"no re-ranker training data: none of the {len(fasta_files)} genomes has a ground-truth GFF (<stem>.gff) "
            f"and a contig >= {MIN_CONTIG} bp"
        )
    X, y = np.concatenate(Xs), np.concatenate(ys)
    clf = HistGradientBoostingClassifier(  # random_state: early stopping (> 10k rows) draws a validation split;
        max_iter=max_iter,  # fixed so tune-reranker reproduces its thresholds file run to run
        learning_rate=learning_rate,
        max_depth=max_depth,
        l2_regularization=l2,
        random_state=0,
    )
    clf.fit(X, y)
    if log:
        log(f"  [reranker-train] fit on {len(y):,} survivors ({int(y.sum()):,} positive)")
    return Reranker(clf)


def _dual_survivors(pipe, files, reranker, dev, budget, gbm_min_len=None):
    """Score each genome once; return (sv_nn, sv_gbm, sv_skip, gt): WIS survivors under the network score and
    under the GBM-reranked score, as ((gi, record_id),start,stop,strand,length,score) lists, for threshold tuning. As at
    inference (auto_gbm), contigs shorter than ``gbm_min_len`` are not re-ranked: their network-score survivors go to
    ``sv_skip`` instead of ``sv_gbm`` (they are gated with the plain bins when the GBM bins are tuned)."""
    from gene_finder.evaluation import protocol as P

    sv_nn, sv_gbm, sv_skip, gt = [], [], [], set()
    for gi, fa, gt_rec in P.iter_annotated_genomes(files):
        gt |= {((gi, rid), *c) for rid, g in gt_rec.items() for c in g}
        for ci, rid, seq, rows in P.iter_scored_contigs(pipe, fa):
            coords = np.array([(r["start"], r["stop"], r["strand"]) for r in rows], np.int64)
            nn_score = np.array([r["score"] for r in rows], np.float32)
            rerank = gbm_min_len is None or len(seq) >= gbm_min_len
            gscore = reranker.rescore(coords, nn_score, seq, dev) if rerank else None
            passes = [(nn_score, sv_nn), (gscore, sv_gbm)] if rerank else [(nn_score, sv_nn), (nn_score, sv_skip)]
            for score_arr, bucket in passes:
                for r, s in zip(rows, score_arr):
                    r["score"] = float(s)
                for r in P.wis_survivors(rows, ci, budget):
                    bucket.append(((gi, rid), r["start"], r["stop"], r["strand"], r["length"], r["score"]))
    return sv_nn, sv_gbm, sv_skip, gt


def build_parser():
    """The ``gene-finder tune-reranker`` argument parser."""
    import argparse

    from gene_finder.inference.inference_config import InferenceConfig

    # the inference ceiling, read from the config rather than protocol (which pulls in torch for --help)
    P_ORF_MAX = InferenceConfig.__dataclass_fields__["orf_valid_length"].default[1]

    ap = argparse.ArgumentParser(prog="gene-finder tune-reranker", description=main.__doc__)
    ap.add_argument(
        "--ckpt",
        dest="checkpoints",
        nargs="+",
        required=True,
        help="checkpoint .pt paths (globs allowed)",
    )
    ap.add_argument(
        "--tune-dir",
        default=default_paths.TUNE_DIR,
        help="training genomes for the GBM + thresholds (default $DGF_TUNE_DIR, see utils.default_paths)",
    )
    ap.add_argument("--n-tune", type=int, default=32, help="genomes for threshold tuning (last N of tune-dir)")
    ap.add_argument("--n-gbm", type=int, default=50, help="genomes for GBM training (N before the tune set)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--orf-min",
        type=int,
        default=MINLEN,
        help=f"shortest ORF the thresholds are tuned over, in bp (default: {MINLEN}, the candidate "
        "enumeration floor). Lower it to calibrate a bin for short ORFs; inference must then run with the "
        "same --orf-min, which the pipeline warns about when it does not",
    )
    ap.add_argument(
        "--orf-max",
        type=int,
        default=None,
        help="longest ORF the thresholds are tuned over, in bp (default: the inference ceiling, "
        f"{P_ORF_MAX:,}). Inference must run with the same window, which the pipeline warns about when "
        "it does not",
    )
    ap.add_argument(
        "--auto-gbm-min-len",
        type=int,
        default=InferenceConfig.auto_gbm_min_len,
        help="contigs shorter than this are not re-ranked when the GBM bins are tuned (match inference's value)",
    )
    ap.add_argument(
        "--n-train-genomes",
        type=int,
        default=default_paths.N_TRAIN_GENOMES,
        help="the network trained on the first N sorted genomes of --tune-dir (build-halo-cache --n-genomes "
        "default); only recorded: gbm_tuning.overlaps_training counts the GBM / tuning genomes among them",
    )
    return ap


def main(argv=None):
    """CLI: train the GBM re-ranker + tune length thresholds (with/without GBM) per checkpoint, saving
    the sidecars inference auto-loads. Registered as ``gene_finder tune-reranker``."""
    import glob

    import torch

    from gene_finder.evaluation import genome_eval as G
    from gene_finder.evaluation import protocol as P
    from gene_finder.evaluation.metrics import len_bin
    from gene_finder.inference import thresholds_sidecar as TS
    from gene_finder.inference.checkpoint_loader import load_model
    from gene_finder.inference.post_processing.wis import DEFAULT_WIS_OVERLAP_BUDGET

    args = build_parser().parse_args(argv)
    configure_logging()

    ckpts = []
    for pat in args.checkpoints:
        ckpts.extend(sorted(glob.glob(pat)) or [pat])
    dev = torch_device(args.device)
    from gene_finder.preprocess.candidate_windows import MIN_CONTIG

    found = P.genome_files(args.tune_dir)
    allg, no_gff, too_short = usable_genomes(found, MIN_CONTIG)
    if no_gff or too_short:
        logger.info(
            f"{len(allg)} of {len(found)} genomes in {args.tune_dir} can be tuned on: "
            f"{len(no_gff)} have no .gff, {len(too_short)} have no contig >= {MIN_CONTIG:,} bp"
        )
    if not allg:
        raise SystemExit(
            f"Error: --tune-dir {args.tune_dir}: none of its {len(found)} genomes has both a .gff and a "
            f"contig of at least {MIN_CONTIG:,} bp, so there is nothing to tune on"
        )
    # None for an untouched end keeps the bare scorer build_pipeline has always made
    orf_min = None if int(args.orf_min) == MINLEN else int(args.orf_min)
    orf_max = None if args.orf_max is None or int(args.orf_max) == P.ORF_MAX else int(args.orf_max)
    want = args.n_tune + args.n_gbm
    if len(allg) < want:
        logger.warning(
            f"--n-tune {args.n_tune} + --n-gbm {args.n_gbm} asks for {want} genomes but only {len(allg)} "
            f"are usable: the two sets are smaller than requested, and the GBM sees less data"
        )
    tune_paths, gbm_paths = allg[-args.n_tune :], allg[-(args.n_tune + args.n_gbm) : -args.n_tune]
    tune_files = list(enumerate(tune_paths, start=10_000))
    logger.info(f"{len(gbm_paths)} GBM-train genomes, {len(tune_paths)} threshold-tune genomes (disjoint)")
    # Overlap with the network's training genomes is recorded (gbm_tuning.overlaps_training), not avoided
    trained = set(allg[: max(0, args.n_train_genomes)])
    overlaps = dict(
        n_train_genomes=args.n_train_genomes,
        n_gbm=sum(p in trained for p in gbm_paths),
        n_tune=sum(p in trained for p in tune_paths),
    )
    if overlaps["n_gbm"] or overlaps["n_tune"]:
        logger.warning(
            f"{overlaps['n_gbm']}/{len(gbm_paths)} GBM-train and {overlaps['n_tune']}/{len(tune_paths)} "
            f"threshold-tune genomes are among the network's first {args.n_train_genomes} training genomes"
        )

    failed = []
    for ck in ckpts:
        name = os.path.splitext(os.path.basename(ck))[0]
        try:
            model = load_model(ck, device=dev)
            pipe = P.build_pipeline(model, dev, precision="fp16", orf_min=orf_min, orf_max=orf_max)
            logger.info(f"[{name}] training GBM ...")
            rk = train_gbm(pipe, gbm_paths, device=dev)
            sv_nn, sv_gbm, sv_skip, gt = _dual_survivors(
                pipe, tune_files, rk, dev, DEFAULT_WIS_OVERLAP_BUDGET, gbm_min_len=args.auto_gbm_min_len
            )
            thr_nn = G.tune_length_cond(sv_nn, gt)
            # contigs the GBM skips are gated with the plain bins: fixed calls while the GBM bins are tuned
            fixed = {s[:4] for s in sv_skip if s[5] >= thr_nn[len_bin(s[4])]}
            # a bin with no re-ranked survivors keeps the plain threshold (its F1 is flat in the threshold)
            thr_gbm = G.tune_length_cond(sv_gbm, gt, fixed=fixed, fallback=thr_nn)
            rk.save_binary(reranker_sidecar_path(ck))
            rule = TS.gbm_tuning_rule(
                args.auto_gbm_min_len,
                n_tune=args.n_tune,
                n_gbm=args.n_gbm,
                tune_dir=os.path.basename(os.path.normpath(args.tune_dir)),
                orf_min=args.orf_min,
                orf_max=int(args.orf_max) if args.orf_max is not None else P.ORF_MAX,
                overlaps_training=overlaps,
            )
            TS.save_length_thresholds(
                TS.thresholds_sidecar_path(ck), thr_nn, n_tune=args.n_tune, thr_by_bin_gbm=thr_gbm, gbm_tuning=rule
            )
            logger.info(f"[{name}] saved reranker + dual thresholds")
            del model, pipe
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            logger.exception(f"[{name}] FAILED: {e}")
            failed.append(name)
    if failed:
        raise SystemExit(f"tune-reranker failed for {len(failed)}/{len(ckpts)} checkpoint(s): {', '.join(failed)}")


if __name__ == "__main__":
    main()
