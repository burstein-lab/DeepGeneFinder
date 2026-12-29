"""Build halo candidate caches for single-pass up+start training.

Produces the two .npz caches ``train-two-phase`` reads for the single-pass up+start models
(up=90 halo-extended, start head=60), so a single-pass GeneModel can be trained from scratch:

  * detection cache  (--out-det): annotated candidates plus --neg-per-pos (default 8) unannotated ones per
    annotated one, per record.
  * group cache      (--out-group): stop-grouped (true start + same-stop competitors share
    gid; spurious candidates as singleton gids), sorted by gid for group-aligned batches.

Each candidate stores: up (up_w + 2*halo, halo-extended for single-pass) + st (head, per-ORF
coding) + fv (codon-GC/log-len, 4) + y (in-GT) [+ gid for the group cache].
Each cache also records ``halo`` and ``train_genomes`` (the sorted FASTA basenames it was built from).

Uses the shared vectorized candidate primitives (gene_finder.preprocess.candidate_windows:
genome_candidates / up_start_windows / candidate_feats, preprocess.fasta.read_fasta) + per-record ground truth
(load_ground_truth_by_seqid: each contig gets only its own GFF genes).

Genetic code: candidates are enumerated under NCBI table 11 by default (stops TAA/TAG/TGA). ``--genetic-code 4``
(or 25; both use stops TAA/TAG) builds a slice for those genomes - TGA reads through, so their real genes are
enumerated as candidates; ``--genetic-code-map`` sets the code per genome. The window / feature / label /
negative-sampling logic is identical for every code. ``merge-halo-cache`` (:mod:`gene_finder.data.merge_halo_cache`)
concatenates such a slice onto a table-11 cache for full-table training.

CLI:  python -m gene_finder.data.build_halo_cache --train-dir ... --out-det ... --out-group ...
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from gene_finder.cli_common import finish, output_file
from gene_finder.data.ground_truth import gff_or_warn, ground_truth_for_record, load_ground_truth_by_seqid
from gene_finder.evaluation.metrics import bio_stop
from gene_finder.model import required_halo
from gene_finder.preprocess.candidate_windows import (
    MIN_CONTIG,
    MINLEN,
    candidate_feats,
    genome_candidates,
    up_start_windows,
)
from gene_finder.preprocess.fasta import list_genomes, read_fasta
from gene_finder.utils.default_paths import N_TRAIN_GENOMES, TRAIN_DIR

DEFAULT_UP = 90  # upstream window (bp) before the halo extension
DEFAULT_HEAD = 60  # start-tower window (bp)
HALO = required_halo(7, (1, 4, 16))  # 64 - the halo of the default GeneModel upstream tower

DEFAULT_GENETIC_CODE = 11
SUPPORTED_GENETIC_CODES = (4, 11, 25)  # the prokaryotic tables the codon-table classifier / inference support


def genome_candidates_for_code(seq, genetic_code=DEFAULT_GENETIC_CODE, min_len=MINLEN):
    """``(cands, fwd, rcv, n)`` like :func:`genome_candidates`, enumerated under NCBI ``genetic_code``.

    Uses the same stop / start sets as inference with an explicit ``--genetic-code`` (``stop_set_for`` /
    ``start_set_for``: table 4/25 -> stops TAA/TAG, starts ATG/GTG/TTG). Table 11 delegates to the module-level
    :func:`genome_candidates`."""
    genetic_code = int(genetic_code)
    if genetic_code == DEFAULT_GENETIC_CODE:
        return genome_candidates(seq, min_len)
    if genetic_code not in SUPPORTED_GENETIC_CODES:
        raise ValueError(f"genetic code {genetic_code} not supported (choose from {SUPPORTED_GENETIC_CODES})")
    from gene_finder.codon_table.classifier import start_set_for, stop_set_for

    return genome_candidates(
        seq, min_len, start_codons=start_set_for(genetic_code), stop_codons=stop_set_for(genetic_code)
    )


def _code_for(fa, genetic_code):
    """Genetic code of genome ``fa``: ``genetic_code`` is an int (all genomes) or a ``{name: code}`` map keyed
    by the FASTA basename with or without its extension; genomes not in the map use the ``None`` entry
    (default table 11)."""
    if isinstance(genetic_code, dict):
        base = os.path.basename(fa)
        stem = os.path.splitext(base)[0]
        fallback = genetic_code.get(None, DEFAULT_GENETIC_CODE)
        return int(genetic_code.get(base, genetic_code.get(stem, fallback)))
    return int(genetic_code)


def _candidates(seq, code):
    # table 11: the module-level genome_candidates; other codes: genome_candidates_for_code
    return genome_candidates(seq) if code == DEFAULT_GENETIC_CODE else genome_candidates_for_code(seq, code)


def load_genetic_code_map(path):
    """Read a ``genome<TAB/space>code`` table (``#`` comments allowed) -> ``{genome: code}``."""
    out = {}
    with open(path) as fh:
        for line in fh:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            name, code = line.split()[:2]
            code = int(code)
            if code not in SUPPORTED_GENETIC_CODES:
                raise ValueError(f"{path}: genetic code {code} for {name} not in {SUPPORTED_GENETIC_CODES}")
            out[name] = code
    return out


def halo_windows(fwd, rcv, n, cands, up_w, head_w):
    """up (halo-extended for single-pass) + start. Thin wrapper over the shared
    up_start_windows with halo=HALO (single source of the window-gather logic)."""
    return up_start_windows(fwd, rcv, n, cands, up_w, head_w, halo=HALO)


def _require_candidates(chunks, cache, n_fastas):
    """Fail with a clear message (not numpy's "need at least one array to concatenate") when no genome gave a
    candidate."""
    if not chunks:
        raise SystemExit(
            f"build-halo-cache: no {cache} candidates from {n_fastas} FASTA file(s): each genome needs a <stem>.gff "
            f"next to it, a record >= {MIN_CONTIG:,} bp and at least one annotated CDS among its candidates"
        )


def build_detection(fastas, up_w, head_w, neg_per_pos, max_total, seed, genetic_code=DEFAULT_GENETIC_CODE):
    """Detection cache: per FASTA record (contig >= MIN_CONTIG), up to ``pos_cap`` annotated candidates plus
    ``neg_per_pos`` unannotated ones per kept positive. The caps are derived from ``max_total / n_genomes`` but
    applied per record, so a multi-record genome can contribute more; the result is then subsampled to
    ``max_total``."""
    rng = np.random.default_rng(seed)
    UP, ST, FV, Y = [], [], [], []
    per_g = max(neg_per_pos + 1, max_total // max(1, len(fastas)))
    pos_cap = max(1, per_g // (neg_per_pos + 1))
    total = 0
    for k, fa in enumerate(fastas):
        gff = gff_or_warn(fa)
        if gff is None:
            continue
        gt_by_seq = load_ground_truth_by_seqid(gff, "gff")
        code = _code_for(fa, genetic_code)
        records = read_fasta(fa)
        for rid, seq in records.items():
            if len(seq) < MIN_CONTIG:
                continue
            gt = ground_truth_for_record(gt_by_seq, rid, fasta_ids=list(records))
            cands, fwd, rcv, n = _candidates(seq, code)
            pos = [c for c in cands if c in gt]
            neg = [c for c in cands if c not in gt]
            if not pos:
                continue
            rng.shuffle(pos)
            rng.shuffle(neg)
            npos = min(len(pos), pos_cap)
            cl = pos[:npos] + neg[: neg_per_pos * npos]
            u, s = halo_windows(fwd, rcv, n, cl, up_w, head_w)
            UP.append(u)
            ST.append(s)
            FV.append(candidate_feats(cl, fwd, rcv, n))
            Y.extend(1 if c in gt else 0 for c in cl)
            total += len(cl)
        if (k + 1) % 50 == 0:
            print(f"    [det] {k+1}/{len(fastas)} genomes, {total:,} cands", flush=True)
    _require_candidates(UP, "detection", len(fastas))
    up, st, fv, y = np.concatenate(UP), np.concatenate(ST), np.concatenate(FV), np.array(Y, np.int64)
    idx = rng.permutation(len(y))[:max_total]
    return up[idx], st[idx], fv[idx], y[idx]


def build_group(fastas, up_w, head_w, neg_mult, max_total, seed, genetic_code=DEFAULT_GENETIC_CODE):
    """Stop-group cache: per FASTA record, whole same-stop groups that contain an annotated start (shared gid),
    then up to ``neg_mult`` x (number of such groups) other candidates as singleton gids, within a ``per_g`` budget
    (derived from ``max_total / n_genomes``, applied per record); trimmed to whole groups within ``max_total``."""
    rng = np.random.default_rng(seed)
    UP, ST, FV, Y, GID = [], [], [], [], []
    gid = 0
    total = 0
    # Candidate budget (max_total / genomes, applied per FASTA record) so the running total stays bounded near
    # max_total for single-record genomes instead of accumulating every candidate before trimming.
    per_g = max(256, max_total // max(1, len(fastas)))
    for k, fa in enumerate(fastas):
        gff = gff_or_warn(fa)
        if gff is None:
            continue
        gt_by_seq = load_ground_truth_by_seqid(gff, "gff")
        code = _code_for(fa, genetic_code)
        records = read_fasta(fa)
        for rid, seq in records.items():
            if len(seq) < MIN_CONTIG:
                continue
            gt = ground_truth_for_record(gt_by_seq, rid, fasta_ids=list(records))
            cands, fwd, rcv, n = _candidates(seq, code)
            # group candidates by (strand, biological-stop)
            groups = {}
            for c in cands:
                s, e, strand = c
                key = bio_stop(s, e, strand)
                groups.setdefault(key, []).append(c)
            real, singles = [], []
            for members in groups.values():
                if len(members) >= 2 and any(c in gt for c in members):  # real listwise group
                    real.append(members)
                else:
                    singles.extend(members)
            rng.shuffle(real)
            rng.shuffle(singles)
            # real groups first (the listwise signal: true start + same-stop competitors, shared gid),
            # then spurious candidates as singleton gids (detection negatives) - capped to per_g per record.
            sel, sel_gid, cnt, n_real = [], [], 0, 0
            for members in real:
                if cnt + len(members) > per_g:
                    break
                sel.extend(members)
                sel_gid.extend([gid] * len(members))
                gid += 1
                cnt += len(members)
                n_real += 1
            n_singletons = min(neg_mult * max(1, n_real), per_g - cnt)
            for c in singles[: max(0, n_singletons)]:
                sel.append(c)
                sel_gid.append(gid)
                gid += 1
                cnt += 1
            if not sel:
                continue
            u, s = halo_windows(fwd, rcv, n, sel, up_w, head_w)
            UP.append(u)
            ST.append(s)
            FV.append(candidate_feats(sel, fwd, rcv, n))
            Y.extend(1 if c in gt else 0 for c in sel)
            GID.extend(sel_gid)
            total += len(sel)
        if (k + 1) % 50 == 0:
            print(f"    [group] {k+1}/{len(fastas)} genomes, {total:,} cands, {gid:,} groups", flush=True)
    _require_candidates(UP, "group", len(fastas))
    up, st, fv, y, g = (
        np.concatenate(UP),
        np.concatenate(ST),
        np.concatenate(FV),
        np.array(Y, np.int64),
        np.array(GID, np.int64),
    )
    if len(y) > max_total:
        # trim by whole groups (g is built ascending): keep every group before the one that holds index
        # max_total, which is dropped whole, so at most max_total candidates remain
        keep = g < g[max_total]
        up, st, fv, y, g = up[keep], st[keep], fv[keep], y[keep], g[keep]
    order = np.argsort(g, kind="stable")  # sort by gid for group-aligned batching
    return up[order], st[order], fv[order], y[order], g[order]


def build_parser() -> argparse.ArgumentParser:
    """The ``gene-finder build-halo-cache`` argument parser; built here so the CLI conventions can be tested."""
    ap = argparse.ArgumentParser(description="Build single-pass up+start halo caches.")
    ap.add_argument(
        "--train-dir",
        default=TRAIN_DIR,
        help="genome dir(s) of {name}.fasta + {name}.gff, comma-separated (default: $DGF_TRAIN_DIR, else "
        "$DGF_TUNE_DIR, else <repo>/work/ncbi_train_v3; see gene_finder.utils.default_paths)",
    )
    ap.add_argument(
        "--n-genomes",
        type=int,
        default=N_TRAIN_GENOMES,
        help=f"use the first N genomes (default: {N_TRAIN_GENOMES}, ncbi_train_v3's training split). Applied AFTER joining "
        "comma-separated --train-dir lists (each dir sorted, dirs in the given order), so a cap below the total "
        "drops the LAST dirs' genomes -- a warning lists them; raise it to keep every dir",
    )
    ap.add_argument(
        "--up",
        type=int,
        default=DEFAULT_UP,
        help="bases of upstream sequence kept per candidate (the model's upstream window)",
    )
    ap.add_argument(
        "--head",
        type=int,
        default=DEFAULT_HEAD,
        help="bases of the ORF head kept per candidate (the model's start window)",
    )
    ap.add_argument(
        "--neg-per-pos",
        type=int,
        default=8,
        help="detection cache: unannotated candidates kept per annotated one (per record); group cache: singleton "
        "negatives per real stop group (per record). Default 8",
    )
    ap.add_argument(
        "--max-det", type=int, default=22_000_000, help="cap on detection-cache rows, to bound the file's size"
    )
    ap.add_argument(
        "--max-group", type=int, default=7_000_000, help="cap on group-cache rows, to bound the file's size"
    )
    ap.add_argument(
        "--out-det", metavar="PATH", default="cache/sp_up90st60_det.npz", help="where the detection cache is written"
    )
    ap.add_argument(
        "--out-group",
        metavar="PATH",
        default="cache/sp_up90st60_group.npz",
        help="where the group (same-stop competitors) cache is written",
    )
    ap.add_argument(
        "--seed", type=int, default=0, help="seed for the negative sampling, so a cache can be rebuilt as it was"
    )
    only = ap.add_mutually_exclusive_group()
    only.add_argument(
        "--group-only",
        action="store_true",
        help="skip the detection cache (reuse existing) - build only the group cache",
    )
    only.add_argument("--det-only", action="store_true", help="build only the detection cache")
    ap.add_argument(
        "--genetic-code",
        type=int,
        default=DEFAULT_GENETIC_CODE,
        choices=SUPPORTED_GENETIC_CODES,
        help="NCBI table used to enumerate candidates for every genome (default: 11; 4/25 = TGA read-through, "
        "stops TAA/TAG). Overridden per genome by --genetic-code-map.",
    )
    ap.add_argument(
        "--genetic-code-map",
        default=None,
        help="TSV 'genome<TAB>code' (genome = FASTA basename, with or without extension); listed genomes use "
        "that code, the rest --genetic-code",
    )
    ap.add_argument(
        "--fasta-ext",
        metavar="EXT",
        default=".fasta",
        help="genome FASTA extension globbed in --train-dir (default: .fasta; e.g. .fna). The GFF is <stem>.gff",
    )

    return finish(ap)


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)

    # comma-separated dirs allowed: each dir sorted, dirs concatenated in the order given
    dirs = [d for d in str(args.train_dir).split(",") if d]
    per_dir = [list_genomes(d, args.fasta_ext) for d in dirs]
    fastas = [f for fs in per_dir for f in fs][: args.n_genomes]
    if not fastas:
        ap.error(f"no *{args.fasta_ext} files in --train-dir {args.train_dir} (see --fasta-ext)")
    if len(dirs) > 1:
        kept, dropped = set(fastas), []
        for d, fs in zip(dirs, per_dir):
            n_kept = sum(f in kept for f in fs)
            if n_kept < len(fs):
                dropped.append(f"{d}: {n_kept}/{len(fs)} kept")
        if dropped:
            print(
                f"WARNING: --n-genomes {args.n_genomes} is applied after joining the --train-dir list, so genomes "
                f"of later dirs are dropped ({'; '.join(dropped)}); raise --n-genomes to use them",
                flush=True,
            )
    code = args.genetic_code
    if args.genetic_code_map:
        code_map = load_genetic_code_map(args.genetic_code_map)
        code = {None: args.genetic_code, **code_map}
    # The outputs up front, so a long build cannot fail at save time on a missing --out-group directory.
    outs = ([] if args.group_only else [("--out-det", args.out_det)]) + (
        [] if args.det_only else [("--out-group", args.out_group)]
    )
    for flag, out in outs:
        output_file(out, flag)
    # The training genomes, recorded in both caches so train-two-phase can check that its held-out
    # model-selection / threshold genomes are disjoint from them.
    train_genomes = np.array(sorted(os.path.basename(f) for f in fastas))
    codes = sorted({_code_for(f, code) for f in fastas})
    print(
        f"building halo caches: {len(fastas)} genomes, up={args.up} head={args.head} halo={HALO} "
        f"genetic code(s)={codes}",
        flush=True,
    )

    if not args.group_only:
        print("== detection cache ==", flush=True)
        up, st, fv, y = build_detection(
            fastas, args.up, args.head, args.neg_per_pos, args.max_det, args.seed, genetic_code=code
        )
        np.savez(args.out_det, up=up, st=st, fv=fv, y=y, halo=np.int64(HALO), train_genomes=train_genomes)
        print(f"  saved {args.out_det}: {len(y):,} cands ({y.mean():.1%} pos) up{up.shape} st{st.shape}", flush=True)
        del up, st, fv, y
    if args.det_only:
        return

    print("== group cache ==", flush=True)
    up, st, fv, y, g = build_group(
        fastas, args.up, args.head, args.neg_per_pos, args.max_group, args.seed, genetic_code=code
    )
    np.savez(args.out_group, up=up, st=st, fv=fv, y=y, gid=g, halo=np.int64(HALO), train_genomes=train_genomes)
    print(f"  saved {args.out_group}: {len(y):,} cands, {len(set(g.tolist())):,} groups", flush=True)


if __name__ == "__main__":
    main()
