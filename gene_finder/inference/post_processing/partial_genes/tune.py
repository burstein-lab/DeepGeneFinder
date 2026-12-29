"""``gene-finder tune-partial``: build the partial-gene assets of a checkpoint.

The partial-gene classifiers take the model's own raw scores as features and their thresholds are tuned per model (as
``tune-reranker`` does for the re-ranker), so every shipped checkpoint needs its own bundle. Steps:

1. pick the tuning genomes from a training-genome directory (``*.fasta`` + ``*.gff``): by default a seeded,
   genus-spread random pick among the genomes the network did NOT train on (the first ``--n-train-genomes``
   sorted genomes -- build-halo-cache's ``--n-genomes`` default, 668 -- or the names in ``--training-list`` are
   excluded); ``--tune-genomes`` for an explicit list; ``--alphabetical-last`` picks the alphabetically last
   ``--n-tune`` (16) (the shipped bundles' recipe: ``wiki/Training.md``, "Partial-gene assets"). A picked genome
   that the network trained on is logged as a warning;
2. build the GC-binned hexamer table from the other genomes (``--hexamer-genomes`` evenly spaced, default 150) --
   model-independent, so ``--hexamer-table`` can reuse an existing ``v3_hexamer.bin``;
3. tile the tuning genomes into fragments (1/2/5/20/100 kb, capped, seeded: :mod:`gene_finder.data.partial_fragments`);
4. score complete + 3'-open candidates with the checkpoint through the shared inference core (raw scores cached per
   fragment length in ``--work-dir``);
5. compute the partial-gene features (:mod:`gene_finder.inference.post_processing.partial_genes.core`) and labels
   (:mod:`gene_finder.evaluation.fragment_scoring` gene classes);
6. fit the 3 ``HistGradientBoostingClassifier`` models out-of-fold by genome (4 folds) and tune the call parameters
   on the out-of-fold probabilities (objective: mean P2 F1 over fragment lengths) in two stages (stage A: 5' scorer,
   stage B: 3'-open + both-open);
7. export ``v3_bundle.json`` + ``v3_hexamer.bin`` (the format ``gene_finder_cpp`` reads) and verify the numpy
   tree inference against sklearn on every tuning row (``verify_trees.json``).

sklearn is needed here only (fitting); inference runs the exported flat trees in numpy / C++.

    python -m gene_finder tune-partial --ckpt models/genemodel/lean_cl1_edge.pt --train-dir /path/to/ncbi_train_v3
    # -> models/genemodel/lean_cl1_edge.partial/{v3_bundle.json, v3_hexamer.bin, verify_trees.json}
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import logging
import multiprocessing as mp
import os
import pickle
import random
import re
import time
from typing import Collection, Dict, List, Optional, Sequence, Tuple

import numpy as np

from gene_finder.cli_common import add_model_or_ckpt, device_name, finish, removed_option, resolved_ckpt
from gene_finder.codon_table.classifier import start_set_for, stop_set_for
from gene_finder.data import partial_fragments as PF
from gene_finder.data.ground_truth import read_gff_genes
from gene_finder.evaluation import fragment_scoring as S
from gene_finder.inference.post_processing.partial_genes import assets as A
from gene_finder.inference.post_processing.partial_genes import core as V
from gene_finder.preprocess import fasta as FA
from gene_finder.preprocess.fasta import GENOME_FASTA_EXTS, read_fasta, revcomp
from gene_finder.utils import default_paths
from gene_finder.utils.hashing import sha256_file
from gene_finder.utils.runtime import configure_logging

logger = logging.getLogger(__name__)

N_TUNE_GENOMES = 16
N_TRAIN_GENOMES = default_paths.N_TRAIN_GENOMES  # build-halo-cache --n-genomes default
N_HEXAMER_GENOMES = 150
NFOLD = 4
LOCK_MIN_LEN = 20000
HEX_GRID = np.round(np.arange(0.20, 0.761, 0.01), 2)
HEX_GC_HALF_WIDTH = 0.04
# stage-A starting point (dc, raw-score tp3)
STAGE_A_DC = 0.0
STAGE_A_TP3 = 0.6


# ============================================================================= genome selection
def list_genomes(train_dir: str) -> List[Tuple[str, str, str]]:
    """``(name, fasta, gff)`` for every ``*.fasta`` in ``train_dir`` (sorted by path)."""
    fas = FA.list_genomes(train_dir, ".fasta")
    from gene_finder.data.ground_truth import gff_for

    return [(os.path.basename(f)[:-6], f, gff_for(f)) for f in fas]


def genus_of(name: str) -> str:
    return name.split("_")[0].lower()


def training_genome_names(
    genomes: Sequence[Tuple[str, str, str]], n_train: int = N_TRAIN_GENOMES, training_list: Optional[str] = None
) -> set:
    """Names of the genomes the network trained on: those listed in ``training_list`` (one name per line, ``#``
    comments; FASTA basenames with or without extension), else the first ``n_train`` of ``genomes`` (sorted by
    path, as build-halo-cache takes ``sorted(glob(*.fasta))[:n_genomes]``). ``n_train <= 0`` and no list = none."""
    if training_list:
        out = set()
        with open(training_list) as fh:
            for line in fh:
                x = line.split("#", 1)[0].strip()
                if x:
                    b = os.path.basename(x)
                    out.add(b.rsplit(".", 1)[0] if b.endswith(GENOME_FASTA_EXTS) else b)
        return out
    return {g[0] for g in list(genomes)[: max(0, int(n_train))]}


def pick_tune_genomes(
    genomes: Sequence[Tuple[str, str, str]],
    n: int = N_TUNE_GENOMES,
    seed: int = 0,
    alphabetical_last: bool = False,
    names: Optional[Sequence[str]] = None,
    exclude_genera: Sequence[str] = (),
    exclude_names: Collection[str] = (),
) -> List[Tuple[str, str, str]]:
    """Tuning genomes, returned in sorted-name order (the order fixes the fold assignment and the fragments).

    * ``names``: an explicit list (each must exist);
    * ``alphabetical_last``: the alphabetically last ``n``;
    * default: seeded genus-spread pick -- genera (first name token) shuffled with ``random.Random(seed)``, one
      random genome from each of the first ``n`` genera (genomes without a GFF, ``exclude_genera`` and
      ``exclude_names`` -- the network's training genomes, :func:`training_genome_names` -- skipped).
    ``exclude_names`` only restricts the default pick; the caller warns when an explicit / alphabetical pick overlaps it.
    """
    by_name = {g[0]: g for g in genomes}
    if names:
        missing = [x for x in names if x not in by_name]
        if missing:
            raise SystemExit(f"--tune-genomes not found in --train-dir: {missing[:5]}")
        out = [by_name[x] for x in names]
    elif alphabetical_last:
        out = list(genomes)[-n:]
    else:
        excl = {g.lower() for g in exclude_genera}
        skip = set(exclude_names)
        groups: Dict[str, List[Tuple[str, str, str]]] = {}
        for g in genomes:
            if os.path.exists(g[2]) and genus_of(g[0]) not in excl and g[0] not in skip:
                groups.setdefault(genus_of(g[0]), []).append(g)
        rng = random.Random(seed)
        genera = sorted(groups)
        rng.shuffle(genera)
        if len(genera) < n:
            raise SystemExit(
                f"only {len(genera)} genera available for {n} tuning genomes"
                + (
                    f" after excluding {len(skip)} training genomes (--n-train-genomes / --training-list; "
                    "--n-train-genomes 0 disables the exclusion)"
                    if skip
                    else ""
                )
            )
        out = [rng.choice(groups[x]) for x in genera[:n]]
    return sorted(out, key=lambda g: g[1])


def hexamer_genome_pool(genomes, tune, n: int = N_HEXAMER_GENOMES):
    """Evenly spaced pick (``np.linspace``) of ``n`` genomes from the catalogue minus the tuning genomes."""
    tn = {g[0] for g in tune}
    rest = [g for g in genomes if g[0] not in tn]
    if not rest:
        raise SystemExit("no genome left for the hexamer table")
    idx = np.linspace(0, len(rest) - 1, min(n, len(rest))).astype(int)
    return [rest[i] for i in idx]


_ACCESSION_STEM = re.compile(r"^(GC[AF]|NZ|NC)_", re.IGNORECASE)
_GENUS_SKIP = {"candidatus", "uncultured", "unclassified", "[candidatus]"}


def _genus_from_fasta_header(path: str) -> Optional[str]:
    """Genus from the first FASTA header (``>NZ_CP0001.1 Escherichia coli strain K-12 ...`` -> ``escherichia``)."""
    try:
        with open(path) as fh:
            line = fh.readline()
    except OSError:
        return None
    toks = [t.strip("[]'\",") for t in line[1:].split()[1:]] if line.startswith(">") else []
    for t in toks:
        if t.lower() in _GENUS_SKIP:
            continue
        return t.lower() if t[:1].isalpha() else None
    return None


def exclude_genera_from_dirs(dirs: Sequence[str]) -> List[str]:
    """Genera of the genomes in ``dirs`` (``*.fasta`` / ``*.fna`` / ``*.gff``). Named genomes (``genus_species``)
    give the first name token; accession-named ones (``GCF_000005845.2``) give the first organism word of their
    FASTA header -- their stem has no genus. An accession-named genome whose genus cannot be read is warned about
    (it excludes nothing)."""
    out, unresolved = set(), []
    for d in dirs:
        fastas = {}
        for f in FA.list_genomes(d, ".fasta", ".fna"):
            fastas.setdefault(os.path.basename(f).rsplit(".", 1)[0], f)
        stems = set(fastas) | {os.path.basename(f).rsplit(".", 1)[0] for f in glob.glob(os.path.join(d, "*.gff"))}
        for stem in sorted(stems):
            if not _ACCESSION_STEM.match(stem):
                out.add(genus_of(stem))
                continue
            genus = _genus_from_fasta_header(fastas[stem]) if stem in fastas else None
            if genus:
                out.add(genus)
            else:
                unresolved.append(os.path.join(d, stem))
    if unresolved:
        logger.warning(
            "--exclude-dir: no genus for %d accession-named genome(s) (no FASTA header organism), not excluded: %s",
            len(unresolved),
            unresolved[:5],
        )
    return sorted(out)


# ============================================================================= hexamer table
def genome_hexamer_counts(fasta: str, gff: str):
    """(coding counts, background counts, genome GC) -- coding = codon-aligned hexamers inside annotated CDS
    (start .. stop-3, reading orientation); background = every hexamer on both strands."""
    seqs = read_fasta(fasta, upper=False)
    genes = read_gff_genes(gff)
    cod = np.zeros(4096, np.int64)
    bg = np.zeros(4096, np.int64)
    gc_n = at_n = 0
    for name, s in seqs.items():
        s = V.norm_seq(s)
        n = len(s)
        # the inference path's hexamer track (core.hex_track): one id per base, so a non-ACGT byte only invalidates
        # the hexamers covering it and never shifts later positions
        fw, rv = V.hex_track(s), V.hex_track(revcomp(s))
        for t in (fw, rv):
            v = t[t >= 0]
            bg += np.bincount(v, minlength=4096)
        gc_n += s.count("G") + s.count("C")
        at_n += s.count("A") + s.count("T")
        for a, b, st in genes.get(name, ()):
            if a < 0 or b > n or b - a < 12:
                continue
            if st == 1:
                pos = np.arange(a, b - 3 - 5, 3)
                t = fw
            else:
                pos = np.arange(n - b, n - a - 3 - 5, 3)
                t = rv
            pos = pos[(pos >= 0) & (pos < len(t))]
            v = t[pos]
            cod += np.bincount(v[v >= 0], minlength=4096)
    return cod, bg, gc_n / max(1, gc_n + at_n)


def _hex_counts_job(g):
    return genome_hexamer_counts(g[1], g[2])


def build_hexamer_table(pool, workers: int = 8) -> Tuple[A.HexTable, Dict]:
    """GC-binned LLR tables pooled over genomes within +-0.04 GC of each grid point (>= 3 genomes, else the 3
    nearest); LLR = log((c+1)/sum) - log((b+1)/sum) as float32, then quantised to int32 fixed point."""
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as p:
            res = p.map(_hex_counts_job, pool)
    else:
        res = [_hex_counts_job(g) for g in pool]
    COD = np.array([r[0] for r in res], float)
    BG = np.array([r[1] for r in res], float)
    GC = np.array([r[2] for r in res])
    tabs = np.zeros((len(HEX_GRID), 4096), np.float32)
    for i, g in enumerate(HEX_GRID):
        w = np.abs(GC - g) <= HEX_GC_HALF_WIDTH
        if w.sum() < 3:
            w = np.zeros(len(GC), bool)
            w[np.argsort(np.abs(GC - g))[:3]] = True
        c, b = COD[w].sum(0) + 1, BG[w].sum(0) + 1
        tabs[i] = np.log(c / c.sum()) - np.log(b / b.sum())
    ht = A.HexTable.from_float_tables(HEX_GRID, tabs)
    qerr = float(np.abs(ht.q / 2.0**V.HEX_SCALE_LOG2 - tabs.astype(np.float64)).max())
    return ht, dict(genomes=[g[0] for g in pool], genome_gc=GC.tolist(), quantization_max_abs_err=qerr)


# ============================================================================= raw scores
def device_tag(device: str) -> str:
    """The scoring device as it affects the raw scores: ``cpu``, or ``cuda:<GPU name>`` (fp16/bf16 kernels, and so
    the scores' low bits, differ between GPU models; ``cuda`` and ``cuda:0`` on the same GPU are the same)."""
    import torch

    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return dev.type
    return f"cuda:{torch.cuda.get_device_name(dev.index if dev.index is not None else torch.cuda.current_device())}"


def raw_cache_key(frags_L, ckpt_sha256: str, precision: str, table: int, pack_bp: int, device: str) -> Dict:
    """What the raw rows of one fragment length depend on: the fragments (genome / contig / coordinates -- they fix
    the tiling seed's outcome), the checkpoint bytes, the autocast precision, the genetic code, the packing and the
    scoring device (:func:`device_tag`)."""
    import hashlib

    fr = json.dumps([[f["gname"], f["contig"], int(f["f0"]), int(f["f1"])] for f in frags_L], separators=(",", ":"))
    return dict(
        fragments_sha256=hashlib.sha256(fr.encode()).hexdigest(),
        n_fragments=len(frags_L),
        tune_seed_base=PF.TUNE_SEED_BASE,
        ckpt_sha256=ckpt_sha256,
        precision=precision,
        genetic_code=int(table),
        pack_bp=int(pack_bp),
        device=str(device),
    )


def read_keyed_raw_cache(path: str, key: Dict):
    """Rows of a ``raw_tune_<L>.pkl`` written by :func:`write_keyed_raw_cache` under the same ``key``, else None
    (absent, not a keyed cache, or stale: different fragments / ckpt / precision / ...)."""
    if not os.path.exists(path):
        return None
    with open(path, "rb") as fh:
        d = pickle.load(fh)
    if not isinstance(d, dict) or d.get("key") != key:
        old = d.get("key") if isinstance(d, dict) else None
        diff = sorted(k for k in key if not old or old.get(k) != key[k])
        logger.info("%s: stale raw-score cache (differs in %s); rescoring", path, diff or "format")
        return None
    return d["rows"]


def write_keyed_raw_cache(path: str, key: Dict, rows) -> None:
    with open(path, "wb") as fh:
        pickle.dump(dict(key=key, rows=rows), fh)


def build_scoring_pipeline(ckpt: str, device: str, precision: str):
    import torch

    from gene_finder.evaluation.protocol import build_pipeline
    from gene_finder.inference.checkpoint_loader import load_model

    dev = torch.device(device)
    return build_pipeline(load_model(ckpt, device=dev), dev, precision=precision)


def score_fragments(pipeline, seqs: Sequence[str], table: int, pack_bp: int):
    from gene_finder.inference.post_processing.partial_genes.candidates import score_rows_packed

    return score_rows_packed(pipeline, seqs, table=table, pack_bp=pack_bp)


# ============================================================================= features + labels
def labels5(groups, gc, min_inside: int = S.MIN_INSIDE):
    """1 iff strand+stop matches a 5'-cut gene with >= min_inside bp inside; 2 = a contained gene's stop; else 0."""
    g5 = {(g[2], S.stop_of(*g[:3])) for g in gc["cut5"] if g[3] >= min_inside}
    gcn = {(g[2], S.stop_of(*g[:3])) for g in gc["contained"]}
    y = []
    for st, f, end, lo, hi in groups:
        k = (st, S.stop_of(lo, hi, st))
        y.append(1 if k in g5 else (2 if k in gcn else 0))
    return np.array(y, np.int64)


def labels3(rows3, full, gc, min_inside: int = S.MIN_INSIDE):
    """y3: P3 row's (strand, start) matches a 3'-cut gene with >= min_inside inside. yf: a spanning gene on the same
    strand and frame as the fully open frame."""
    g3 = {(g[2], S.start_of(*g[:3])) for g in gc["cut3"] if g[3] >= min_inside}
    y3 = np.array([1 if (st, S.start_of(a, b, st)) in g3 else 0 for a, b, st in rows3], np.int64)
    yf = []
    for lo, hi, st in full:
        ok = 0
        for g in gc["spanning"]:
            if g[2] != st:
                continue
            if st == 1 and (g[0] - lo) % 3 == 0:
                ok = 1
            if st == -1 and (hi - g[1]) % 3 == 0:
                ok = 1
        yf.append(ok)
    return y3, np.array(yf, np.int64)


_W: Dict = {}


def _feat_job(args):
    seq, CR, P3, gc = args
    cf = V.contig_features(seq, CR, P3, _W["hex"], _W["table"], _W["thr"], with_open_flags=True)
    y5 = labels5(cf.groups, gc) if cf.groups else np.zeros(0, np.int64)
    rows3 = [(int(r[0]), int(r[1]), int(r[2])) for r in V.as_rows(P3)]
    y3, yf = labels3(rows3, cf.full, gc)
    return cf, y5, rows3, y3, yf


def build_features(frags, seqs, raw, gindex, hex_table, thr_bins, table: int = 11, workers: int = 8):
    """Feature/label table in the fixed row order (length, fragment, group) + per-fragment prepared state."""
    items, keys = [], []
    for L in frags:
        for i, (f, s) in enumerate(zip(frags[L], seqs[L])):
            Lf = f["f1"] - f["f0"]
            gc = S.gene_classes(gindex[f["gname"]].overlapping(f["contig"], f["f0"], f["f1"]), Lf)
            CR, P3 = raw[L][i]
            items.append((s, V.as_rows(CR), V.as_rows(P3), gc))
            keys.append((L, i, f["gname"]))
    _W.update(hex=hex_table, table=table, thr=list(thr_bins))
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as p:
            res = p.map(_feat_job, items, chunksize=256)
    else:
        res = [_feat_job(a) for a in items]
    out = dict(keys5=[], groups=[], X5=[], y5=[], keys3=[], rows3=[], X3=[], y3=[], keysf=[], full=[], XF=[], yf=[])
    prepared = {}
    for k, (cf, y5, rows3, y3, yf) in zip(keys, res):
        prepared[(k[0], k[1])] = cf.prepared
        for g, x, y in zip(cf.groups, cf.X5, y5):
            out["keys5"].append(k)
            out["groups"].append(g)
            out["X5"].append(x)
            out["y5"].append(y)
        for g, x, y in zip(rows3, cf.X3, y3):
            out["keys3"].append(k)
            out["rows3"].append(g)
            out["X3"].append(x)
            out["y3"].append(y)
        for g, x, y in zip(cf.full, cf.XF, yf):
            out["keysf"].append(k)
            out["full"].append(g)
            out["XF"].append(x)
            out["yf"].append(y)
    out["X5"] = np.array(out["X5"]).reshape(-1, len(V.F5_NAMES))
    out["X3"] = np.array(out["X3"]).reshape(-1, len(V.F3_NAMES))
    out["XF"] = np.array(out["XF"]).reshape(-1, len(V.FF_NAMES))
    for k in ("y5", "y3", "yf"):
        out[k] = np.array(out[k], np.int64)
    out["n_contigs"] = len(keys)
    return out, prepared


# ============================================================================= fitting
def gbm():
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0, random_state=0
    )


def fit_oof(keys, X, y, nfold: int = NFOLD):
    """Genome folds (sorted genome names, fold = rank % nfold) -> out-of-fold probabilities + a model on all rows."""
    genomes = sorted({k[2] for k in keys})
    fold = {g: i % nfold for i, g in enumerate(genomes)}
    fk = np.array([fold[k[2]] for k in keys])
    oof = np.zeros(len(y))
    for k in range(nfold):
        m = gbm().fit(X[fk != k], y[fk != k])
        oof[fk == k] = m.predict_proba(X[fk == k])[:, 1]
    return oof, gbm().fit(X, y)


def _ranges(keys):
    out: Dict = {}
    for j, k in enumerate(keys):
        cid = (k[0], k[1])
        if cid in out:
            out[cid][1] = j + 1
        else:
            out[cid] = [j, j + 1]
    return {k: tuple(v) for k, v in out.items()}


class TuneState:
    """Prepared fragments + per-fragment ranges into the feature arrays (for repeated calling during tuning)."""

    def __init__(self, frags, gindex, F, prepared):
        self.fr, self.gi = frags, gindex
        self.ids = [(L, i) for L in frags for i in range(len(frags[L]))]
        self.q = prepared
        self.r5, self.r3, self.rf = _ranges(F["keys5"]), _ranges(F["keys3"]), _ranges(F["keysf"])
        self.groups, self.full = F["groups"], F["full"]

    def calls(self, prm, p5, p3, pf):
        out, e = {}, (0, 0)
        for cid in self.ids:
            a5, b5 = self.r5.get(cid, e)
            a3, b3 = self.r3.get(cid, e)
            af, bf = self.rf.get(cid, e)
            c, _ = V.decide_calls(
                self.q[cid],
                self.groups[a5:b5],
                p5[a5:b5],
                p3[a3:b3] if p3 is not None else None,
                self.full[af:bf],
                pf[af:bf] if pf is not None else [],
                prm,
            )
            out[cid] = c
        return out

    def score(self, calls):
        return {L: S.score(self.fr[L], [calls[(L, i)] for i in range(len(self.fr[L]))], self.gi) for L in self.fr}


def objective(res) -> float:
    return float(np.mean([res[L]["P2"]["F1"] for L in res]))


_G: Dict = {}


def _ev(prm):
    st = _G["st"]
    res = st.score(st.calls(prm, _G["p5"], _G["p3"], _G["pf"]))
    return dict(prm, obj=objective(res))


def _pmap(cfgs, workers):
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            return pool.map(_ev, cfgs)
    return [_ev(c) for c in cfgs]


def best_of(trace):
    b = max(trace, key=lambda r: r["obj"])  # first maximum in trace order
    return {k: v for k, v in b.items() if k != "obj"}, b["obj"]


def tune_params(st, p5, p3, pf, lock_min_len=LOCK_MIN_LEN, dc0=STAGE_A_DC, tp3_0=STAGE_A_TP3, workers=8):
    """Two-stage grid search over fixed grids, in a fixed order."""
    _G.update(st=st, p5=p5, p3=p3, pf=pf)
    base = dict(dc=dc0, tp3=tp3_0, use_p3=False, s53=0.0, t53=1.0, lock_min_len=lock_min_len)
    trA = _pmap(
        [
            dict(base, tp5=a, s5=b)
            for a, b in itertools.product(
                [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6], [0.3, 0.5, 0.75, 1.0, 1.5, 2.0]
            )
        ],
        workers,
    )
    bA, _ = best_of(trA)
    trA += _pmap(
        [dict(bA, tp3=a, dc=b) for a, b in itertools.product([0.3, 0.4, 0.5, 0.6, 0.7, 0.8], [0.0, 0.1, 0.2])], workers
    )
    pA, oA = best_of(trA)
    logger.info("stage A %s %.5f", pA, oA)
    trB = _pmap(
        [
            dict(pA, tp3=t, use_p3=u, s53=0.0, t53=1.0)
            for t, u in itertools.product([0.2, 0.3, 0.4, 0.5, 0.6, 0.7], [False, True])
        ],
        workers,
    )
    b1, _ = best_of(trB)
    trB += _pmap(
        [dict(b1, s53=s, t53=t) for s, t in itertools.product([0.25, 0.5, 1.0, 1.5], [0.3, 0.5, 0.7, 0.9])], workers
    )
    b2, _ = best_of(trB)
    trB += _pmap(
        [
            dict(b2, tp5=t, s5=s)
            for t, s in itertools.product(
                sorted({max(0.05, pA["tp5"] - 0.1), pA["tp5"], pA["tp5"] + 0.1}),
                sorted({pA["s5"] * 0.5, pA["s5"], pA["s5"] * 1.5}),
            )
        ],
        workers,
    )
    pB, oB = best_of(trB)
    logger.info("tuned %s %.5f", pB, oB)
    return pA, oA, pB, oB, trA, trB


def verify_forests(bundle_path: str, models: Dict, F: Dict) -> Dict:
    """numpy flat-tree inference vs sklearn on every tuning feature row (raw + probability)."""
    B = A.PartialGeneBundle.load(bundle_path)
    ver = {}
    for key, X, fo in (("open5", F["X5"], B.f5), ("open3", F["X3"], B.f3), ("both_open", F["XF"], B.ff)):
        if not len(X):
            continue
        sk = models[key]
        ps, pn = sk.predict_proba(X)[:, 1], fo.proba(X)
        rs, rn = sk._raw_predict(X).ravel(), fo.raw(X)
        ver[f"tune:{key}"] = dict(
            n=int(len(X)),
            max_abs_prob=float(np.abs(ps - pn).max()),
            n_prob_bit_equal=int((ps == pn).sum()),
            max_abs_raw=float(np.abs(rs - rn).max()),
            n_raw_bit_equal=int((rs == rn).sum()),
        )
        if np.abs(ps - pn).max() > 1e-12:
            raise RuntimeError(f"numpy tree inference differs from sklearn for {key}")
    return ver


def auc(y, p):
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, p)) if len(set(np.asarray(y).tolist())) > 1 else float("nan")


# ============================================================================= driver
def thresholds_for(ckpt: str, path: Optional[str]) -> List[float]:
    from gene_finder.inference.thresholds_sidecar import load_length_threshold_bins, thresholds_sidecar_path

    p = path or thresholds_sidecar_path(ckpt)
    if not os.path.exists(p):
        raise SystemExit(
            f"length-threshold sidecar not found: {p} (run tune-reranker / benchmark-genome "
            "--save-thresholds first, or pass --thresholds)"
        )
    bins = load_length_threshold_bins(p)
    if [b[0] for b in bins] != [150, 240, 360, 600, None]:
        raise SystemExit(f"{p}: unexpected length bins {bins}")
    return [float(b[1]) for b in bins]


def run(args) -> Dict:
    t0 = time.time()
    args.out_dir = args.out_dir or A.assets_dir_for_checkpoint(args.ckpt)
    args.work_dir = args.work_dir or os.path.join(
        "outputs", "tune_partial", os.path.splitext(os.path.basename(args.ckpt))[0]
    )
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.work_dir, exist_ok=True)
    genomes = list_genomes(args.train_dir)
    names = None
    if args.tune_genomes:
        if len(args.tune_genomes) == 1 and os.path.isfile(args.tune_genomes[0]):
            with open(args.tune_genomes[0]) as fh:
                names = [x.strip() for x in fh if x.strip() and not x.startswith("#")]
        else:
            names = list(args.tune_genomes)
    excl = exclude_genera_from_dirs(args.exclude_dir or [])
    train_names = training_genome_names(genomes, args.n_train_genomes, args.training_list)
    tune = pick_tune_genomes(genomes, args.n_tune, args.seed, args.alphabetical_last, names, excl, train_names)
    logger.info("tuning genomes (%d): %s", len(tune), [g[0] for g in tune])
    overlap = [g[0] for g in tune if g[0] in train_names]
    if overlap:
        logger.warning(
            "%d tuning genome(s) are among the network's training genomes (%s): its raw scores on them are "
            "optimistic, so the fitted thresholds will be too: %s",
            len(overlap),
            f"--training-list {args.training_list}" if args.training_list else f"first {args.n_train_genomes}",
            overlap,
        )
    thr = thresholds_for(args.ckpt, args.thresholds)

    # ---- hexamer table
    hex_out = os.path.join(args.out_dir, A.DEFAULT_HEX_NAME)
    if args.hexamer_table:
        ht = A.HexTable.load(args.hexamer_table)
        hex_info = dict(source=os.path.abspath(args.hexamer_table))
    else:
        pool = hexamer_genome_pool(genomes, tune, args.hexamer_genomes)
        th = time.time()
        ht, hex_info = build_hexamer_table(pool, args.workers)
        hex_info["seconds"] = round(time.time() - th, 1)
        logger.info("hexamer table from %d genomes in %.0fs", len(pool), time.time() - th)
    ht.save(hex_out)

    # ---- fragments + raw scores
    G = PF.load_genomes(tune)
    tnames = [g[0] for g in tune]
    frags = PF.tune_fragments(G, tnames, PF.LENGTHS, PF.TUNE_CAP, PF.TUNE_SEED_BASE)
    seqs = {L: [PF.frag_seq(G, f) for f in frags[L]] for L in frags}
    gindex = {n: S.GeneIndex(G[n][1]) for n in tnames}
    raw, ts = {}, time.time()
    pipeline = None
    ckpt_sha = sha256_file(args.ckpt)
    dev_tag = device_tag(args.device)
    for L in frags:
        cache = os.path.join(args.work_dir, f"raw_tune_{L}.pkl")
        key = raw_cache_key(frags[L], ckpt_sha, args.precision, args.genetic_code, args.pack_bp, dev_tag)
        raw[L] = None if args.rescore else read_keyed_raw_cache(cache, key)
        if raw[L] is None:
            if pipeline is None:
                pipeline = build_scoring_pipeline(args.ckpt, args.device, args.precision)
            raw[L] = score_fragments(pipeline, seqs[L], args.genetic_code, args.pack_bp)
            write_keyed_raw_cache(cache, key, raw[L])
        if len(raw[L]) != len(frags[L]):
            raise SystemExit(f"raw rows for {L}: {len(raw[L])} != {len(frags[L])} fragments")
        logger.info("raw rows L=%d: %d fragments", L, len(raw[L]))
    score_secs = time.time() - ts

    # ---- features, fit, tune
    tf = time.time()
    F, prepared = build_features(frags, seqs, raw, gindex, ht, thr, args.genetic_code, args.workers)
    logger.info("features: X5 %s X3 %s XF %s (%.0fs)", F["X5"].shape, F["X3"].shape, F["XF"].shape, time.time() - tf)
    tfit = time.time()
    y5 = (F["y5"] == 1).astype(int)
    from threadpoolctl import threadpool_limits

    # HGB trees do not depend on the OpenMP thread count; capped because all-core OpenMP oversubscribes a busy
    # machine badly.
    with threadpool_limits(limits=args.threads if args.threads > 0 else None):
        oof5, m5 = fit_oof(F["keys5"], F["X5"], y5)
        oof3, m3 = fit_oof(F["keys3"], F["X3"], F["y3"])
        ooff, mf = fit_oof(F["keysf"], F["XF"], F["yf"])
    aucs = dict(
        p5_tune_oof=auc(y5, oof5),
        p3_tune_oof=auc(F["y3"], oof3),
        full_tune_oof=auc(F["yf"], ooff),
        p5_tune_m0score=auc(y5, F["X5"][:, V.F5_NAMES.index("m0_score")]),
        p3_tune_rawscore=auc(F["y3"], F["X3"][:, V.F3_NAMES.index("m0_p3score")]),
        n_iter=dict(open5=int(m5.n_iter_), open3=int(m3.n_iter_), both_open=int(mf.n_iter_)),
    )
    logger.info("AUC %s", aucs)
    fit_secs = time.time() - tfit
    ttune = time.time()
    st = TuneState(frags, gindex, F, prepared)
    pA, oA, pB, oB, trA, trB = tune_params(
        st, oof5, oof3, ooff, args.lock_min_len, args.stage_a_dc, args.stage_a_tp3, args.workers
    )
    tune_secs = time.time() - ttune

    # ---- export
    models = dict(open5=m5, open3=m3, both_open=mf)
    if args.save_sklearn:
        with open(os.path.join(args.work_dir, "gbm_models.pkl"), "wb") as fh:
            pickle.dump(dict(models, oof=dict(open5=oof5, open3=oof3, both_open=ooff)), fh)
    bundle = dict(
        format=A.BUNDLE_FORMAT,
        version=A.BUNDLE_VERSION,
        base_model=args.base_model or os.path.splitext(os.path.basename(args.ckpt))[0],
        checkpoint=args.checkpoint_label or os.path.abspath(args.ckpt),
        engine_sidecar=args.engine_sidecar,
        hexamer_table=A.DEFAULT_HEX_NAME,
        hexamer_table_sha256=sha256_file(hex_out),
        hexamer_scale_log2=V.HEX_SCALE_LOG2,
        hexamer_source=args.hexamer_source
        or (
            hex_info.get("source")
            or f"{len(hex_info['genomes'])} genomes of {os.path.abspath(args.train_dir)} " "(tuning genomes excluded)"
        ),
        params=pB,
        length_edges=list(V.DEFAULT_LENGTH_EDGES),
        length_thresholds=thr,
        constants=dict(
            MINLEN=V.MINLEN,
            MIN_INSIDE=V.MIN_INSIDE,
            OVL_COMP=V.OVL_COMP,
            WIS_BUDGET=V.WIS_BUDGET,
            NO_ROW_SCORE=V.NO_ROW_SCORE,
            NO_ROW_RELPOS=V.NO_ROW_RELPOS,
            N_START_MIN_DIST=V.N_START_MIN_DIST,
        ),
        codons=dict(starts=list(start_set_for(11)), stops={str(t): list(stop_set_for(t)) for t in (11, 4, 25)}),
        features=dict(open5=V.F5_NAMES, open3=V.F3_NAMES, both_open=V.FF_NAMES),
        models={k: A.export_forest(m) for k, m in models.items()},
        provenance=dict(
            fit=f"gene-finder tune-partial ({len(tune)} tuning genomes, {NFOLD} genome folds)",
            aucs={k: v for k, v in aucs.items() if not (isinstance(v, float) and v != v)},
            tune_objective=oB,
            tuning_genomes=tnames,
            tuning_genomes_in_training=overlap,
            scoring=dict(precision=args.precision, genetic_code=args.genetic_code),
        ),
    )
    bundle_path = os.path.join(args.out_dir, A.DEFAULT_BUNDLE_NAME)
    bsha = A.write_bundle(bundle_path, bundle)
    with threadpool_limits(limits=args.threads if args.threads > 0 else None):
        ver = verify_forests(bundle_path, models, F)
    with open(os.path.join(args.out_dir, "verify_trees.json"), "w") as fh:
        json.dump(
            dict(
                bundle_sha256=bsha,
                hexamer_quantization_max_abs_err=hex_info.get("quantization_max_abs_err"),
                mode="hybrid",
                params=pB,
                checks=ver,
            ),
            fh,
            indent=1,
        )
    report = dict(
        ckpt=os.path.abspath(args.ckpt),
        train_dir=os.path.abspath(args.train_dir),
        tuning_genomes=tnames,
        selection=(
            "explicit"
            if names
            else "alphabetical_last" if args.alphabetical_last else f"genus_spread(seed={args.seed})"
        ),
        training_genomes=dict(
            source=args.training_list or f"first {args.n_train_genomes} of train_dir",
            n=len(train_names),
            tuning_overlap=overlap,
        ),
        precision=args.precision,
        hexamer=hex_info,
        length_thresholds=thr,
        n_fragments={L: len(frags[L]) for L in frags},
        shapes=dict(X5=list(F["X5"].shape), X3=list(F["X3"].shape), XF=list(F["XF"].shape)),
        aucs=aucs,
        stageA=dict(params=pA, obj=oA),
        params=pB,
        obj=oB,
        traceA=trA,
        traceB=trB,
        bundle=bundle_path,
        bundle_sha256=bsha,
        verify=ver,
        seconds=dict(
            total=round(time.time() - t0, 1),
            scoring=round(score_secs, 1),
            fit=round(fit_secs, 1),
            tune=round(tune_secs, 1),
        ),
    )
    with open(os.path.join(args.work_dir, "tune_partial_report.json"), "w") as fh:
        json.dump(report, fh, indent=1, default=str)
    logger.info("wrote %s (sha256 %s) in %.0fs", bundle_path, bsha, time.time() - t0)
    return report


def compare_bundles(a_path: str, b_path: str) -> Dict:
    """Field-by-field comparison of two bundles (params / thresholds / constants / codons / features / trees /
    hexamer table hash); metadata fields (paths, provenance) are reported, not compared."""
    with open(a_path) as fh:
        a = json.load(fh)
    with open(b_path) as fh:
        b = json.load(fh)
    out = {}
    for k in ("params", "length_edges", "length_thresholds", "constants", "codons", "features", "hexamer_table_sha256"):
        out[k] = a.get(k) == b.get(k)
    for m in A.MODEL_KEYS:
        out[f"models.{m}"] = a["models"][m] == b["models"][m]
        out[f"models.{m}.n_trees"] = (len(a["models"][m]["trees"]), len(b["models"][m]["trees"]))
    out["identical_file"] = sha256_file(a_path) == sha256_file(b_path)
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="gene-finder tune-partial",
        description="Build the partial-gene assets of a checkpoint: the files predict reads to call genes cut by a "
        "contig end.",
    )
    add_model_or_ckpt(ap, required=True, ckpt_help="The checkpoint whose raw scores the bundle is fitted to.")
    ap.add_argument("--train-dir", required=True, help="training-genome dir (*.fasta + *.gff RefSeq CDS)")
    ap.add_argument(
        "-o",
        "--output-dir",
        dest="out_dir",
        metavar="DIR",
        help="directory the assets are written into, v3_bundle.json + v3_hexamer.bin + verify_trees.json "
        "(default: <ckpt stem>.partial/ next to the checkpoint, where predict / deploy "
        "look for it)",
    )
    removed_option(ap, "--out-dir", instead="-o/--output-dir")
    ap.add_argument("--work-dir", help="raw-score caches, fit report, traces (default: outputs/tune_partial/<stem>)")
    sel = ap.add_argument_group("tuning genomes")
    sel.add_argument(
        "--tune-genomes", metavar="NAME", nargs="+", help="explicit genome names (or one file with one name per line)"
    )
    sel.add_argument(
        "--alphabetical-last",
        action="store_true",
        help="the alphabetically last --n-tune genomes",
    )
    sel.add_argument(
        "--n-tune", type=int, default=N_TUNE_GENOMES, help="genomes the partial-gene parameters are tuned on"
    )
    sel.add_argument("--seed", type=int, default=0, help="seed of the default genus-spread pick (default: %(default)s)")
    sel.add_argument(
        "--n-train-genomes",
        type=int,
        default=N_TRAIN_GENOMES,
        help="the first N sorted genomes of --train-dir trained the network (build-halo-cache --n-genomes; default "
        "%(default)s): the default pick excludes them, any other pick warns if it uses one (0 = no exclusion)",
    )
    sel.add_argument(
        "--training-list",
        metavar="PATH",
        help="file of the network's training genome names (one per line), instead of --n-train-genomes",
    )
    sel.add_argument("--exclude-dir", nargs="*", help="dirs of genomes (e.g. eval sets) whose genera may not tune")
    hx = ap.add_argument_group("hexamer table")
    hx.add_argument("--hexamer-table", metavar="PATH", help="reuse an existing v3_hexamer.bin (model-independent)")
    hx.add_argument(
        "--hexamer-genomes",
        type=int,
        default=N_HEXAMER_GENOMES,
        help="genomes the hexamer coding table is counted from",
    )
    hx.add_argument("--hexamer-source", metavar="TEXT", help="free-text provenance for the bundle's hexamer_source")
    sc = ap.add_argument_group("scoring")
    sc.add_argument("--thresholds", help="length-threshold sidecar (default: <ckpt stem>.thresholds.json)")
    sc.add_argument(
        "--rescore",
        action="store_true",
        help="ignore raw_tune_<L>.pkl caches in --work-dir (a cache is also rescored when its fragments, checkpoint, "
        "precision, genetic code or packing differ)",
    )
    sc.add_argument("--device", type=device_name, default="cuda", help="torch device the fragments are scored on")
    sc.add_argument(
        "--precision",
        default="fp16",
        choices=["bf16", "fp16", "fp32"],
        help="autocast precision of the raw scores (default: fp16, as inference)",
    )
    sc.add_argument(
        "--pack-bp", type=int, default=400_000, help="bases packed into one scoring batch when fragments are scored"
    )
    sc.add_argument("--genetic-code", type=int, default=11, help="NCBI table of the tuning genomes")
    tn = ap.add_argument_group("tuning")
    tn.add_argument(
        "--lock-min-len",
        type=int,
        default=LOCK_MIN_LEN,
        help="contigs at least this long keep the complete-gene behaviour unchanged",
    )
    tn.add_argument(
        "--stage-a-dc", type=float, default=STAGE_A_DC, help="starting value of the dc parameter in the stage-A search"
    )
    tn.add_argument(
        "--stage-a-tp3",
        type=float,
        default=STAGE_A_TP3,
        help="starting value of the raw-score tp3 parameter in the stage-A search",
    )
    tn.add_argument("--workers", type=int, default=8, help="processes for hexamer counting / features / tuning")
    tn.add_argument("--threads", type=int, default=4, help="OpenMP threads per GBM fit (0 = all cores)")
    md = ap.add_argument_group("metadata")
    md.add_argument("--base-model", metavar="NAME", help="bundle base_model (default: checkpoint stem)")
    md.add_argument("--checkpoint-label", metavar="TEXT", help="bundle checkpoint field (default: absolute ckpt path)")
    md.add_argument(
        "--engine-sidecar",
        default=None,
        help="engine sidecar recorded in the bundle, so a run can tell which engine it was fitted beside",
    )
    ap.add_argument("--save-sklearn", action="store_true", help="also pickle the sklearn models (debugging)")
    ap.add_argument(
        "--compare-to", metavar="PATH", help="after export, compare the bundle to this one (reproduction check)"
    )
    return finish(ap)


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.ckpt = resolved_ckpt(args, getattr(args, "ckpt", None))  # --model NAME names a shipped checkpoint
    configure_logging()
    rep = run(args)
    if args.compare_to:
        cmp = compare_bundles(rep["bundle"], args.compare_to)
        with open(os.path.join(args.work_dir, "compare.json"), "w") as fh:
            json.dump(cmp, fh, indent=1)
        print(json.dumps(cmp, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
