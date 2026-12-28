"""C++/TensorRT engine fidelity check: per-candidate scores vs the PyTorch model in fp32.

A built engine is only deployable if it computes the same function as the checkpoint. This scores every
candidate ORF of one genome through ``dgf_infer`` (a subprocess, so a native fault cannot take the caller
down) and through the PyTorch model (fp32), and compares them candidate by candidate (pass criteria:
:func:`verdict`).

:func:`check_partial_genes` does the same for the partial-gene step (``dgf_infer --partial-genes``): on a fixed set
of short contigs cut from one genome, the C++ calls must equal the Python partial-gene module's calls computed from
the SAME raw rows (the engine's parity dump), so it isolates the partial-gene logic from fp16 scoring noise.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from typing import Optional

import numpy as np

DEFAULT_MAX_MEAN_ABS = 2e-3
# An engine whose every score is within this of PyTorch passes regardless of correlation: correlation is
# scale-relative and meaningless when scores barely vary (e.g. an untrained model).
ABS_PASS_MAX = 1e-3
# Minimum per-candidate correlation by engine precision: expected rounding noise vs fp32 is ~1e-7 (fp32),
# ~5e-5 mean |d| (fp16) and ~1e-3 (bf16, 8-bit mantissa).
MIN_CORR = {"fp32": 0.99999, "fp16": 0.9999, "bf16": 0.999}


def _synthetic_genome(length: int, seed: int) -> str:
    rng = np.random.default_rng(seed)
    return "".join(rng.choice(list("ACGT"), size=length))


def verdict(
    stats: dict, precision: str = "fp16", min_corr: Optional[float] = None, max_mean_abs: float = DEFAULT_MAX_MEAN_ABS
) -> dict:
    """Pass/fail for ``stats`` (``corr``, ``mean_abs``, ``max_abs``): mean |d| <= ``max_mean_abs`` and (corr >= the
    precision's floor or max |d| <= ``ABS_PASS_MAX``). Returns ``{"min_corr", "ok"}``."""
    if min_corr is None:
        min_corr = MIN_CORR.get(precision, MIN_CORR["fp16"])
    ok = stats["mean_abs"] <= max_mean_abs and (stats["corr"] >= min_corr or stats["max_abs"] <= ABS_PASS_MAX)
    return {"min_corr": min_corr, "ok": bool(ok)}


def check_engine(
    sidecar: str,
    model,
    dgf_infer: str,
    *,
    fasta: Optional[str] = None,
    length: int = 400_000,
    seed: int = 0,
    device: str = "cuda",
    precision: str = "fp16",
    min_corr: Optional[float] = None,
    max_mean_abs: float = DEFAULT_MAX_MEAN_ABS,
) -> dict:
    """Compare ``dgf_infer``'s per-candidate scores for ``sidecar`` with ``model`` (fp32) on one genome.

    ``fasta``: the longest contig of this file is used; default a deterministic synthetic genome. ``precision``
    of the engine selects the correlation floor (``MIN_CORR``); ok = mean |d| <= ``max_mean_abs`` and (corr >= floor
    or max |d| <= ``ABS_PASS_MAX``). Returns
    ``{"n", "corr", "mean_abs", "max_abs", "flips_at_0.5", "min_corr", "ok"}``.
    """
    import torch

    from gene_finder.evaluation.protocol import build_pipeline, contig_logits
    from gene_finder.preprocess.fasta import read_fasta

    seq = max(read_fasta(fasta).values(), key=len) if fasta else _synthetic_genome(length, seed)
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "fidelity.fasta")
        with open(fa, "w") as f:
            f.write(">fidelity\n" + seq + "\n")
        dump = os.path.join(td, "scores.txt")
        env = dict(os.environ, DGF_DUMP_SCORES=dump)
        r = subprocess.run(
            [dgf_infer, "-q", "--genetic-code", "11", "--no-partial-genes", fa, sidecar, os.path.join(td, "out.gff")],
            env=env,
            capture_output=True,
            text=True,
        )
        if r.returncode != 0 or not os.path.exists(dump):
            raise RuntimeError(f"dgf_infer failed ({r.returncode}): {r.stderr[-1500:]}")
        cpp = {}
        with open(dump) as f:
            for line in f:
                _, s, e, st, v = line.split()
                cpp[(int(s), int(e), int(st))] = float.fromhex(v)

    pipe = build_pipeline(model, torch.device(device), precision="fp32")
    with torch.inference_mode():
        scored = contig_logits(pipe, seq)
    if scored is None:
        raise RuntimeError("the fidelity contig has no candidate ORF")
    logits, positions, strands = scored
    probs = torch.softmax(logits.float(), dim=1)[:, 1].numpy()
    ref = {(int(a), int(b), int(s)): float(p) for (a, b), s, p in zip(positions, strands, probs)}

    keys = sorted(ref.keys() & cpp.keys())
    if len(keys) < 100:
        raise RuntimeError(f"only {len(keys)} shared candidates between C++ and PyTorch")
    x = np.array([ref[k] for k in keys])
    y = np.array([cpp[k] for k in keys])
    d = np.abs(x - y)
    res = {
        "n": len(keys),
        "corr": float(np.corrcoef(x, y)[0, 1]),
        "mean_abs": float(d.mean()),
        "max_abs": float(d.max()),
        "flips_at_0.5": int(((x >= 0.5) != (y >= 0.5)).sum()),
    }
    res.update(verdict(res, precision, min_corr, max_mean_abs))
    return res


PARTIAL_FRAGMENT_LENGTHS = (300, 600, 1000, 2000, 5000)  # bp, cycled; one 30 kb fragment exercises the lock path
PARTIAL_TOL_PROB = 1e-12  # the C++ step is bit-exact vs numpy (features exact, libm exp); slack for libm ulps


def partial_fragments(seq: str, n: int = 300, seed: int = 0) -> list:
    """A fixed set of short contigs cut from ``seq``: ``n`` fragments with lengths cycling
    ``PARTIAL_FRAGMENT_LENGTHS`` at seeded random offsets, plus one 30 kb fragment (>= lock_min_len)."""
    rng = np.random.default_rng(seed)
    out = []
    for i, L in enumerate([PARTIAL_FRAGMENT_LENGTHS[i % len(PARTIAL_FRAGMENT_LENGTHS)] for i in range(n)] + [30000]):
        L = min(L, len(seq))
        a = int(rng.integers(0, len(seq) - L + 1))
        out.append((f"frag{i}_{a}_{L}", seq[a : a + L]))
    return out


def check_partial_genes(
    sidecar: str,
    dgf_infer: str,
    assets_dir: str,
    *,
    fasta: Optional[str] = None,
    n_contigs: int = 300,
    seed: int = 0,
    length: int = 400_000,
    tol_prob: float = PARTIAL_TOL_PROB,
    partial_assets_flag: bool = False,
) -> dict:
    """C++ ``--partial-genes`` calls vs the Python partial-gene module on identical raw rows.

    Cuts :func:`partial_fragments` from the longest contig of ``fasta`` (default a synthetic genome, which has few
    genes), runs ``dgf_infer --partial-genes --partial-dump`` (level 1) on them, and re-runs the Python module
    (``gene_finder.inference.post_processing.partial_genes``, assets ``assets_dir``) on each contig's dumped raw
    rows, engine v0 keep-mask and engine complete calls. Per contig the call lists (coordinates, strand, kind, order)
    must be identical and the partial-call scores / classifier probabilities within ``tol_prob``. A second pass
    re-runs every non-re-ranked contig the way production ``predict --partial-genes`` does
    (``keep0=None, engine_complete=None``: Python derives the engine's v0 WIS keep-mask and complete calls from the
    raw rows itself), so the C++ engine-v0 code (its own WIS + length thresholds) is checked too; its call lists
    must also be identical (``contigs_mismatch_v0``). The assets are found by ``dgf_infer`` itself (sidecar /
    ``<stem>.partial``) unless ``partial_assets_flag``. Returns ``{"n_contigs", "n_calls", "n_partial", "kinds",
    "contigs_mismatch", "contigs_mismatch_v0", "n_contigs_v0", "max_abs_prob_diff", "bundle_sha256", "examples",
    "ok"}``.
    """
    import gzip
    import json

    from gene_finder.inference.post_processing.partial_genes.assets import PartialGeneBundle
    from gene_finder.inference.post_processing.partial_genes.core import PartialGeneCaller, call_scores
    from gene_finder.preprocess.fasta import read_fasta

    seq = max(read_fasta(fasta).values(), key=len) if fasta else _synthetic_genome(length, seed)
    frags = partial_fragments(seq.upper(), n_contigs, seed)
    bundle = PartialGeneBundle.load(os.path.join(assets_dir, "v3_bundle.json"))
    caller = PartialGeneCaller(bundle)
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "partial_fidelity.fasta")
        with open(fa, "w") as f:
            for name, s in frags:
                f.write(f">{name}\n{s}\n")
        dump = os.path.join(td, "partial.jsonl")
        cmd = [dgf_infer, "-q", "--genetic-code", "11", "--partial-genes", "--partial-dump", dump]
        cmd += ["--partial-dump-level", "1"]
        if partial_assets_flag:
            cmd += ["--partial-assets", assets_dir]
        r = subprocess.run([*cmd, fa, sidecar, os.path.join(td, "out.gff3")], capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(dump):
            raise RuntimeError(f"dgf_infer --partial-genes failed ({r.returncode}): {r.stderr[-1500:]}")
        with (gzip.open if dump.endswith(".gz") else open)(dump, "rt") as fh:
            header = json.loads(fh.readline())
            recs = [json.loads(line) for line in fh if line.strip()]

    seqs = dict(frags)
    kinds, examples = {}, []
    n_calls = n_bad = n_bad_v0 = n_v0 = 0
    pmax = 0.0
    for rec in recs:
        s = seqs[rec["id"]]
        C = np.asarray(rec["C"], np.float64).reshape(-1, 4)
        P3 = np.asarray(rec["P3"], np.float64).reshape(-1, 4)
        k0 = np.zeros(len(C), bool)
        k0[np.asarray(rec["keep0"], np.int64)] = True
        eng = [tuple(x) for x in rec["complete"]]
        calls, det = caller.run_contig(
            s, C, P3, table=int(rec["table"]), keep0=k0, engine_complete=eng, reranked=bool(rec["reranked"])
        )
        mine = [(int(c[0]), int(c[1]), int(c[2]), str(c[3])) for c in calls]
        theirs = [(int(c[0]), int(c[1]), int(c[2]), str(c[3])) for c in rec["calls"]]
        bad = []
        if mine != theirs:
            bad.append("calls" if sorted(mine) != sorted(theirs) else "calls_order")
        else:
            py_scores = call_scores(calls, det, C, P3, eng)
            for c, ps in zip(rec["calls"], py_scores):
                if c[3] != "c":  # complete-call scores of re-ranked contigs are not in the dump
                    pmax = max(pmax, abs(float(c[4]) - ps))
        for key in ("p5", "p3", "pfull"):
            a, b = np.asarray(rec[key], np.float64), np.asarray(det[key], np.float64)
            if a.shape != b.shape:
                bad.append(key)
            elif len(a):
                pmax = max(pmax, float(np.abs(a - b).max()))
        if not rec["reranked"]:
            # production path: v0 keep-mask + complete calls recomputed from the raw rows (not the dump's)
            calls0, _ = caller.run_contig(s, C, P3, table=int(rec["table"]), keep0=None, engine_complete=None)
            n_v0 += 1
            if [(int(c[0]), int(c[1]), int(c[2]), str(c[3])) for c in calls0] != theirs:
                n_bad_v0 += 1
                bad.append("calls_v0")
        n_calls += len(theirs)
        for c in theirs:
            kinds[c[3]] = kinds.get(c[3], 0) + 1
        if bad:
            n_bad += 1
            if len(examples) < 5:
                examples.append({"id": rec["id"], "mismatch": bad})
    res = {
        "n_contigs": len(recs),
        "n_calls": n_calls,
        "n_partial": n_calls - kinds.get("c", 0),
        "kinds": kinds,
        "contigs_mismatch": n_bad,
        "contigs_mismatch_v0": n_bad_v0,
        "n_contigs_v0": n_v0,
        "max_abs_prob_diff": pmax,
        "bundle_sha256": header.get("bundle_sha256"),
        "examples": examples,
    }
    res["ok"] = bool(
        len(recs) == len(frags) and n_bad == 0 and pmax <= tol_prob and header.get("bundle_sha256") == bundle.sha256
    )
    return res
