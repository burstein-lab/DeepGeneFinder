"""The regression checks. Each takes the run :class:`~.core.Context` and returns a :class:`~.core.CheckResult` whose
``metrics`` carry the measured values with their default tolerances; the CLI compares them to the baselines.

Accuracy checks reuse the project's evaluators (``genome_eval.evaluate_cpp``, ``altcode_eval``,
``fragment_scoring``); nothing here re-implements a scoring protocol.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from gene_finder.data.ground_truth import gff_for
from gene_finder.preprocess.fasta import list_genomes
from gene_finder.utils.hashing import sha256_file

from .core import CheckResult, Context, Metric, Skip, gpu_compute_apps, gpu_lock, platform_profile

F1_TOL = 0.0005  # micro / macro F1 tolerance of every accuracy check
PARITY_TOL = 0.001  # Python vs C++ call-set difference: ~0.1% of calls (fp16 TensorRT vs PyTorch)
RUNTIME_TOL = 0.10  # +10% slowdown fails


def _need(path: Optional[Path], what: str, *sub: str) -> Path:
    """``path`` (joined with ``sub``) if it exists, else Skip; ``what`` names the data and its DGF_* variable."""
    if path is None:
        raise Skip(f"{what} not configured")
    path = Path(path).joinpath(*sub)
    if not path.exists():
        raise Skip(f"{what} not found: {path}")
    return path


def _gpu(ctx: Context):
    return gpu_lock(ctx.paths, log=ctx.log)


# =============================================================================================== 98-genome F1
def eval_subset(ctx: Context, n: Optional[int]) -> Tuple[str, int]:
    """The eval dir itself (``n=None``: all its genomes) or a dir of symlinks to every ``len(files) // n``-th genome
    (``n`` genomes, spread over the alphabet). Returns ``(dir, n_genomes)``."""
    from gene_finder.evaluation.protocol import genome_files

    ed = _need(ctx.paths.eval_dir, "eval dir (DGF_EVAL_DIR)")
    files = genome_files(str(ed))
    if not files:
        raise Skip(f"no *.fasta in {ed}")
    if n is None or n >= len(files):
        return str(ed), len(files)
    step = len(files) // n
    pick = files[::step][:n]
    d = ctx.work_dir / f"eval_subset_{n}"
    d.mkdir(exist_ok=True)
    for fa in pick:
        for src in (fa, gff_for(fa)):
            dst = d / os.path.basename(src)
            if not dst.exists():
                try:
                    os.symlink(src, dst)
                except OSError:  # filesystems without symlinks (exFAT): copy instead
                    shutil.copyfile(src, dst)
    return str(d), len(pick)


def check_f1_genomes(ctx: Context, name: str, model: str, n: Optional[int]) -> CheckResult:
    """``benchmark-genome --cpp-sidecar --rerank``: the engine with its GBM re-ranker (dgf_infer's default)."""
    from gene_finder.evaluation.genome_eval import evaluate_cpp

    res = CheckResult(name)
    sc = ctx.sidecar(model)
    d, ng = eval_subset(ctx, n)
    with _gpu(ctx):
        r = evaluate_cpp(str(sc), str(ctx.dgf_infer()), d, n_eval=ng, rerank=True, out_dir=str(ctx.work_dir))
    res.metrics = {
        "micro_f1": Metric(round(r["micro"][2], 6), F1_TOL),
        "macro_f1": Metric(round(r["macro"][2], 6), F1_TOL),
        "n_gt": Metric(int(r["n_gt"]), mode="exact"),
    }
    res.info = {"n_eval": r["n_eval"], "n_pred": r["n_pred"], "micro_prf": r["micro"], "macro_prf": r["macro"]}
    return res


# =============================================================================================== table 4 / 25
def _altcode_genomes(ctx: Context, table: int) -> List[str]:
    d = _need(ctx.paths.altcode_dir, f"table-{table} test genomes (DGF_ALTCODE_DIR)", f"t{table}")
    fas = list_genomes(d, ".fna")
    if not fas:
        raise Skip(f"no *.fna in {d}")
    return fas


def check_altcode_cpp(ctx: Context, name: str, model: str, table: int) -> CheckResult:
    """The held-out table-4/25 test split through ``dgf_infer --genetic-code <table>`` (production flags: WIS, length
    thresholds, re-ranker), exact-match micro / macro F1 vs the RefSeq CDS with ``altcode_eval``'s ground truth and
    its minimum contig length. Not the Python ``benchmark-altcode`` protocol (that one has no re-ranker and the
    checkpoint's own bins), so its values differ from the table 4/25 numbers of wiki/Model-Card.md."""
    from gene_finder.evaluation.altcode_eval import MIN_CONTIG_ALT, load_gt
    from gene_finder.evaluation.metrics import prf
    from gene_finder.inference.cpp_manifest import read_cds_calls, run_manifest
    from gene_finder.preprocess.fasta import read_fasta

    res = CheckResult(name)
    sc = ctx.sidecar(model)
    fas = _altcode_genomes(ctx, table)
    with tempfile.TemporaryDirectory(dir=ctx.work_dir) as td:
        with _gpu(ctx):
            _, outs = run_manifest(
                ctx.dgf_infer(), sc, fas, td, ["-q", "--genetic-code", table, "--no-partial-genes", "-f", "gff3"], 3600
            )
        pred_all, gt_all, per = set(), set(), []
        for i, fa in enumerate(fas):
            keep = {k for k, s in read_fasta(fa).items() if len(s) >= MIN_CONTIG_ALT}
            pred = read_cds_calls(outs[i], keep)
            gt = load_gt(gff_for(fa))
            pred_all |= {(i, *x) for x in pred}
            gt_all |= {(i, *g) for g in gt}
            per.append(prf(pred, gt)[2])
    micro = prf(pred_all, gt_all)
    res.metrics = {
        "micro_f1": Metric(round(micro[2], 6), F1_TOL),
        "macro_f1": Metric(round(sum(per) / len(per), 6), F1_TOL),
        "n_gt": Metric(len(gt_all), mode="exact"),
    }
    res.info = {"n_genomes": len(fas), "n_pred": len(pred_all), "micro_prf": micro}
    return res


def check_altcode_python(ctx: Context, name: str, model: str, table: int) -> CheckResult:
    """``gene-finder benchmark-altcode --no-prodigal`` at its defaults (the checkpoint's thresholds sidecar, fp16);
    wiki/Model-Card.md gives the values at these settings."""
    from gene_finder.evaluation import altcode_eval

    res = CheckResult(name)
    ckpt = ctx.ckpt(model)
    d = _need(ctx.paths.altcode_dir, f"table-{table} test genomes (DGF_ALTCODE_DIR)", f"t{table}")
    out = ctx.work_dir / f"altcode_py_{model}_t{table}.json"
    with _gpu(ctx):
        altcode_eval.main(
            ["--dir", str(d), "--table", str(table), "--ckpt", str(ckpt), "--out", str(out), "--no-prodigal"]
        )
    s = json.loads(out.read_text())
    s = s.get("summary", s)
    dg = s["dgf"]
    res.metrics = {
        "micro_f1_default": Metric(round(dg["micro_f1_default"], 6), F1_TOL),
        "macro_f1_default": Metric(round(dg["macro_f1_default"], 6), F1_TOL),
    }
    res.info = {"n_genomes": s.get("n_genomes"), "pooled_start_acc": dg.get("pooled_start_acc")}
    return res


# =============================================================================================== metagenome P0/P1/P2
class _Ovl:
    """Stands in for fragment_scoring.GeneIndex: the cached overlapping genes of one fragment (local coords)."""

    __slots__ = ("rows",)

    def __init__(self, rows):
        self.rows = rows

    def overlapping(self, contig, f0, f1, span=60000):
        return self.rows


def _load_frags(ctx: Context, L: int, n: int):
    """The first ``n`` fragments of ``frags_<L>.npz`` (DGF_REGRESSION_FRAGS; already shuffled), their sequences from
    the species-panel genomes (DGF_SPECIES_DIR) and the per-fragment gene overlaps -> (names, seqs, frags, gindex)."""
    import numpy as np

    from gene_finder.preprocess.fasta import read_fasta

    z = np.load(_need(ctx.paths.frags_dir, "metagenome fragments (DGF_REGRESSION_FRAGS)", f"frags_{L}.npz"))
    n = min(n, len(z["f0"]))
    genome, contig = z["genome"][:n].tolist(), z["contig"][:n].tolist()
    f0, f1 = z["f0"][:n].tolist(), z["f1"][:n].tolist()
    ovl = [[] for _ in range(n)]
    for i, a, b, s in zip(z["g_idx"].tolist(), z["g_s"].tolist(), z["g_e"].tolist(), z["g_st"].tolist()):
        if i < n:
            ovl[i].append((a, b, s))
    seqs: List[Optional[str]] = [None] * n
    by_genome: Dict[str, List[int]] = {}
    for i, g in enumerate(genome):
        by_genome.setdefault(g, []).append(i)
    for g, idx in sorted(by_genome.items()):
        recs = read_fasta(str(_need(ctx.paths.species_dir, "fragment source genome (DGF_SPECIES_DIR)", f"{g}.fasta")))
        for i in idx:
            seqs[i] = recs[contig[i]][f0[i] : f1[i]]
    names = [f"f{i}" for i in range(n)]
    frags = [dict(gname=i, contig=contig[i], f0=f0[i], f1=f1[i]) for i in range(n)]
    return names, seqs, frags, {i: _Ovl(ovl[i]) for i in range(n)}


def check_metagenome(
    ctx: Context, name: str, model: str, lengths: Sequence[int], n_frags: int, partial: bool
) -> CheckResult:
    """P0 / P1 / P2 F1 (``fragment_scoring``) on the first ``n_frags`` fragments per length (:func:`_load_frags`),
    through ``dgf_infer --no-gbm --genetic-code 11 --[no-]partial-genes``."""
    from gene_finder.evaluation import fragment_scoring as S

    res = CheckResult(name)
    sc = ctx.sidecar(model)
    for L in lengths:
        names, seqs, frags, gi = _load_frags(ctx, L, n_frags)
        fa = ctx.work_dir / f"frags_{L}_{len(names)}.fa"
        if not fa.exists():
            with open(fa, "w") as f:
                for nm, s in zip(names, seqs):
                    f.write(f">{nm}\n{s}\n")
        out = ctx.work_dir / f"frags_{L}_{len(names)}_{model}_{'p' if partial else 'c'}.gff3"
        args = [
            "-q",
            "--no-gbm",
            "--genetic-code",
            "11",
            "-f",
            "gff3",
            "--partial-genes" if partial else "--no-partial-genes",
        ]
        with _gpu(ctx):
            ctx.run_dgf_infer([*args, fa, sc, out])
        by = S.read_calls(str(out))
        calls = [by.get(nm, []) for nm in names]
        r = S.score(frags, calls, gi)
        for p in S.PROTOCOLS:
            res.metrics[f"L{L}_{p}_f1"] = Metric(round(r[p]["F1"], 6), F1_TOL)
        res.info[f"L{L}"] = {"n_frags": len(names), "n_calls": sum(len(c) for c in calls)}
    return res


# =============================================================================================== genetic code
def gcode_subset(ctx: Context) -> List[Tuple[str, int, str]]:
    """(id, expected table, fasta): every reference phage (``.fna``) in DGF_PHAGE_DIR, 20 table-4 + 5 table-25
    genomes, 20 table-11 eval genomes (sorted, first N of each). The table-25 test genomes are topped up to 5 with the
    first table-25 training genomes: ``download_full_table.sh <dir>`` puts them in ``<dir>/train/t25`` next to
    ``DGF_ALTCODE_DIR`` = ``<dir>/test``; a ``t25_expanded/`` directory inside ``DGF_ALTCODE_DIR`` is read as well."""
    out = []
    for fa in list_genomes(_need(ctx.paths.phage_dir, "reference phages (DGF_PHAGE_DIR)"), ".fna"):
        out.append((f"phage/{Path(fa).stem}", 11, fa))
    alt = _need(ctx.paths.altcode_dir, "table-4/25 test genomes (DGF_ALTCODE_DIR)")
    for fa in list_genomes(_need(alt, "table-4 genomes", "t4"), ".fna")[:20]:
        out.append((f"t4/{Path(fa).stem}", 4, fa))
    t25 = list_genomes(_need(alt, "table-25 genomes", "t25"), ".fna")
    for extra in (alt.parent / "train" / "t25", alt / "t25_expanded"):
        t25 += list_genomes(extra, ".fna")[: max(0, 5 - len(t25))]
    for fa in t25[:5]:
        out.append((f"t25/{Path(fa).stem}", 25, fa))
    for fa in list_genomes(ctx.paths.eval_dir, ".fasta")[:20]:
        out.append((f"t11/{Path(fa).stem}", 11, fa))
    return out


def _gcode_metrics(res: CheckResult, picks: Dict[str, int], expected: Dict[str, int]) -> CheckResult:
    res.metrics = {
        "picks": Metric(picks, mode="exact"),
        "n_expected_table": Metric(sum(picks[k] == expected[k] for k in picks), mode="exact"),
    }
    res.info = {"n_genomes": len(picks), "wrong_vs_expected": {k: picks[k] for k in picks if picks[k] != expected[k]}}
    return res


def check_gcode_cpp(ctx: Context, name: str, backend: str) -> CheckResult:
    """The C++ classifier (``dgf_cpp.classify_fasta``; the GPU backend is ``dgf_infer --genetic-code 0``'s pre-pass,
    the CPU backend its fallback without a CUDA device)."""
    dgf_cpp = ctx.import_dgf_cpp()
    be = getattr(dgf_cpp.ClassifyBackend, backend.upper())
    sub = gcode_subset(ctx)
    res = CheckResult(name)
    picks = {}
    lock = _gpu(ctx) if backend.upper() == "GPU" else _nolock()
    with lock:
        for gid, _exp, fa in sub:
            picks[gid] = int(dgf_cpp.classify_fasta(fa, backend=be).best_table)
    return _gcode_metrics(res, picks, {g: e for g, e, _ in sub})


def check_gcode_python(ctx: Context, name: str) -> CheckResult:
    """``gene_finder.codon_table.classify_fasta`` (``identify-table``; ``predict --genetic-code file`` on
    multi-contig / N-containing input)."""
    from gene_finder.codon_table.classifier import classify_fasta

    sub = gcode_subset(ctx)
    picks = {gid: int(classify_fasta(fa).best_table) for gid, _e, fa in sub}
    return _gcode_metrics(CheckResult(name), picks, {g: e for g, e, _ in sub})


class _nolock:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


# =============================================================================================== output identity
def _fasta_head(src: Path, dst: Path, n: int) -> Path:
    """The first ``n`` records of ``src``, byte for byte."""
    if dst.exists():
        return dst
    k = 0
    with open(src, "rb") as fi, open(str(dst) + ".tmp", "wb") as fo:
        for line in fi:
            if line.startswith(b">"):
                k += 1
                if k > n:
                    break
            fo.write(line)
    os.replace(str(dst) + ".tmp", dst)
    return dst


def identity_inputs(ctx: Context) -> Dict[str, Path]:
    """genome: one eval genome (1.7 Mbp: chromosome + plasmid, 2 records); meta300: the first 300 MEGAHIT (CAMI)
    contigs; golden: the partial-genes golden FASTA of the C++ tests."""
    g = _need(ctx.paths.eval_dir / "streptobacillus_moniliformis_dsm_12112.fasta", "identity genome")
    m = _fasta_head(
        _need(ctx.paths.megahit, "MEGAHIT contigs (DGF_REGRESSION_MEGAHIT)"), ctx.work_dir / "meta300.fa", 300
    )
    return {"genome": g, "meta300": m, "golden": _need(ctx.paths.golden_fasta, "partial golden FASTA")}


def _gff_calls(path) -> Dict[Tuple, str]:
    """{(contig, start, end, strand, partial): score} of a dgf_infer GFF3 (plain or .gz)."""
    from gene_finder.data.ground_truth import _gff_attrs, iter_gff_cds

    out = {}
    for p in iter_gff_cds(path):
        if len(p) < 9:
            continue
        out[(p[0], int(p[3]), int(p[4]), p[6], _gff_attrs(p[8]).get("partial") or "00")] = p[5]
    return out


def gff_diff_summary(old_gz: Path, new: Path) -> str:
    a, b = _gff_calls(old_gz), _gff_calls(new)
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    rescored = sum(1 for k in set(a) & set(b) if a[k] != b[k])
    s = f"calls {len(a)} -> {len(b)}: {len(only_a)} lost, {len(only_b)} new, {rescored} re-scored"
    if only_a:
        s += f"; lost e.g. {only_a[0]}"
    if only_b:
        s += f"; new e.g. {only_b[0]}"
    return s


PREDICT_TIMEOUT_S = 3600  # the Python parity predict on one genome takes minutes; a hang must not stall the suite


def check_identity(ctx: Context, name: str, model: str) -> CheckResult:
    """Golden sha256s of ``dgf_infer`` GFF3 / .faa / .ffn on 3 inputs x partial genes off / on. On a mismatch, the
    stored golden GFF3 (``golden/``) gives a call-level diff summary."""
    res = CheckResult(name)
    sc = ctx.sidecar(model)
    inputs = identity_inputs(ctx)
    for inp, fa in inputs.items():
        res.metrics[f"{inp}/input_sha256"] = Metric(sha256_file(fa), mode="exact")
        for partial in (False, True):
            case = f"{inp}_{'partial' if partial else 'complete'}"
            out = ctx.work_dir / f"id_{model}_{case}.gff3"
            for ext in ("gff3", "faa", "ffn"):
                out.with_suffix(f".{ext}").unlink(missing_ok=True)
            with _gpu(ctx):
                ctx.run_dgf_infer(
                    ["-q", "--faa", "--ffn", "--partial-genes" if partial else "--no-partial-genes", fa, sc, out]
                )
            for ext in ("gff3", "faa", "ffn"):
                f = out.with_suffix(f".{ext}")
                if not f.is_file() or f.stat().st_size == 0:
                    raise RuntimeError(f"dgf_infer wrote no {f}")
                res.metrics[f"{case}/{ext}"] = Metric(sha256_file(f), mode="exact")
            gcase = f"identity_{model}_{case}.gff3"
            res.golden[gcase] = out
            gold = ctx.golden_dir / f"{gcase}.gz"
            if gold.is_file() and sha256_file(gold, decompress=True) != sha256_file(out):
                res.notes.append(f"{case}: {gff_diff_summary(gold, out)}")
    return res


# =============================================================================================== Python vs C++ parity
def check_parity(ctx: Context, name: str, model: str, genome: str) -> CheckResult:
    """``gene-finder predict`` (PyTorch, fp16, re-ranker on) vs ``dgf_infer`` (TensorRT fp16, its defaults) on one
    genome: the fraction of calls only one backend makes. Documented tolerance ~0.1% (precision-boundary flips)."""
    res = CheckResult(name)
    sc, ckpt = ctx.sidecar(model), ctx.ckpt(model)
    fa = _need(ctx.paths.eval_dir / f"{genome}.fasta", "parity genome")
    pdir = ctx.work_dir / f"parity_{model}"
    pdir.mkdir(exist_ok=True)
    cfg = pdir / "cfg.json"
    cfg.write_text(json.dumps({"tqdm_bar": False}))
    cpp_out = pdir / "cpp.gff3"
    with _gpu(ctx):
        py = subprocess.run(
            [
                os.environ.get("DGF_PYTHON", __import__("sys").executable),
                "-m",
                "gene_finder",
                "predict",
                str(fa),
                "--backend",
                "python",
                "--ckpt",
                str(ckpt),
                "-c",
                str(cfg),
                "-o",
                str(pdir),
                "--out-format",
                "gff3",
            ],
            capture_output=True,
            text=True,
            timeout=PREDICT_TIMEOUT_S,
        )
        if py.returncode != 0:
            raise RuntimeError(f"gene-finder predict failed: {py.stderr[-2000:]}")
        ctx.run_dgf_infer(["-q", fa, sc, cpp_out])
    a = {k[:4] for k in _gff_calls(pdir / "predictions.gff3")}
    b = {k[:4] for k in _gff_calls(cpp_out)}
    if not a or not b:
        raise RuntimeError(f"empty call set (python {len(a)}, C++ {len(b)})")
    diff = len(a ^ b)
    res.metrics = {"diff_frac": Metric(round(diff / max(len(a), len(b)), 6), PARITY_TOL)}
    res.info = {"n_python": len(a), "n_cpp": len(b), "python_only": len(a - b), "cpp_only": len(b - a)}
    if diff:
        res.notes.append(f"{len(a - b)} Python-only, {len(b - a)} C++-only of {len(a)}/{len(b)} calls")
    return res


# =============================================================================================== runtime
_RE_TOTAL = re.compile(r"Total time:\s*([0-9.]+)\s*ms")


def runtime_corpora(ctx: Context) -> Dict[str, Tuple[Path, int]]:
    """corpus -> (FASTA, timed reps): the 2.97 Mbp representative genome and the CAMI MEGAHIT assembly."""
    return {
        "rep_genome": (_need(ctx.paths.runtime_genome, "runtime genome (DGF_RUNTIME_GENOME)"), 10),
        "megahit": (_need(ctx.paths.megahit, "MEGAHIT contigs (DGF_REGRESSION_MEGAHIT)"), 3),
    }


# Runs shorter than the GPU's boost ramp measure the clock the previous job left: each timed run of such a corpus
# follows an untimed run of the same job.
_PRELOADED_CORPORA = ("rep_genome",)


def run_runtime(ctx: Context, models: Sequence[str], reps_scale: float = 1.0) -> List[CheckResult]:
    """Runtime protocol (``dgf_infer -v --pipelines auto``, the re-ranker-off ``norr`` sidecar): the engine's own
    ``Total time`` (the reported throughput metric) and the process wall time, 1 warm-up then interleaved reps (order rotated
    each round), medians. Keyed by power profile; the whole tier holds the GPU lock."""
    prof = platform_profile()
    corpora = runtime_corpora(ctx)
    jobs = [(c, m) for c in corpora for m in models]
    sidecars = {m: ctx.sidecar(m, norr=True) for m in models}
    samples: Dict[Tuple[str, str], Dict[str, List[float]]] = {j: {"total": [], "wall": []} for j in jobs}
    out = ctx.work_dir / "rt_out.gff3"

    def one(c, m):
        t0 = time.perf_counter()
        r = ctx.run_dgf_infer(["-v", "--no-partial-genes", "--pipelines", "auto", corpora[c][0], sidecars[m], out])
        wall = (time.perf_counter() - t0) * 1000.0
        mt = _RE_TOTAL.search(r.stdout + r.stderr)
        if not mt:
            raise RuntimeError("could not parse 'Total time' from dgf_infer -v")
        return float(mt.group(1)), wall

    with _gpu(ctx):
        busy = gpu_compute_apps()
        if busy:
            ctx.log(f"  [runtime] WARNING: {busy} other GPU compute process(es) running; timings are not clean")
        for j in jobs:  # warm-up
            one(*j)
        max_reps = max(max(1, int(round(r * reps_scale))) for _, r in corpora.values())
        for k in range(max_reps):
            order = jobs[k % len(jobs) :] + jobs[: k % len(jobs)]
            if k % 2:
                order = order[::-1]
            for c, m in order:
                if k < max(1, int(round(corpora[c][1] * reps_scale))):
                    if c in _PRELOADED_CORPORA:
                        one(c, m)  # clocks up (untimed)
                    t, w = one(c, m)
                    samples[(c, m)]["total"].append(t)
                    samples[(c, m)]["wall"].append(w)
    results = []
    for (c, m), s in samples.items():
        res = CheckResult(f"runtime/{c}/{m}")
        res.metrics = {
            "total_ms": Metric(round(statistics.median(s["total"]), 1), RUNTIME_TOL, "slowdown"),
            "wall_ms": Metric(round(statistics.median(s["wall"]), 1), RUNTIME_TOL, "slowdown"),
        }
        res.info = {
            "profile": prof,
            "reps": len(s["total"]),
            "total_min_ms": round(min(s["total"]), 1),
            "wall_min_ms": round(min(s["wall"]), 1),
            "other_gpu_procs": busy,
        }
        results.append(res)
    return results
