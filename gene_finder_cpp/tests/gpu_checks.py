#!/usr/bin/env python3
"""Opt-in GPU checks of dgf_infer (ctest ``gpu_checks``; runs only with DGF_GPU_TESTS=1, exit 77 = skipped).

Byte identity of the outputs (GFF3 + --faa) across execution modes that must not change them:

* ``--pipelines`` 1 / 2 / 3, ``--shard-contigs`` on / off / auto, a manifest over 1 or 2 pipelines;
* single-pass packing (``DGF_PACK_BP=0`` vs the default packed units), also at ``--min-orf 30``
  (packed start/end windows clipped to the ORF's contig);
* streamed post-processing (``DGF_PP_STREAM=0`` / ``=1``) and the streamed partial-gene path
  (``--partial-param stream=0``);
* an ORF buffer far below the candidate count (``DGF_ORF_ROWS_EST=64``: the regrow-and-rerun path);
* gzip input vs the plain FASTA; an empty FASTA and one without a header (no genes, exit 0);
* with ``--baseline`` (or DGF_BASELINE_INFER), every output against another dgf_infer build (e.g. one built from
  the last release: an output-neutral change must give the same files);

and a ``--serve`` smoke test: a good job, a missing-FASTA job (ERROR line) and a good job again (the server
recovers), outputs identical to the single runs, exit 0 at EOF.

Inputs: the single-pass sidecar (--sidecar, else DGF_TEST_SP_ENGINE, else the lean_cl1_edge engine deployed for
this GPU under <repo>/outputs/rt_engines/), genomes from --genomes (else
gene_finder.utils.default_paths.EVAL_DIR: $DGF_EVAL_DIR, else $DGF_WORK_DIR/ncbi_eval_v3). The "metagenome" is the
first three genomes cut into 2-60 kb fragments (fixed seed).

    DGF_GPU_TESTS=1 python gpu_checks.py --dgf-infer build/dgf_infer --repo <repo> [--baseline <other dgf_infer>]
"""

from __future__ import annotations

import argparse
import filecmp
import glob
import gzip
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SKIP = 77


class Checks:
    def __init__(self, dgf_infer: str, sidecar: str, work: Path, baseline: str | None):
        self.dgf_infer = dgf_infer
        self.sidecar = sidecar
        self.work = work
        self.baseline = baseline
        self.failures: list[str] = []
        self.n = 0

    def run(self, name: str, fasta: str, extra=(), env=None, binary=None, fmt="gff3") -> Path:
        """dgf_infer -q --faa [extra] fasta sidecar <work>/<name>.<fmt>; returns the output path."""
        out = self.work / f"{name}.{fmt}"
        if binary is None and not any(x.endswith("partial-genes") for x in extra):  # (a baseline build may not know it)
            extra = ["--no-partial-genes", *extra]
        cmd = [binary or self.dgf_infer, "-q", "--faa", *extra, fasta, self.sidecar, str(out)]
        r = subprocess.run(cmd, env={**os.environ, **(env or {})}, capture_output=True, text=True, timeout=3600)
        if r.returncode != 0:
            raise RuntimeError(f"{name}: exit {r.returncode}: {' '.join(cmd)}\n{r.stderr[-2000:]}")
        return out

    def same(self, what: str, a: Path, b: Path) -> None:
        self.n += 1
        ok = filecmp.cmp(a, b, shallow=False)
        fa, fb = a.with_suffix(".faa"), b.with_suffix(".faa")
        if ok and fa.exists() and fb.exists():
            ok = filecmp.cmp(fa, fb, shallow=False)
        print(f"{'ok  ' if ok else 'FAIL'} {what}", flush=True)
        if not ok:
            self.failures.append(what)

    def same_calls(self, what: str, a: Path, b: Path) -> None:
        """:meth:`same` against another build; one from before 0.3.0 writes no ``transl_table``."""
        text = b.read_text()
        if ";transl_table=" not in text:
            plain = a.with_name(f"{a.stem}_plain{a.suffix}")
            plain.write_text(re.sub(r";transl_table=\d+$", "", a.read_text(), flags=re.M))
            if a.with_suffix(".faa").exists():
                shutil.copy(a.with_suffix(".faa"), plain.with_suffix(".faa"))
            a = plain
        self.same(what, a, b)

    def expect(self, what: str, cond: bool, detail: str = "") -> None:
        self.n += 1
        print(f"{'ok  ' if cond else 'FAIL'} {what}{'' if cond else ': ' + detail}", flush=True)
        if not cond:
            self.failures.append(what)


def write_fasta(path: Path, recs) -> None:
    with open(path, "w") as f:
        for name, seq in recs:
            f.write(f">{name}\n")
            for i in range(0, len(seq), 80):
                f.write(seq[i : i + 80] + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dgf-infer", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--sidecar", default=os.environ.get("DGF_TEST_SP_ENGINE"))
    ap.add_argument("--genomes", help="genome directory (default: default_paths.EVAL_DIR)")
    ap.add_argument("--baseline", default=os.environ.get("DGF_BASELINE_INFER"))
    ap.add_argument("--keep", action="store_true", help="keep the work directory")
    a = ap.parse_args()
    if os.environ.get("DGF_GPU_TESTS") != "1":
        print("gpu_checks: skipped (opt-in: set DGF_GPU_TESTS=1; needs the GPU)")
        return SKIP
    repo = Path(a.repo)
    sys.path.insert(0, str(repo))
    from gene_finder.inference.deploy import deployed_sidecar
    from gene_finder.preprocess.fasta import iter_fasta
    from gene_finder.utils.default_paths import EVAL_DIR

    sidecar = a.sidecar or deployed_sidecar(repo)
    if not sidecar or not os.path.isfile(sidecar):
        print(
            "gpu_checks: skipped (no single-pass sidecar: --sidecar / DGF_TEST_SP_ENGINE, or a deployed lean_cl1_edge)"
        )
        return SKIP
    gdir = a.genomes or EVAL_DIR
    genomes = sorted(glob.glob(os.path.join(gdir, "*.fasta")))
    if len(genomes) < 3:
        print(f"gpu_checks: skipped (needs >= 3 genomes in {gdir}: --genomes / DGF_EVAL_DIR)")
        return SKIP

    work = Path(tempfile.mkdtemp(prefix="dgf_gpu_checks_"))
    c = Checks(a.dgf_infer, sidecar, work, a.baseline)
    print(f"gpu_checks: {a.dgf_infer} on {sidecar}; work dir {work}", flush=True)
    try:
        g = genomes[0]
        # ---- metagenome: three genomes cut into 2-60 kb fragments ----------------------------------------
        rng = random.Random(6)
        frags = []
        for gi, path in enumerate(genomes[:3]):
            for name, seq in iter_fasta(path):
                i = 0
                while i < len(seq):
                    n = rng.randint(2000, 60000)
                    frags.append((f"g{gi}_{name}_{i}", seq[i : i + n]))
                    i += n
        meta = work / "meta.fa"
        write_fasta(meta, frags)
        m = str(meta)

        # ---- single genome -------------------------------------------------------------------------------
        base = c.run("g_base", g)
        c.same(
            "genome: DGF_ORF_ROWS_EST=64 (ORF buffer regrow + rerun)",
            base,
            c.run("g_rows", g, env={"DGF_ORF_ROWS_EST": "64"}),
        )
        c.same("genome: DGF_PACK_BP=0 (unpacked units)", base, c.run("g_nopack", g, env={"DGF_PACK_BP": "0"}))
        c.same(
            "genome: --pipelines 2 --shard-contigs on",
            base,
            c.run("g_p2", g, ["--pipelines", "2", "--shard-contigs", "on"]),
        )
        gz = work / "g.fasta.gz"
        with open(g, "rb") as fi, gzip.open(gz, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        c.same("genome: gzip input", base, c.run("g_gz", str(gz)))

        # ---- metagenome: pipelines / sharding / packing / streaming ------------------------------------------
        mb = c.run("m_base", m)
        c.same("meta: --pipelines 2 (auto shard)", mb, c.run("m_p2", m, ["--pipelines", "2"]))
        c.same(
            "meta: --pipelines 3 --shard-contigs on",
            mb,
            c.run("m_p3", m, ["--pipelines", "3", "--shard-contigs", "on"]),
        )
        c.same(
            "meta: --pipelines 2 --shard-contigs off",
            mb,
            c.run("m_p2off", m, ["--pipelines", "2", "--shard-contigs", "off"]),
        )
        c.same("meta: DGF_PACK_BP=0", mb, c.run("m_nopack", m, env={"DGF_PACK_BP": "0"}))
        c.same("meta: DGF_PP_STREAM=0", mb, c.run("m_nostream", m, env={"DGF_PP_STREAM": "0"}))
        c.same("meta: DGF_PP_STREAM=1", mb, c.run("m_stream", m, env={"DGF_PP_STREAM": "1"}))
        c.same("meta: DGF_ORF_ROWS_EST=64", mb, c.run("m_rows", m, env={"DGF_ORF_ROWS_EST": "64"}))
        o30 = c.run("m_o30", m, ["--min-orf", "30"])
        c.same(
            "meta: --min-orf 30, DGF_PACK_BP=0 vs packed",
            o30,
            c.run("m_o30_nopack", m, ["--min-orf", "30"], env={"DGF_PACK_BP": "0"}),
        )
        mp = c.run("m_partial", m, ["--partial-genes"])
        c.same(
            "meta --partial-genes: --partial-param stream=0",
            mp,
            c.run("m_partial_nostream", m, ["--partial-genes", "--partial-param", "stream=0"]),
        )
        c.same(
            "meta --partial-genes: --pipelines 2", mp, c.run("m_partial_p2", m, ["--partial-genes", "--pipelines", "2"])
        )

        out = work / "m_default.gff3"
        subprocess.run([a.dgf_infer, "-q", "--faa", m, sidecar, str(out)], check=True, capture_output=True)
        c.same("meta: partial genes on by default", mp, out)
        r = subprocess.run(
            [a.dgf_infer, "-q", "--faa", "-m", "60", m, sidecar, str(out)], capture_output=True, text=True
        )
        c.expect("meta: -m 60 turns them off with a warning", r.returncode == 0 and "partial genes are off" in r.stderr)
        c.same("meta: -m 60 == --no-partial-genes", c.run("m_60", m, ["-m", "60"]), out)
        r = subprocess.run(
            [a.dgf_infer, "-q", "--partial-genes", "-m", "60", m, sidecar, str(out)], capture_output=True
        )
        c.expect("meta: --partial-genes -m 60 is an error", r.returncode == 1)

        moved = work / "engine_without_assets"
        moved.mkdir()
        for f in Path(sidecar).resolve().parent.iterdir():
            if f.is_file():
                (moved / f.name).symlink_to(f)
        cmd = [a.dgf_infer, "-q", "--faa", m, str(moved / Path(sidecar).name), str(out)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        c.expect("meta: assets missing: a warning", r.returncode == 0 and "partial genes are off" in r.stderr, r.stderr)
        c.same("meta: assets missing == --no-partial-genes", mb, out)

        # ---- transl_table: each gene's table is the one its protein was translated with ------------------------
        in_gff = dict(re.findall(r"\tID=(gene_\d+);.*;transl_table=(\d+)$", mb.read_text(), flags=re.M))
        in_faa = dict(re.findall(r" gene_id=(gene_\d+) .* table=(\d+) ", mb.with_suffix(".faa").read_text()))
        c.expect("meta: transl_table == the .faa table", bool(in_gff) and in_gff == in_faa, f"{len(in_gff)} genes")

        # ---- manifest over several genomes ----------------------------------------------------------------
        def manifest(tag: str, pipelines: str):
            tsv = work / f"jobs_{tag}.tsv"
            outs = [work / f"man_{tag}_{i}.gff3" for i in range(3)]
            tsv.write_text("".join(f"{genomes[i]}\t{outs[i]}\n" for i in range(3)))
            r = subprocess.run(
                [a.dgf_infer, "-q", "--pipelines", pipelines, "--manifest", str(tsv), sidecar],
                capture_output=True,
                text=True,
                timeout=3600,
            )
            if r.returncode != 0:
                raise RuntimeError(f"manifest {tag}: exit {r.returncode}\n{r.stderr[-2000:]}")
            return outs

        m1, m2 = manifest("p1", "1"), manifest("p2", "2")
        for i in range(3):
            c.same(f"manifest genome {i}: --pipelines 1 vs 2", m1[i], m2[i])

        # ---- inputs without records ---------------------------------------------------------------------
        for tag, text in (("empty", ""), ("junk", "no header here\nACGT\n")):
            fa = work / f"{tag}.fa"
            fa.write_text(text)
            out = c.run(f"in_{tag}", str(fa))
            body = [ln for ln in out.read_text().splitlines() if not ln.startswith("#")]
            c.expect(f"input without records ({tag}): exit 0, no genes", body == [], f"{len(body)} rows")

        # ---- against another build ----------------------------------------------------------------------
        if c.baseline:
            c.same_calls("baseline build: genome", base, c.run("b_g", g, binary=c.baseline))
            c.same_calls("baseline build: metagenome", mb, c.run("b_m", m, binary=c.baseline))
            c.same_calls(
                "baseline build: metagenome --partial-genes",
                mp,
                c.run("b_mp", m, ["--partial-genes"], binary=c.baseline),
            )
            c.same_calls(
                "baseline build: metagenome --pipelines 2",
                mb,
                c.run("b_m2", m, ["--pipelines", "2"], binary=c.baseline),
            )
        else:
            print("note: no --baseline / DGF_BASELINE_INFER: the comparison against another build is skipped")

        # ---- --serve ------------------------------------------------------------------------------------
        s1, s2 = work / "serve1.gff3", work / "serve2.gff3"
        jobs = f"{g}\t{s1}\n{work / 'missing.fa'}\t{work / 'never.gff3'}\n# comment\n{g}\t{s2}\n"
        r = subprocess.run(
            [a.dgf_infer, "--serve", "--no-partial-genes", sidecar],
            input=jobs,
            capture_output=True,
            text=True,
            timeout=3600,
        )
        lines = r.stdout.splitlines()
        c.expect("--serve: exit 0 at EOF", r.returncode == 0, f"exit {r.returncode}: {r.stderr[-500:]}")
        c.expect(
            "--serve: DONE, ERROR, DONE", [ln.split("\t")[0] for ln in lines] == ["DONE", "ERROR", "DONE"], repr(lines)
        )
        c.expect("--serve: ERROR names the job", len(lines) > 1 and str(work / "never.gff3") in lines[1], repr(lines))
        if s1.exists() and s2.exists():
            # --serve writes no --faa: compare the GFF3 only
            c.same("--serve: first job == single run", s1, base.with_suffix(".gff3"))
            c.same("--serve: job after the failed one == single run", s2, base.with_suffix(".gff3"))
        else:
            c.expect("--serve: outputs written", False, "missing output")
    except Exception as e:
        c.failures.append(f"error: {e}")
        print(f"FAIL {e}", flush=True)
    finally:
        if not a.keep and not c.failures:
            shutil.rmtree(work, ignore_errors=True)
    print(f"gpu_checks: {c.n - len(c.failures)}/{c.n} passed" + (f"; failed: {c.failures}" if c.failures else ""))
    if c.failures:
        print(f"(outputs kept in {work})")
    return 1 if c.failures else 0


if __name__ == "__main__":
    sys.exit(main())
