"""``gene-finder regression``: accuracy / output-identity (/ runtime) regression checks against committed baselines.

    gene-finder regression                       # --quick: default model, C++ only, a few minutes
    gene-finder regression --full                # all 7 models x 98 genomes, table 4/25, metagenome, parity, Python
    gene-finder regression --quick --runtime     # + runtime (baselines keyed by /sys/firmware/acpi/platform_profile)
    gene-finder regression --full --record       # rewrite the tier's baselines from this run (deliberate!)

Prints a pass/fail table and exits 1 on any FAIL / ERROR (or a check without a baseline). Every number is compared
to ``tests/regression/baselines.json`` with the tolerance stored there. Docs: wiki/Code-and-Tests.md#regression-suite.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Callable, List, Tuple

from gene_finder.cli_common import finish, output_file, removed_option

from . import checks as C
from .core import (
    DEFAULT_BASELINES,
    DEFAULT_MODEL,
    REPO,
    SHIPPED_MODELS,
    CheckResult,
    Context,
    Paths,
    Skip,
    compare_check,
    load_baselines,
    platform_profile,
    provenance_diff,
    record,
    save_baselines,
    section,
    summary_table,
)

RUNTIME_MODELS = [DEFAULT_MODEL, "lean_cl1_edge_fast_c016w24", "lean_cl1_edge_fast_c004w16"]
MG_LENGTHS = (1000, 5000, 20000)
PARITY_GENOME = "streptobacillus_moniliformis_dsm_12112"

Plan = List[Tuple[str, Callable[..., CheckResult], dict]]


def plan(tier: str, models: List[str]) -> Plan:
    """(check name, function, kwargs) of a tier, in run order (cheap first; the slow Python checks last)."""
    p: Plan = []
    d = DEFAULT_MODEL
    if tier == "quick":
        for m in models or [d]:
            p.append((f"f1_10genomes/{m}", C.check_f1_genomes, dict(model=m, n=10)))
        p.append((f"identity/{d}", C.check_identity, dict(model=d)))
        p.append(("gcode_cpp_cpu", C.check_gcode_cpp, dict(backend="cpu")))
        p.append(("gcode_cpp_gpu", C.check_gcode_cpp, dict(backend="gpu")))
        for partial in (False, True):
            p.append(
                (
                    f"metagenome_300x3/{d}/{'partial' if partial else 'complete'}",
                    C.check_metagenome,
                    dict(model=d, lengths=MG_LENGTHS, n_frags=300, partial=partial),
                )
            )
    elif tier == "full":
        for m in models or SHIPPED_MODELS:
            p.append((f"f1_98genomes/{m}", C.check_f1_genomes, dict(model=m, n=None)))
        p.append((f"identity/{d}", C.check_identity, dict(model=d)))
        for t in (4, 25):
            p.append((f"altcode_cpp_t{t}/{d}", C.check_altcode_cpp, dict(model=d, table=t)))
        for partial in (False, True):
            p.append(
                (
                    f"metagenome_1000x3/{d}/{'partial' if partial else 'complete'}",
                    C.check_metagenome,
                    dict(model=d, lengths=MG_LENGTHS, n_frags=1000, partial=partial),
                )
            )
        p.append(("gcode_cpp_cpu", C.check_gcode_cpp, dict(backend="cpu")))
        p.append(("gcode_cpp_gpu", C.check_gcode_cpp, dict(backend="gpu")))
        p.append(("gcode_python", C.check_gcode_python, {}))
        p.append((f"parity/{d}/{PARITY_GENOME}", C.check_parity, dict(model=d, genome=PARITY_GENOME)))
        for t in (4, 25):
            p.append((f"altcode_python_t{t}/{d}", C.check_altcode_python, dict(model=d, table=t)))
    else:
        raise ValueError(tier)
    return p


def _run_one(ctx: Context, name: str, fn, kw) -> CheckResult:
    t0 = time.time()
    ctx.log(f"[regression] {name} ...")
    try:
        res = fn(ctx, name, **kw)
    except Skip as e:
        res = CheckResult(name, status="SKIP", notes=[str(e)])
    except Exception as e:  # noqa: BLE001 - report and continue with the other checks
        res = CheckResult(name, status="ERROR", notes=[f"{type(e).__name__}: {e}"])
        ctx.log(traceback.format_exc())
    res.seconds = time.time() - t0
    ctx.log(
        f"[regression] {name}: {res.status if res.status in ('SKIP', 'ERROR') else 'measured'} ({res.seconds:.1f}s)"
    )
    return res


def _report(ctx, title, results, base_sec, prov, recording: bool = False) -> int:
    for r in results:
        compare_check(r, base_sec.get("checks", {}))
    print(f"\n=== {title} ===")
    print(summary_table(results))
    notes = [f"{r.name}: {n}" for r in results for n in r.notes if r.status not in ("SKIP", "ERROR")]
    notes += [f"{r.name}: {n}" for r in results if r.status in ("SKIP", "ERROR") for n in r.notes[1:]]
    pd = provenance_diff(base_sec.get("provenance", {}), prov)
    if pd:
        print("\nvs the baseline run: " + "; ".join(pd))
    for n in notes:
        print(f"  note  {n}")
    print("\nchecks: " + ", ".join(f"{r.name} {r.status} {r.seconds:.0f}s" for r in results))
    bad = [r for r in results if r.status in ("FAIL", "ERROR", "NEW")]
    tot = sum(r.seconds for r in results)
    if recording:
        print(
            f"{title}: recording ({len(bad)} checks differ from / are missing in the old baselines; {tot / 60:.1f} min)"
        )
        return sum(r.status == "ERROR" for r in results)
    print(f"{title}: {len(results) - len(bad)}/{len(results)} ok ({tot / 60:.1f} min)" + (" -- FAILED" if bad else ""))
    return len(bad)


def build_parser() -> argparse.ArgumentParser:
    """The ``gene-finder regression`` argument parser; built here so the CLI conventions can be tested."""
    ap = argparse.ArgumentParser(
        prog="gene-finder regression",
        description="Accuracy / output-identity / runtime regression checks vs committed baselines "
        "(wiki/Code-and-Tests.md#regression-suite).",
    )
    tier = ap.add_mutually_exclusive_group()
    tier.add_argument("--quick", action="store_true", help="the quick tier (default): C++ only, a few minutes")
    tier.add_argument("--full", action="store_true", help="the full tier: all models / genomes, Python checks")
    tier.add_argument("--runtime-only", action="store_true", help="only the runtime checks")
    ap.add_argument("--runtime", action="store_true", help="also run the runtime checks (power-profile keyed)")
    ap.add_argument(
        "--models",
        metavar="LIST",
        default=None,
        help="comma list of models for the per-model checks (F1; runtime). Default: quick = lean_cl1_edge, "
        "full = the 7 shipped models, runtime = lean_cl1_edge + c016w24 + c004w16",
    )
    ap.add_argument(
        "--only", metavar="LIST", default=None, help="comma list of substrings: run only the checks whose name has one"
    )
    ap.add_argument(
        "--baselines",
        metavar="PATH",
        default=str(DEFAULT_BASELINES),
        help="baselines JSON (default: tests/regression/baselines.json)",
    )
    ap.add_argument(
        "--record",
        nargs="?",
        const="",
        default=None,
        metavar="PATH",
        help="write the measured values as the new baselines of the tier(s) run (into --baselines, or PATH); "
        "existing tolerances are kept. Use deliberately, when an intended change lands",
    )
    ap.add_argument("--work-dir", default=None, help="scratch dir (default: outputs/regression/run_<timestamp>)")
    ap.add_argument(
        "-o",
        "--output",
        dest="out",
        metavar="PATH",
        default=None,
        help="write the full results (+ provenance) to this JSON",
    )
    removed_option(ap, "--out", instead="-o/--output")
    ap.add_argument(
        "--runtime-reps-scale", type=float, default=1.0, help="scale the runtime reps (10 genome / 3 MEGAHIT)"
    )
    ap.add_argument("--list", action="store_true", help="list the checks of the selected tier(s) and exit")

    return finish(ap)


def main(argv=None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.out:
        output_file(a.out)

    tier_name = None if a.runtime_only else ("full" if a.full else "quick")
    models = [m.strip() for m in a.models.split(",")] if a.models else []
    only = [s.strip() for s in a.only.split(",")] if a.only else None
    p = plan(tier_name, models) if tier_name else []
    if only:
        p = [x for x in p if any(s in x[0] for s in only)]
    do_runtime = a.runtime or a.runtime_only
    if not p and not do_runtime:  # running nothing would exit 0, which reads as a pass
        ap.error(f"--only {a.only}: no check of the {tier_name} tier has it in its name (--list names them)")
    rt_models = models or RUNTIME_MODELS

    if a.list:
        for name, _fn, _kw in p:
            print(name)
        if do_runtime:
            for c in ("rep_genome", "megahit"):
                for m in rt_models:
                    print(f"runtime/{c}/{m}")
        return 0

    base_path = Path(a.baselines)
    if a.record is None and not base_path.is_file():
        print(
            f"[regression] baselines file not found: {base_path}. Run the suite from a clone of the code repository "
            "(the Docker image leaves tests/ out), or pass --baselines.",
            file=sys.stderr,
        )
        return 2
    rec_path = Path(a.record) if a.record else base_path
    baselines = load_baselines(rec_path if a.record is not None and rec_path.is_file() else base_path)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    work = Path(a.work_dir) if a.work_dir else REPO / "outputs" / "regression" / f"run_{stamp}"
    ctx = Context(
        Paths(),
        work,
        rec_path if a.record is not None else base_path,
        log=lambda m: print(m, flush=True),
        record=a.record is not None,
    )
    print(f"[regression] tier={tier_name or '-'} runtime={do_runtime} baselines={ctx.baselines_path} work={work}")

    failures, report, wrote = 0, {}, False
    if p:
        results = [_run_one(ctx, name, fn, kw) for name, fn, kw in p]
        prov = ctx.provenance(tier_name)
        sec = section(baselines, tier_name)
        failures += _report(ctx, f"{tier_name} tier", results, sec, prov, a.record is not None)
        report[tier_name] = {"provenance": prov, "results": [_res_json(r) for r in results]}
        if a.record is not None:
            n = record(baselines, tier_name, results, prov, ctx.golden_dir)
            print(f"[regression] recorded {n} {tier_name} checks")
            wrote = True

    if do_runtime:
        prof = platform_profile()
        sec = section(baselines, "runtime", prof)
        have = sorted((baselines.get("runtime") or {}).keys())
        if not sec.get("checks") and a.record is None:
            print(
                f"\n=== runtime: SKIP -- no runtime baselines for platform_profile={prof!r} (have: {have or 'none'}). "
                "Switch the power profile (e.g. powerprofilesctl set performance) or record them with --record. ==="
            )
            report["runtime"] = {"skipped": f"no baselines for profile {prof}"}
        else:
            t0 = time.time()
            try:
                results = C.run_runtime(ctx, rt_models, a.runtime_reps_scale)
            except Skip as e:
                results = [CheckResult("runtime", status="SKIP", notes=[str(e)])]
            except Exception as e:  # noqa: BLE001
                ctx.log(traceback.format_exc())
                results = [CheckResult("runtime", status="ERROR", notes=[f"{type(e).__name__}: {e}"])]
            for r in results:
                r.seconds = (time.time() - t0) / len(results)
            prov = ctx.provenance("runtime")
            failures += _report(ctx, f"runtime ({prof})", results, sec, prov, a.record is not None)
            report["runtime"] = {"profile": prof, "provenance": prov, "results": [_res_json(r) for r in results]}
            if a.record is not None:
                n = record(baselines, "runtime", results, prov, ctx.golden_dir, profile=prof)
                print(f"[regression] recorded {n} runtime checks for profile {prof}")
                wrote = True

    if wrote:
        save_baselines(rec_path, baselines)
        print(f"[regression] baselines written to {rec_path}")
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1, default=str) + "\n")
    return 1 if failures else 0


def _res_json(r: CheckResult) -> dict:
    return {
        "name": r.name,
        "status": r.status,
        "seconds": round(r.seconds, 1),
        "metrics": {k: m.value for k, m in r.metrics.items()},
        "rows": [
            {"metric": x.metric, "measured": x.measured, "expected": x.expected, "status": x.status, "note": x.note}
            for x in r.rows
        ],
        "notes": r.notes,
        "info": r.info,
    }


if __name__ == "__main__":
    sys.exit(main())
