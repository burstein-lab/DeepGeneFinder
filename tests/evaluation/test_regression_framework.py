"""Unit tests of the ``gene-finder regression`` framework itself (comparison, recording, diff summary, the committed
baselines file). Data-free and CPU-only: the regression checks are NOT run here (they need the evaluation data, the
engines and a GPU; see wiki/Code-and-Tests.md#regression-suite and tests/regression/)."""

import contextlib
import gzip
import io
import json
import tempfile
import unittest
from pathlib import Path

from gene_finder.evaluation.regression import checks as C
from gene_finder.evaluation.regression import cli
from gene_finder.evaluation.regression.core import (
    DEFAULT_BASELINES,
    SHIPPED_MODELS,
    CheckResult,
    Metric,
    compare_check,
    compare_metric,
    load_baselines,
    record,
    summary_table,
)
from gene_finder.utils.hashing import sha256_file


class CompareTests(unittest.TestCase):
    def test_abs_tolerance(self):
        self.assertEqual(compare_metric("f1", Metric(0.8904, 0.0005), {"value": 0.8901}).status, "PASS")
        self.assertEqual(compare_metric("f1", Metric(0.8890, 0.0005), {"value": 0.8901}).status, "FAIL")
        # the committed tolerance wins over the check's default
        self.assertEqual(compare_metric("f1", Metric(0.8890, 0.0005), {"value": 0.8901, "tol": 0.002}).status, "PASS")

    def test_exact_dict_reports_the_differences(self):
        r = compare_metric(
            "picks", Metric({"a": 11, "b": 4}, mode="exact"), {"value": {"a": 11, "b": 25}, "mode": "exact"}
        )
        self.assertEqual(r.status, "FAIL")
        self.assertIn("b 25->4", r.note)
        self.assertEqual(
            compare_metric("sha", Metric("x", mode="exact"), {"value": "x", "mode": "exact"}).status, "PASS"
        )

    def test_slowdown_is_one_sided(self):
        base = {"value": 100.0, "tol": 0.10, "mode": "slowdown"}
        self.assertEqual(compare_metric("ms", Metric(109.0, 0.1, "slowdown"), base).status, "PASS")
        self.assertEqual(compare_metric("ms", Metric(111.0, 0.1, "slowdown"), base).status, "FAIL")
        fast = compare_metric("ms", Metric(70.0, 0.1, "slowdown"), base)
        self.assertEqual(fast.status, "PASS")
        self.assertIn("faster", fast.note)

    def test_check_status(self):
        res = CheckResult("c", metrics={"a": Metric(1.0, 0.1)})
        compare_check(res, {"c": {"a": {"value": 1.0}, "b": {"value": 2.0}}})
        self.assertEqual(res.status, "FAIL")  # baseline metric b was not measured
        self.assertEqual([r.status for r in res.rows], ["PASS", "MISSING"])
        new = CheckResult("n", metrics={"a": Metric(1.0)})
        compare_check(new, {})
        self.assertEqual(new.status, "NEW")
        skip = CheckResult("s", status="SKIP", notes=["no data"])
        compare_check(skip, {})
        self.assertEqual(skip.status, "SKIP")
        self.assertIn("SKIP", summary_table([res, new, skip]))


class RecordTests(unittest.TestCase):
    def test_record_keeps_tolerances_and_writes_deterministic_goldens(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "out.gff3"
            src.write_text("##gff-version 3\nc\tDGF\tCDS\t1\t90\t1\t+\t0\tID=gene_1\n")
            base = {"schema": 1, "quick": {"checks": {"x": {"f1": {"value": 0.5, "tol": 0.01, "mode": "abs"}}}}}
            res = CheckResult("x", metrics={"f1": Metric(0.6, 0.0005), "n": Metric(3, mode="exact")})
            res.golden["case.gff3"] = src
            skipped = CheckResult("y", status="SKIP")
            gdir = Path(td) / "golden"
            self.assertEqual(record(base, "quick", [res, skipped], {"date": "now"}, gdir), 1)
            x = base["quick"]["checks"]["x"]
            self.assertEqual(x["f1"], {"value": 0.6, "tol": 0.01, "mode": "abs"})
            self.assertEqual(x["n"]["mode"], "exact")
            self.assertNotIn("y", base["quick"]["checks"])
            g = gdir / "case.gff3.gz"
            self.assertEqual(sha256_file(g, decompress=True), sha256_file(src))
            first = g.read_bytes()
            record(base, "quick", [res], {}, gdir)
            self.assertEqual(g.read_bytes(), first)  # mtime=0: re-recording an unchanged file is a no-op in git

    def test_runtime_is_keyed_by_profile(self):
        base = {"schema": 1}
        res = CheckResult("runtime/g/m", metrics={"total_ms": Metric(10.0, 0.1, "slowdown")})
        record(base, "runtime", [res], {}, Path(tempfile.gettempdir()), profile="balanced")
        self.assertIn("runtime/g/m", base["runtime"]["balanced"]["checks"])


class DiffSummaryTests(unittest.TestCase):
    def test_gff_diff_summary(self):
        with tempfile.TemporaryDirectory() as td:
            old, new = Path(td) / "old.gff3.gz", Path(td) / "new.gff3"
            row = "c\tDGF\tCDS\t{}\t{}\t{}\t+\t0\tID=g{}\n"
            with gzip.open(old, "wt") as f:
                f.write(row.format(1, 90, 500, 1) + row.format(100, 300, 600, 2) + row.format(400, 600, 700, 3))
            new.write_text(row.format(1, 90, 500, 1) + row.format(100, 300, 650, 2) + row.format(403, 600, 700, 3))
            s = C.gff_diff_summary(old, new)
            self.assertIn("1 lost, 1 new, 1 re-scored", s)


class RuntimeHarnessTests(unittest.TestCase):
    def test_interleaved_medians_with_a_fake_engine(self):
        """run_runtime's bookkeeping (warm-up, interleaving, medians) without a GPU: dgf_infer is mocked."""
        import subprocess
        from unittest import mock

        from gene_finder.evaluation.regression.core import Context, Paths

        with tempfile.TemporaryDirectory() as td:
            fa = Path(td) / "g.fa"
            fa.write_text(">c\nACGT\n")
            paths = Paths(runtime_genome=fa, megahit=fa, gpu_lock=None, min_free_mib=0)
            ctx = Context(paths, Path(td) / "w", Path(td) / "b.json", log=lambda m: None)
            calls = []

            def fake(args, timeout=3600):
                calls.append((str(args[3]), str(args[4])))
                return subprocess.CompletedProcess(args, 0, "Total time: 12.5 ms\n", "")

            with (
                mock.patch.object(ctx, "sidecar", side_effect=lambda m, norr=False: Path(f"/e/{m}.norr.json")),
                mock.patch.object(ctx, "run_dgf_infer", side_effect=fake),
                mock.patch.object(C, "gpu_compute_apps", return_value=0),
            ):
                res = C.run_runtime(ctx, ["m1", "m2"], reps_scale=0.2)
        self.assertEqual(
            sorted(r.name for r in res),
            sorted(f"runtime/{c}/{m}" for c in ("rep_genome", "megahit") for m in ("m1", "m2")),
        )
        # 4 warm-ups + rep_genome 2 reps x 2 models (each after an untimed clock pre-load run) + megahit 1 rep x 2
        self.assertEqual(len(calls), 4 + 2 * 4 + 2)
        for r in res:
            self.assertEqual(r.metrics["total_ms"].value, 12.5)
            self.assertEqual(r.metrics["total_ms"].mode, "slowdown")


class PlanAndBaselinesTests(unittest.TestCase):
    def test_plans(self):
        quick = cli.plan("quick", [])
        names = [n for n, _, _ in quick]
        self.assertEqual(len(names), len(set(names)))
        # quick = C++ only: no Python-model checks
        self.assertFalse({C.check_parity, C.check_altcode_python, C.check_gcode_python} & {f for _, f, _ in quick})
        full = [n for n, _, _ in cli.plan("full", [])]
        self.assertEqual(len(full), len(set(full)))
        for m in SHIPPED_MODELS:
            self.assertIn(f"f1_98genomes/{m}", full)

    def test_missing_baselines_file_is_an_error(self):
        # e.g. inside the Docker image, which leaves tests/ out: a clear error, not every check reported as NEW
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stderr(io.StringIO()) as err:
            rc = cli.main(["--baselines", str(Path(d) / "missing.json")])
        self.assertEqual(rc, 2)
        self.assertIn("baselines file not found", err.getvalue())

    def test_committed_baselines_file(self):
        b = load_baselines(DEFAULT_BASELINES)
        blocks = [b.get("quick", {}), b.get("full", {})] + list((b.get("runtime") or {}).values())
        for blk in blocks:
            for check, metrics in blk.get("checks", {}).items():
                for name, spec in metrics.items():
                    self.assertIn("value", spec, f"{check}/{name}")
                    self.assertIn(spec.get("mode"), ("abs", "exact", "slowdown"), f"{check}/{name}")
                    if spec["mode"] != "exact":
                        self.assertGreater(spec["tol"], 0, f"{check}/{name}")
        json.dumps(b)  # serialisable


class TestVramGateWithoutNvidiaSmi(unittest.TestCase):
    """No nvidia-smi reading -> the VRAM gate is skipped (no 30 min wait, no ERROR)."""

    def test_gate_skipped(self):
        from unittest import mock

        from gene_finder.evaluation.regression import core

        paths = core.Paths(gpu_lock=None, min_free_mib=6000)
        logs = []
        with (
            mock.patch.object(core, "_sh", return_value=""),
            mock.patch.object(core.time, "sleep", side_effect=AssertionError("waited")),
        ):
            self.assertIsNone(core.free_vram_mib())
            with core.gpu_lock(paths, log=logs.append, wait_s=0):
                pass
        self.assertTrue(any("gate skipped" in m for m in logs), logs)


if __name__ == "__main__":
    unittest.main()
