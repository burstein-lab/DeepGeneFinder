import json
import os
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from gene_finder.inference.export.cpp_fidelity import verdict

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_ASSETS = os.path.join(_REPO, "models", "genemodel", "lean_cl1_edge.partial")
_GOLDEN = os.path.join(_REPO, "gene_finder_cpp", "tests", "data", "v3_golden")


class TestFidelityVerdict(unittest.TestCase):
    def test_healthy_fp16_engine_passes(self):
        self.assertTrue(verdict({"corr": 0.999998, "mean_abs": 5e-5, "max_abs": 2e-3}, "fp16")["ok"])

    def test_trt_misfused_engine_fails(self):
        # a mis-fused engine: corr below the fp16 floor, mean and max |d| far above rounding noise
        self.assertFalse(verdict({"corr": 0.943, "mean_abs": 0.02, "max_abs": 0.27}, "fp16")["ok"])

    def test_low_variance_scores_pass_on_absolute_error(self):
        # untrained model: scores barely vary, so corr is low although every score is within 3e-5
        self.assertTrue(verdict({"corr": 0.99988, "mean_abs": 4e-6, "max_abs": 3e-5}, "fp32")["ok"])

    def test_floor_depends_on_precision(self):
        stats = {"corr": 0.99985, "mean_abs": 3e-4, "max_abs": 5e-3}
        self.assertTrue(verdict(stats, "bf16")["ok"])
        self.assertFalse(verdict(stats, "fp32")["ok"])

    def test_mean_error_bound(self):
        self.assertFalse(verdict({"corr": 0.99999, "mean_abs": 5e-3, "max_abs": 5e-2}, "fp16")["ok"])


@unittest.skipUnless(
    os.path.isfile(os.path.join(_ASSETS, "v3_bundle.json")), f"lean_cl1_edge partial-gene assets missing: {_ASSETS}"
)
class TestPartialFidelityEngineV0(unittest.TestCase):
    """check_partial_genes re-runs non-re-ranked contigs with keep0=None / engine_complete=None (production
    predict), so a wrong C++ engine-v0 (WIS keep-mask / complete calls) is caught, not echoed back from the dump."""

    def _run(self, corrupt_v0: bool):
        from gene_finder.inference.export import cpp_fidelity as cf
        from gene_finder.inference.post_processing.partial_genes.assets import PartialGeneBundle
        from gene_finder.inference.post_processing.partial_genes.core import PartialGeneCaller, Prepared, call_scores

        B = PartialGeneBundle.load(os.path.join(_ASSETS, "v3_bundle.json"))
        caller = PartialGeneCaller(B)
        recs = [json.loads(x) for x in open(_GOLDEN + ".jsonl")]
        recs = [r for r in recs if r["id"] == r["src"] and r["table"] == 11]
        # short free-mode contigs + the >= 20 kb lock-mode ones (whose output IS the engine's complete calls)
        recs = [r for r in recs if r["len"] < 20000][:8] + [r for r in recs if r["len"] >= 20000]
        seqs = {}
        name = None
        for line in open(_GOLDEN + ".fa"):
            line = line.strip()
            if line.startswith(">"):
                name = line[1:]
            elif name:
                seqs[name] = line
        frags = [(r["id"], seqs[r["src"]]) for r in recs]

        def fake_run(cmd, capture_output=True, text=True):
            dump = cmd[cmd.index("--partial-dump") + 1]
            with open(dump, "w") as f:
                f.write(json.dumps({"format": "dgf-v3-dump", "bundle_sha256": B.sha256}) + "\n")
                for r, (_, s) in zip(recs, frags):
                    C = np.asarray(r["C"], np.float64).reshape(-1, 4)
                    P3 = np.asarray(r["P3"], np.float64).reshape(-1, 4)
                    q = Prepared(len(s), C, P3, B.thr_bins, length_edges=B.length_edges)
                    # a broken engine v0: nothing survives its WIS / thresholds (the dump carries that mask + calls)
                    k0 = np.zeros(len(C), bool) if corrupt_v0 else q.keep0
                    eng = [] if corrupt_v0 else [(int(c[0]), int(c[1]), int(c[2])) for c, m in zip(C, q.v0_mask()) if m]
                    calls, det = caller.run_contig(s, C, P3, table=11, keep0=k0, engine_complete=eng)
                    scores = call_scores(calls, det, C, P3, eng)
                    rec = dict(
                        id=r["id"],
                        len=len(s),
                        table=11,
                        reranked=False,
                        C=r["C"],
                        P3=r["P3"],
                        complete=[list(x) for x in eng],
                        keep0=[int(i) for i in np.flatnonzero(k0)],
                        calls=[[c[0], c[1], c[2], c[3], float(sc)] for c, sc in zip(calls, scores)],
                        p5=list(map(float, det["p5"])),
                        p3=list(map(float, det["p3"])),
                        pfull=list(map(float, det["pfull"])),
                    )
                    f.write(json.dumps(rec) + "\n")
            return SimpleNamespace(returncode=0, stderr="")

        with (
            mock.patch.object(cf, "partial_fragments", return_value=frags),
            mock.patch.object(cf.subprocess, "run", side_effect=fake_run),
        ):
            return cf.check_partial_genes("eng.singlepass.json", "dgf_infer", _ASSETS, n_contigs=len(frags))

    def test_correct_engine_v0_passes_both_passes(self):
        res = self._run(corrupt_v0=False)
        self.assertEqual(res["n_contigs_v0"], 13)
        self.assertTrue(res["ok"])
        self.assertEqual(res["contigs_mismatch_v0"], 0)
        self.assertEqual(res["examples"], [])

    def test_wrong_engine_v0_is_caught(self):
        res = self._run(corrupt_v0=True)
        self.assertGreater(res["contigs_mismatch_v0"], 0)
        self.assertFalse(res["ok"])
        # only the production-path pass catches it: against the dump's own keep0 / complete calls all agree
        self.assertTrue(res["examples"] and all(e["mismatch"] == ["calls_v0"] for e in res["examples"]))


if __name__ == "__main__":
    unittest.main()
