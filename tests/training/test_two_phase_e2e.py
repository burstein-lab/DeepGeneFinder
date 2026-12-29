"""End-to-end CPU smoke test of ``train-two-phase``: tiny synthetic det + group caches and tiny
synthetic tune / eval genomes, 1 detection + 1 listwise epoch, single-pass, with and without edge truncation.
The saved checkpoint must load through the shared ``load_model`` and the losses must be finite."""

import contextlib
import io
import math
import os
import re
import tempfile
import unittest

import numpy as np

from gene_finder.model import required_halo
from gene_finder.preprocess.candidate_windows import MIN_CONTIG

_UP, _HEAD, _DILS = 90, 60, (1, 2)


def _write_genome(path_stem, rng, gene_at=5000):
    gene = "ATG" + "GCT" * 60 + "TAA"
    bg = "".join(rng.choice(list("ACGT"), MIN_CONTIG + 500))
    seq = bg[:gene_at] + gene + bg[gene_at + len(gene) :]
    with open(path_stem + ".fasta", "w") as fh:
        fh.write(">c1\n" + seq + "\n")
    with open(path_stem + ".gff", "w") as fh:
        fh.write(f"c1\tRefSeq\tCDS\t{gene_at + 1}\t{gene_at + len(gene)}\t.\t+\t0\tID=g\n")


def _write_caches(d, rng, n=400, train_genomes=("train0.fasta",)):
    halo = required_halo(7, _DILS)
    up_w = _UP + 2 * halo
    common = {
        "up": rng.integers(2, 6, (n, up_w)).astype(np.uint8),
        "st": rng.integers(2, 6, (n, _HEAD)).astype(np.uint8),
        "fv": rng.random((n, 4)).astype(np.float32),
        "y": (rng.random(n) < 0.3).astype(np.int64),
    }
    meta = {"train_genomes": np.array(train_genomes), "halo": np.int64(halo)}
    det, grp = os.path.join(d, "det.npz"), os.path.join(d, "group.npz")
    np.savez(det, **common, **meta)
    np.savez(grp, **common, gid=np.sort(rng.integers(0, n // 3, n)).astype(np.int64), **meta)
    return det, grp


class TwoPhaseEndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        rng = np.random.default_rng(0)
        cls.tune = os.path.join(cls.tmp.name, "tune")
        cls.eval = os.path.join(cls.tmp.name, "eval")
        for d in (cls.tune, cls.eval):
            os.makedirs(d)
        for i in range(2):
            _write_genome(os.path.join(cls.tune, f"tune{i}"), rng)
        _write_genome(os.path.join(cls.eval, "eval0"), rng)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _run(self, extra=()):
        import torch

        from gene_finder.inference.checkpoint_loader import load_model
        from gene_finder.training.recipes import two_phase

        rng = np.random.default_rng(1)
        work = tempfile.mkdtemp(dir=self.tmp.name)
        det, grp = _write_caches(work, rng)
        out = os.path.join(work, "m.pt")
        argv = [
            "--full-cache", det, "--group-cache", grp, "--up", str(_UP), "--head", str(_HEAD),
            "--det-epochs", "1", "--lw-epochs", "1", "--batch-size", "64", "--tower-dim", "16", "--coding-layers", "1",
            "--pool-heads", "2", "--non-coding-dilations", ",".join(map(str, _DILS)), "--val-genomes", "1",
            "--seed", "0", "--device", "cpu", "-o", out, "--no-report", "--tune-dir", self.tune,
            "--eval-dir", self.eval, "--n-eval", "1",
        ]  # fmt: skip
        buf = io.StringIO()
        torch.set_num_threads(2)
        with contextlib.redirect_stdout(buf):
            res = two_phase.main(argv + list(extra))
        log = buf.getvalue()
        losses = [float(x) for x in re.findall(r"\]\s+\d+/\d+ loss (\S+)", log)]
        self.assertEqual(len(losses), 2, log)  # one detection + one listwise epoch
        self.assertTrue(all(math.isfinite(x) for x in losses), losses)
        self.assertIn("micro", res)
        model = load_model(out, device="cpu")
        self.assertEqual(model.towers, ["up", "start"])
        self.assertEqual(int(model.halo), required_halo(7, _DILS))
        blob = torch.load(out, map_location="cpu", weights_only=True)
        return model, blob

    def test_single_pass(self):
        self._run()

    def test_single_pass_with_edge_truncation(self):
        _model, blob = self._run(extra=("--edge-p", "0.15"))
        self.assertEqual(blob["config"]["training"]["augment"]["edge_truncation"]["p"], 0.15)


if __name__ == "__main__":
    unittest.main()
