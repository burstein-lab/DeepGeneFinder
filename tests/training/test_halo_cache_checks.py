"""build-halo-cache: per-contig ground truth + stored halo; train-two-phase: cache-halo vs model-halo check."""

import os
import tempfile
import unittest

import numpy as np

from gene_finder.data import build_halo_cache as bhc
from gene_finder.model import GeneModel
from gene_finder.training.recipes.two_phase import _check_cache_halo

_GENE = "ATG" + "GCT" * 20 + "ATG" + "GCT" * 39 + "TAA"  # internal ATG: a 2-member stop group


class PerContigGroundTruthTests(unittest.TestCase):
    """Two contigs carry the same gene at the same coordinates, but the GFF annotates it only on c1:
    the c2 copy must be a negative (GFF genes are not pooled across seqids)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        rng = np.random.default_rng(3)
        p = 5000
        contigs = {}
        for name in ("c1", "c2"):
            bg = "".join(rng.choice(list("ACGT"), bhc.MIN_CONTIG + 2000))
            contigs[name] = bg[:p] + _GENE + bg[p + len(_GENE) :]
        cls.gene = (p, p + len(_GENE), 1)
        cls.fa = os.path.join(cls.tmp.name, "two.fasta")
        with open(cls.fa, "w") as fh:
            for name, seq in contigs.items():
                fh.write(f">{name} desc\n{seq}\n")
        with open(os.path.join(cls.tmp.name, "two.gff"), "w") as fh:
            fh.write(f"c1\tRefSeq\tCDS\t{p + 1}\t{p + len(_GENE)}\t.\t+\t0\tID=x\n")
            # a second seqid so the annotation is genuinely multi-contig
            fh.write("c3\tRefSeq\tCDS\t1\t300\t.\t+\t0\tID=y\n")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_detection_counts_only_the_annotated_contig(self):
        _, _, _, y = bhc.build_detection([self.fa], 90, 60, 4, 10_000_000, 0)
        self.assertEqual(int(y.sum()), 1)

    def test_group_counts_only_the_annotated_contig(self):
        out = bhc.build_group([self.fa], 90, 60, 4, 10_000_000, 0)
        self.assertEqual(int(out[3].sum()), 1)

    def test_cli_stores_halo(self):
        out_det = os.path.join(self.tmp.name, "det.npz")
        out_group = os.path.join(self.tmp.name, "group.npz")
        bhc.main(["--train-dir", self.tmp.name, "--out-det", out_det, "--out-group", out_group, "--neg-per-pos", "4"])
        for p in (out_det, out_group):
            d = np.load(p)
            self.assertEqual(int(d["halo"]), bhc.HALO)
            self.assertEqual(d["up"].shape[1], 90 + 2 * bhc.HALO)


class CheckCacheHaloTests(unittest.TestCase):
    def _model(self, dil):
        return GeneModel(
            towers=("up", "start"),
            single_pass=True,
            non_coding_dilations=dil,
            embedding_dim=8,
            tower_dim=8,
            classifier_hidden_dim=8,
            pool_heads=2,
            upstream_bp=90,
            orf_head_bp=60,
        )

    def _npz(self, up_cols, halo=None):
        path = os.path.join(self._tmp.name, f"c{up_cols}_{halo}.npz")
        extra = {} if halo is None else {"halo": np.int64(halo)}
        np.savez(path, up=np.zeros((2, up_cols), np.uint8), **extra)
        return np.load(path)

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def test_matching_halo_passes(self):
        m = self._model((1, 2, 4, 4, 8))
        self.assertEqual(m.halo, bhc.HALO)
        _check_cache_halo(self._npz(90 + 2 * m.halo, m.halo), "x", 90 + 2 * m.halo, m)

    def test_cache_without_halo_key_refused(self):
        m = self._model((1, 2, 4, 4, 8))
        with self.assertRaisesRegex(ValueError, "records no halo"):
            _check_cache_halo(self._npz(90 + 2 * m.halo), "x", 90 + 2 * m.halo, m)

    def test_mismatched_halo_raises(self):
        m = self._model((1, 4, 16, 16))
        self.assertNotEqual(m.halo, bhc.HALO)
        with self.assertRaisesRegex(ValueError, "halo"):
            _check_cache_halo(self._npz(90 + 2 * bhc.HALO, bhc.HALO), "x", 90 + 2 * bhc.HALO, m)
        with self.assertRaisesRegex(ValueError, "wide"):
            _check_cache_halo(self._npz(90 + 2 * m.halo, m.halo), "x", 90 + 2 * m.halo + 2, m)


class HeldOutGenomesTests(unittest.TestCase):
    """Model selection must not run on genomes the cache was built from."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        for i in range(6):
            open(os.path.join(self.tmp.name, f"g{i}.fasta"), "w").close()

    def tearDown(self):
        self.tmp.cleanup()

    def test_recorded_genomes_checked(self):
        from unittest import mock

        from gene_finder.training.recipes import two_phase as tp

        res = {"micro": (0.5, 0.5, 0.5)}
        with mock.patch.object(tp.genome_eval, "evaluate", return_value=res) as ev:
            # disjoint: the last 2n = 4 genomes are g2..g5, the cache holds g0, g1
            self.assertEqual(
                tp._val_micro(None, None, self.tmp.name, n=2, train_genomes={"g0.fasta", "g1.fasta"}), (0.5, 0.5, 0.5)
            )
            ev.assert_called_once()
            with self.assertRaisesRegex(ValueError, "are training genomes"):
                tp._val_micro(None, None, self.tmp.name, n=2, train_genomes={"g0.fasta", "g4.fasta"})

    def test_record_from_caches(self):
        import argparse

        from gene_finder.training.recipes import two_phase as tp

        p1, p2 = (os.path.join(self.tmp.name, n) for n in ("a.npz", "b.npz"))
        np.savez(p1, y=np.zeros(1), train_genomes=np.array(["g0.fasta"]))
        np.savez(p2, y=np.zeros(1))
        args = argparse.Namespace()
        tp._record_train_genomes(args, np.load(p1), p1)
        self.assertEqual(args.train_genomes, {"g0.fasta"})
        with self.assertRaisesRegex(ValueError, "records no train_genomes"):  # rebuild with build-halo-cache
            tp._record_train_genomes(args, np.load(p2), p2)


if __name__ == "__main__":
    unittest.main()
