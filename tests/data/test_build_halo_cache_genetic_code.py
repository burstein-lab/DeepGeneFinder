"""Genetic-code-aware halo-cache building (build-halo-cache --genetic-code) + merge-halo-cache."""

import os
import tempfile
import unittest

import numpy as np

from gene_finder.data import build_halo_cache as bhc
from gene_finder.data import merge_halo_cache as mhc
from gene_finder.data.ground_truth import gff_for
from gene_finder.preprocess.candidate_windows import genome_candidates

# ATG + 40 Ala codons + TGA (sense under tables 4/25) + 40 Ala + TAA: a table-4 gene that table 11 truncates at TGA
_READTHROUGH = "ATG" + "GCT" * 40 + "TGA" + "GCT" * 40 + "TAA"
_NORMAL = "ATG" + "GCT" * 60 + "TAA"


class GenomeCandidatesForCodeTests(unittest.TestCase):
    def test_tga_read_through(self):
        seq = "CCC" + _READTHROUGH + "CCC" * 10
        c11 = {c for c in bhc.genome_candidates_for_code(seq, 11)[0] if c[2] == 1}
        c4 = {c for c in bhc.genome_candidates_for_code(seq, 4)[0] if c[2] == 1}
        c25 = {c for c in bhc.genome_candidates_for_code(seq, 25)[0] if c[2] == 1}
        self.assertIn((3, 129, 1), c11)  # stops at the TGA under table 11
        self.assertNotIn((3, 252, 1), c11)
        self.assertIn((3, 252, 1), c4)  # reads through TGA to TAA: the longer candidate
        self.assertNotIn((3, 129, 1), c4)
        self.assertEqual(c4, c25)  # tables 4 and 25 share the stop set

    def test_table_11_is_the_default_enumeration(self):
        rng = np.random.default_rng(1)
        seq = "".join(rng.choice(list("ACGT"), 3000))
        a, fa, ra, na = genome_candidates(seq)
        b, fb, rb, nb = bhc.genome_candidates_for_code(seq)
        self.assertEqual(a, b)
        np.testing.assert_array_equal(fa, fb)
        np.testing.assert_array_equal(ra, rb)
        self.assertEqual(na, nb)

    def test_unsupported_code(self):
        with self.assertRaises(ValueError):
            bhc.genome_candidates_for_code("ATG" * 40, 2)

    def test_code_map_lookup(self):
        m = {None: 4, "a.fasta": 11, "b": 25}
        self.assertEqual(bhc._code_for("/x/a.fasta", m), 11)
        self.assertEqual(bhc._code_for("/x/b.fna", m), 25)
        self.assertEqual(bhc._code_for("/x/c.fasta", m), 4)
        self.assertEqual(bhc._code_for("/x/c.fasta", {}), 11)
        self.assertEqual(bhc._code_for("/x/c.fasta", 25), 25)
        self.assertEqual(gff_for("/d/g.fasta"), "/d/g.gff")  # the shared ground_truth.gff_for
        self.assertEqual(gff_for("/d/g.fna"), "/d/g.gff")  # the shared ground_truth.gff_for


class BuildCacheGeneticCodeTests(unittest.TestCase):
    """A >= MIN_CONTIG synthetic genome with one ordinary gene and one TGA read-through gene in its GFF."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        rng = np.random.default_rng(0)
        bg = "".join(rng.choice(list("ACGT"), bhc.MIN_CONTIG + 2000))
        p1, p2 = 5000, 12000
        seq = bg[:p1] + _NORMAL + bg[p1 : p2 - len(_NORMAL)] + _READTHROUGH + bg[p2 - len(_NORMAL) :]
        cls.g1 = (p1, p1 + len(_NORMAL), 1)
        q2 = p2  # _READTHROUGH starts at p2 (len(_NORMAL) inserted before, removed from the background slice)
        cls.g2 = (q2, q2 + len(_READTHROUGH), 1)
        assert seq[cls.g2[0] : cls.g2[1]] == _READTHROUGH
        cls.fa = os.path.join(cls.tmp.name, "synth.fasta")
        with open(cls.fa, "w") as fh:
            fh.write(">c1\n" + seq + "\n")
        with open(os.path.join(cls.tmp.name, "synth.gff"), "w") as fh:
            for s, e, _ in (cls.g1, cls.g2):
                fh.write(f"c1\tRefSeq\tCDS\t{s + 1}\t{e}\t.\t+\t0\tID=x\n")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _det(self, **kw):
        return bhc.build_detection([self.fa], 90, 60, 4, 10_000_000, 0, **kw)

    def test_detection_positives_follow_the_code(self):
        _, _, _, y11 = self._det()
        _, _, _, y4 = self._det(genetic_code=4)
        self.assertEqual(int(y11.sum()), 1)  # the read-through gene is not a table-11 candidate
        self.assertEqual(int(y4.sum()), 2)

    def test_default_equals_explicit_table_11(self):
        a = self._det()
        b = self._det(genetic_code=11)
        c = self._det(genetic_code={})  # map with no entries -> table 11
        for x, y, z in zip(a, b, c):
            np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(x, z)

    def test_group_cache_and_merge(self):
        out11 = bhc.build_group([self.fa], 90, 60, 4, 10_000_000, 0)
        out4 = bhc.build_group([self.fa], 90, 60, 4, 10_000_000, 0, genetic_code=4)
        self.assertGreaterEqual(int(out4[3].sum()), int(out11[3].sum()))
        paths = []
        for name, (up, st, fv, y, g) in (("base", out11), ("slice", out4)):
            p = os.path.join(self.tmp.name, f"{name}_group.npz")
            np.savez(p, up=up, st=st, fv=fv, y=y, gid=g, halo=np.int64(64), train_genomes=np.array(["synth.fasta"]))
            paths.append(p)
        merged_path = os.path.join(self.tmp.name, "merged_group.npz")
        mhc.main(["--group", *paths, "--out-group", merged_path])
        m = np.load(merged_path)
        self.assertEqual(len(m["y"]), len(out11[3]) + len(out4[3]))
        self.assertTrue(np.all(np.diff(m["gid"]) >= 0))
        np.testing.assert_array_equal(m["gid"][: len(out11[4])], out11[4])  # base gids kept
        self.assertEqual(int(m["gid"][len(out11[4])]), int(out11[4].max()) + 1 + int(out4[4][0]))
        np.testing.assert_array_equal(m["up"], np.concatenate([out11[0], out4[0]]))
        self.assertEqual(len(np.unique(m["gid"])), len(np.unique(out11[4])) + len(np.unique(out4[4])))

    def test_merge_detection(self):
        a, b = self._det(), self._det(genetic_code=4)
        paths = []
        for name, (up, st, fv, y) in (("a", a), ("b", b)):
            p = os.path.join(self.tmp.name, f"{name}_det.npz")
            np.savez(p, up=up, st=st, fv=fv, y=y, halo=np.int64(64), train_genomes=np.array(["synth.fasta"]))
            paths.append(p)
        out = mhc.merge_detection(paths)
        for k, i in (("up", 0), ("st", 1), ("fv", 2), ("y", 3)):
            np.testing.assert_array_equal(out[k], np.concatenate([a[i], b[i]]))
        bad = os.path.join(self.tmp.name, "bad_det.npz")
        np.savez(
            bad, up=a[0][:, :10], st=a[1], fv=a[2], y=a[3], halo=np.int64(64), train_genomes=np.array(["synth.fasta"])
        )
        with self.assertRaises(ValueError):
            mhc.merge_detection([paths[0], bad])

    def test_merge_carries_halo(self):
        a = self._det()
        paths = []
        for name, halo in (("h1", 64), ("h2", 64), ("old", None), ("h3", 112)):
            p = os.path.join(self.tmp.name, f"{name}_det.npz")
            extra = {} if halo is None else {"halo": np.int64(halo)}
            np.savez(p, up=a[0], st=a[1], fv=a[2], y=a[3], train_genomes=np.array(["synth.fasta"]), **extra)
            paths.append(p)
        self.assertEqual(int(mhc.merge_detection(paths[:2])["halo"]), 64)
        for bad in ([paths[0], paths[3]], paths[:3]):  # different halos; a cache without one
            with self.assertRaises(ValueError):
                mhc.merge_detection(bad)

    def test_cli_genetic_code_map(self):
        cmap = os.path.join(self.tmp.name, "codes.tsv")
        with open(cmap, "w") as fh:
            fh.write("# genome\tcode\nsynth\t4\n")
        self.assertEqual(bhc.load_genetic_code_map(cmap), {"synth": 4})
        out_det = os.path.join(self.tmp.name, "cli_det.npz")
        bhc.main(
            [
                "--train-dir",
                self.tmp.name,
                "--genetic-code-map",
                cmap,
                "--out-det",
                out_det,
                "--det-only",
                "--max-det",
                "10000000",
                "--neg-per-pos",
                "4",
            ]
        )
        self.assertEqual(int(np.load(out_det)["y"].sum()), 2)
        self.assertEqual(np.load(out_det)["train_genomes"].tolist(), ["synth.fasta"])

    def test_merge_train_genomes(self):
        a = self._det()
        paths = []
        for name, genomes in (("g1", ["x.fasta", "y.fasta"]), ("g2", ["z.fna"]), ("old", None)):
            p = os.path.join(self.tmp.name, f"tg_{name}_det.npz")
            extra = {} if genomes is None else {"train_genomes": np.array(genomes)}
            np.savez(p, up=a[0], st=a[1], fv=a[2], y=a[3], halo=np.int64(64), **extra)
            paths.append(p)
        self.assertEqual(mhc.merge_detection(paths[:2])["train_genomes"].tolist(), ["x.fasta", "y.fasta", "z.fna"])
        with self.assertRaises(ValueError):  # a cache without train_genomes
            mhc.merge_detection(paths)

    def test_only_flags_exclusive_and_output_dir_created_up_front(self):
        import contextlib
        import io

        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            bhc.main(["--train-dir", self.tmp.name, "--det-only", "--group-only"])
        out_group = os.path.join(self.tmp.name, "new", "sub", "g.npz")
        with contextlib.redirect_stdout(io.StringIO()):
            bhc.main(["--train-dir", self.tmp.name, "--group-only", "--out-group", out_group, "--neg-per-pos", "4"])
        self.assertEqual(np.load(out_group)["train_genomes"].tolist(), ["synth.fasta"])

    def test_no_genomes_or_no_candidates_fail_clearly(self):
        import contextlib
        import io

        empty = os.path.join(self.tmp.name, "empty")
        os.makedirs(empty)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as err:
            bhc.main(["--train-dir", empty, "--det-only", "--out-det", os.path.join(empty, "d.npz")])
        self.assertIn("no *.fasta files", err.getvalue())
        fa = os.path.join(empty, "x.fasta")  # a FASTA without its .gff: no candidates
        with open(fa, "w") as fh:
            fh.write(">x\nACGT\n")
        for build in (bhc.build_detection, bhc.build_group):
            with self.subTest(build=build.__name__), self.assertRaises(SystemExit) as cm:
                build([fa], 90, 60, 4, 1000, 0)
            self.assertIn("no ", str(cm.exception.code))

    def test_n_genomes_cap_across_dirs_warns(self):
        import contextlib
        import io
        import shutil

        d2 = os.path.join(self.tmp.name, "second")
        os.makedirs(d2, exist_ok=True)
        for ext in (".fasta", ".gff"):
            shutil.copy(os.path.join(self.tmp.name, "synth" + ext), os.path.join(d2, "synth2" + ext))
        base = ["--train-dir", f"{self.tmp.name},{d2}", "--det-only", "--max-det", "10000000", "--neg-per-pos", "4"]
        for n, warn in (("1", True), ("2", False)):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                bhc.main(base + ["--n-genomes", n, "--out-det", os.path.join(self.tmp.name, f"cap{n}.npz")])
            out = buf.getvalue()
            self.assertEqual("WARNING: --n-genomes" in out, warn, out)
            self.assertIn(f"building halo caches: {n} genomes", out)
            if warn:
                self.assertIn(f"{d2}: 0/1 kept", out)


if __name__ == "__main__":
    unittest.main()
