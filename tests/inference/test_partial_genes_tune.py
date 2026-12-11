"""tune-partial building blocks: genome selection, raw-score cache, fragments, hexamer table, labels, folds, bundle
compare, CLI."""

import json
import os
import random
import tempfile
import unittest
import unittest.mock

import numpy as np

from gene_finder.data import partial_fragments as PF
from gene_finder.evaluation import fragment_scoring as S
from gene_finder.inference.post_processing.partial_genes import assets as A
from gene_finder.inference.post_processing.partial_genes import tune as T


def _write_genome(d, name, seq_by_contig, genes):
    fa = os.path.join(d, f"{name}.fasta")
    with open(fa, "w") as fh:
        for c, s in seq_by_contig.items():
            fh.write(f">{c} desc\n")
            for i in range(0, len(s), 70):
                fh.write(s[i : i + 70] + "\n")
    with open(fa[:-6] + ".gff", "w") as fh:
        fh.write("##gff-version 3\n")
        for c, a, b, st in genes:
            fh.write(f"{c}\tRefSeq\tCDS\t{a + 1}\t{b}\t.\t{'+' if st == 1 else '-'}\t0\tID=x\n")
    return fa


def _rand(n, seed, gc=0.5):
    rng = np.random.default_rng(seed)
    p = [(1 - gc) / 2, gc / 2, gc / 2, (1 - gc) / 2]
    return "".join(rng.choice(list("ACGT"), n, p=p))


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.genomes = [
            (f"{g}_sp{i}", f"/x/{g}_sp{i}.fasta", f"/x/{g}_sp{i}.gff")
            for g in ("alpha", "beta", "gamma", "delta", "eps")
            for i in range(3)
        ]
        self.genomes.sort(key=lambda g: g[1])

    def test_alphabetical_last(self):
        out = T.pick_tune_genomes(self.genomes, n=4, alphabetical_last=True)
        self.assertEqual(out, self.genomes[-4:])

    def test_explicit(self):
        out = T.pick_tune_genomes(self.genomes, names=["gamma_sp1", "alpha_sp0"])
        self.assertEqual([g[0] for g in out], ["alpha_sp0", "gamma_sp1"])  # sorted
        with self.assertRaises(SystemExit):
            T.pick_tune_genomes(self.genomes, names=["nope"])

    def test_genus_spread_is_seeded_and_distinct(self):
        with tempfile.TemporaryDirectory() as tmp:
            gs = []
            for g in self.genomes:
                fa = os.path.join(tmp, os.path.basename(g[1]))
                for p in (fa, fa[:-6] + ".gff"):
                    with open(p, "w"):
                        pass
                gs.append((g[0], fa, fa[:-6] + ".gff"))
            a = T.pick_tune_genomes(gs, n=3, seed=1)
            b = T.pick_tune_genomes(gs, n=3, seed=1)
            c = T.pick_tune_genomes(gs, n=5, seed=2)
            self.assertEqual(a, b)
            self.assertEqual(len({T.genus_of(g[0]) for g in a}), 3)
            self.assertEqual(len({T.genus_of(g[0]) for g in c}), 5)
            d = T.pick_tune_genomes(gs, n=3, seed=1, exclude_genera=["alpha", "beta"])
            self.assertFalse({T.genus_of(g[0]) for g in d} & {"alpha", "beta"})
            with self.assertRaises(SystemExit):
                T.pick_tune_genomes(gs, n=6, seed=1)

    def test_default_pick_excludes_training_genomes(self):
        with tempfile.TemporaryDirectory() as tmp:
            gs = []
            for g in self.genomes:
                fa = os.path.join(tmp, os.path.basename(g[1]))
                for p in (fa, fa[:-6] + ".gff"):
                    with open(p, "w"):
                        pass
                gs.append((g[0], fa, fa[:-6] + ".gff"))
            train = T.training_genome_names(
                gs, n_train=9
            )  # alpha/beta/delta x3 (sorted: alpha, beta, delta, eps, gamma)
            self.assertEqual(train, {g[0] for g in gs[:9]})
            out = T.pick_tune_genomes(gs, n=2, seed=1, exclude_names=train)
            self.assertFalse({g[0] for g in out} & train)
            self.assertEqual({T.genus_of(g[0]) for g in out}, {"eps", "gamma"})
            with self.assertRaises(SystemExit):  # only 2 genera left
                T.pick_tune_genomes(gs, n=3, seed=1, exclude_names=train)
            # without exclusion (n_train 0) the pick is the pre-exclusion one, byte for byte
            self.assertEqual(T.training_genome_names(gs, n_train=0), set())
            self.assertEqual(
                T.pick_tune_genomes(gs, n=3, seed=1, exclude_names=set()), T.pick_tune_genomes(gs, n=3, seed=1)
            )
            # alphabetical / explicit picks are never altered by the exclusion (the caller warns instead)
            self.assertEqual(T.pick_tune_genomes(gs, n=4, alphabetical_last=True, exclude_names=train), gs[-4:])
            lst = os.path.join(tmp, "train.txt")
            with open(lst, "w") as fh:
                fh.write("# training genomes\nalpha_sp0.fasta\n/some/dir/beta_sp1.fna\ngamma_sp2\n")
            self.assertEqual(T.training_genome_names(gs, training_list=lst), {"alpha_sp0", "beta_sp1", "gamma_sp2"})

    def test_run_warns_when_a_pick_is_a_training_genome(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(4):
                for ext in (".fasta", ".gff"):
                    with open(os.path.join(tmp, f"g{i}_sp{ext}"), "w"):
                        pass
            args = T.build_parser().parse_args(
                ["--ckpt", "m.pt", "--train-dir", tmp, "--out-dir", tmp, "--work-dir", tmp, "--n-train-genomes", "3"]
            )
            args.tune_genomes, args.n_tune = ["g1_sp", "g3_sp"], 2

            class _Stop(Exception):
                pass

            def stop(*a, **k):
                raise _Stop

            orig = T.thresholds_for
            T.thresholds_for = stop  # stop run() right after the genome selection
            try:
                with self.assertLogs(T.logger, "WARNING") as cm, self.assertRaises(_Stop):
                    T.run(args)
            finally:
                T.thresholds_for = orig
            self.assertTrue(any("g1_sp" in m and "training genomes" in m for m in cm.output), cm.output)
            self.assertFalse(any("g3_sp" in m for m in cm.output if "training genomes" in m))

    def test_exclude_genera_from_accession_named_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "GCF_000005845.2.fna"), "w") as fh:
                fh.write(">NZ_CP000001.1 Escherichia coli str. K-12, complete genome\nACGT\n")
            with open(os.path.join(tmp, "GCA_000000001.1.fna"), "w") as fh:
                fh.write(">CP1.1 Candidatus Gracilibacteria bacterium\nACGT\n")
            for n in ("GCF_000005845.2.gff", "GCF_999.1.gff", "bacillus_subtilis.gff"):
                with open(os.path.join(tmp, n), "w"):
                    pass
            with self.assertLogs(T.logger, "WARNING") as cm:  # GCF_999.1: a GFF only, no header to read
                g = T.exclude_genera_from_dirs([tmp])
            self.assertEqual(g, ["bacillus", "escherichia", "gracilibacteria"])
            self.assertNotIn("gcf", g)
            self.assertTrue(any("GCF_999.1" in m for m in cm.output))

    def test_hexamer_pool_excludes_tuning_and_is_spread(self):
        tune = self.genomes[-3:]
        pool = T.hexamer_genome_pool(self.genomes, tune, n=4)
        self.assertEqual(len(pool), 4)
        self.assertFalse({g[0] for g in pool} & {g[0] for g in tune})
        self.assertEqual(pool[0], self.genomes[0])
        self.assertEqual(pool[-1], self.genomes[-4])


class RawCacheKeyTests(unittest.TestCase):
    def test_keyed_cache_is_reused_only_on_an_identical_key(self):
        frags = [dict(gname="g1", contig="c1", f0=0, f1=1000), dict(gname="g1", contig="c1", f0=1000, f1=2000)]
        key = T.raw_cache_key(frags, "ab" * 32, "fp16", 11, 400_000, "cuda:GPU A")
        rows = [("C0", "P0"), ("C1", "P1")]
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "raw_tune_1000.pkl")
            self.assertIsNone(T.read_keyed_raw_cache(p, key))  # absent
            T.write_keyed_raw_cache(p, key, rows)
            self.assertEqual(T.read_keyed_raw_cache(p, key), rows)
            for other in (
                T.raw_cache_key(frags[:1], "ab" * 32, "fp16", 11, 400_000, "cuda:GPU A"),  # other fragments
                T.raw_cache_key([dict(frags[0], f1=999), frags[1]], "ab" * 32, "fp16", 11, 400_000, "cuda:GPU A"),
                T.raw_cache_key(frags, "cd" * 32, "fp16", 11, 400_000, "cuda:GPU A"),  # other checkpoint
                T.raw_cache_key(frags, "ab" * 32, "bf16", 11, 400_000, "cuda:GPU A"),  # other precision
                T.raw_cache_key(frags, "ab" * 32, "fp16", 4, 400_000, "cuda:GPU A"),  # other genetic code
                T.raw_cache_key(frags, "ab" * 32, "fp16", 11, 400_000, "cuda:GPU B"),  # other GPU
                T.raw_cache_key(frags, "ab" * 32, "fp16", 11, 400_000, "cpu"),  # other device
            ):
                self.assertNotEqual(other, key)
                self.assertIsNone(T.read_keyed_raw_cache(p, other))
            import pickle

            with open(p, "wb") as fh:  # an unkeyed cache: rescored
                pickle.dump(rows, fh)
            self.assertIsNone(T.read_keyed_raw_cache(p, key))

    def test_device_tag(self):
        self.assertEqual(T.device_tag("cpu"), "cpu")
        with unittest.mock.patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(T.device_tag("cuda"), "cuda")
        with (
            unittest.mock.patch("torch.cuda.is_available", return_value=True),
            unittest.mock.patch("torch.cuda.current_device", return_value=0),
            unittest.mock.patch("torch.cuda.get_device_name", side_effect=lambda i: f"GPU{i}"),
        ):
            self.assertEqual(T.device_tag("cuda"), T.device_tag("cuda:0"))
            self.assertEqual(T.device_tag("cuda:1"), "cuda:GPU1")


class FragmentTests(unittest.TestCase):
    def test_tiling_and_seeding(self):
        G = {"g1": ({"c1": "A" * 2500, "c2": "C" * 1050}, {"c1": {(100, 400, 1), (900, 1200, -1)}})}
        fr = PF.tune_fragments(G, ["g1"], lengths=(1000,), caps={1000: 10})
        self.assertEqual(
            sorted((f["contig"], f["f0"], f["f1"]) for f in fr[1000]),
            [("c1", 0, 1000), ("c1", 1000, 2000), ("c1", 2000, 2500), ("c2", 0, 1000)],
        )  # c2 50 bp tail dropped
        # the shuffle is Random(1000 + L)
        ref = PF.tile(G, ["g1"], 1000, random.Random(2000))
        self.assertEqual(fr[1000], ref[:10])
        f = next(x for x in fr[1000] if x["contig"] == "c1" and x["f0"] == 0)
        self.assertEqual(f["gt"], {(100, 400, 1)})
        self.assertEqual(PF.frag_seq(G, f), "A" * 1000)


class HexamerTests(unittest.TestCase):
    def test_counts_and_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            gs = []
            for i, gc in enumerate((0.35, 0.5, 0.65, 0.5)):
                s = _rand(6000, i, gc)
                genes = [("chr", 99, 999, 1), ("chr", 2001, 3000, -1)]
                fa = _write_genome(tmp, f"g{i}", {"chr": s}, genes)
                gs.append((f"g{i}", fa, fa[:-6] + ".gff"))
            cod, bg, g = T.genome_hexamer_counts(gs[0][1], gs[0][2])
            self.assertEqual(int(bg.sum()), 2 * (6000 - 5))
            self.assertEqual(int(cod.sum()), len(range(99, 999 - 8, 3)) + len(range(6000 - 3000, 6000 - 2001 - 8, 3)))
            self.assertAlmostEqual(g, 0.35, delta=0.03)
            ht, info = T.build_hexamer_table(gs, workers=1)
            self.assertEqual(ht.q.shape, (len(T.HEX_GRID), 4096))
            self.assertLess(info["quantization_max_abs_err"], 3e-8)
            self.assertEqual(info["genomes"], ["g0", "g1", "g2", "g3"])
            p = os.path.join(tmp, "h.bin")
            ht.save(p)
            self.assertTrue(np.array_equal(A.HexTable.load(p).q, ht.q))

    def test_non_ascii_byte_does_not_shift_positions(self):
        """A non-ASCII byte is one invalid base, as on the inference path (core.hex_track): the counts equal those
        with an N there, so later codons keep their positions."""
        with tempfile.TemporaryDirectory() as tmp:
            s = _rand(6000, 3, 0.5)
            genes = [("chr", 99, 999, 1), ("chr", 2001, 3000, -1), ("chr", 3501, 5001, 1)]
            with_n = s[:1500] + "N" + s[1501:]
            fa_n = _write_genome(tmp, "n", {"chr": with_n}, genes)
            fa_x = _write_genome(tmp, "x", {"chr": with_n.replace("N", "\u00e9")}, genes)
            cod_n, bg_n, _ = T.genome_hexamer_counts(fa_n, fa_n[:-6] + ".gff")
            cod_x, bg_x, _ = T.genome_hexamer_counts(fa_x, fa_x[:-6] + ".gff")
            np.testing.assert_array_equal(bg_x, bg_n)
            np.testing.assert_array_equal(cod_x, cod_n)


class LabelFoldTests(unittest.TestCase):
    def test_labels(self):
        gc = S.gene_classes([(-200, 300, 1), (100, 250, -1), (800, 1300, 1), (-500, 1500, -1)], 1000)
        groups = [(1, 0, 300, 0, 300), (-1, 1, 900, 100, 999), (1, 2, 500, 2, 500)]
        self.assertEqual(T.labels5(groups, gc).tolist(), [1, 2, 0])
        y3, yf = T.labels3([(800, 999, 1), (803, 999, 1)], [(0, 999, -1), (1, 1000, -1), (0, 999, 1)], gc)
        self.assertEqual(y3.tolist(), [1, 0])
        self.assertEqual(yf.tolist(), [1, 0, 0])  # spanning (-500,1500,-): (999 - 1500) % 3 == 0

    def test_fit_oof_genome_folds(self):
        try:
            import sklearn  # noqa: F401
        except ImportError:  # pragma: no cover
            self.skipTest("sklearn missing")
        from threadpoolctl import threadpool_limits

        rng = np.random.default_rng(0)
        keys = [(1000, i, f"g{i % 8}") for i in range(800)]
        X = rng.normal(size=(800, 3))
        y = (X[:, 0] > 0).astype(int)
        with threadpool_limits(limits=2):  # tiny fits: OpenMP over every core only oversubscribes a busy machine
            oof, m = T.fit_oof(keys, X, y)
        self.assertEqual(oof.shape, (800,))
        self.assertGreater(T.auc(y, oof), 0.9)
        self.assertEqual(m.n_features_in_, 3)

    def test_best_of_first_maximum(self):
        prm, obj = T.best_of([dict(a=1, obj=0.5), dict(a=2, obj=0.7), dict(a=3, obj=0.7)])
        self.assertEqual((prm, obj), (dict(a=2), 0.7))


class CompareTests(unittest.TestCase):
    def test_compare_bundles(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = dict(
                params=dict(tp5=0.4),
                length_edges=[0],
                length_thresholds=[0.5],
                constants={},
                codons={},
                features={},
                hexamer_table_sha256="x",
                models={k: dict(trees=[dict(value=[1.0])]) for k in A.MODEL_KEYS},
                checkpoint="a",
            )
            other = json.loads(json.dumps(base))
            other["checkpoint"] = "b"
            other["models"]["open3"]["trees"][0]["value"] = [2.0]
            pa, pb = os.path.join(tmp, "a.json"), os.path.join(tmp, "b.json")
            with open(pa, "w") as fh:
                json.dump(base, fh)
            with open(pb, "w") as fh:
                json.dump(other, fh)
            c = T.compare_bundles(pa, pb)
            self.assertTrue(c["params"] and c["models.open5"] and c["models.both_open"])
            self.assertFalse(c["models.open3"] or c["identical_file"])

    def test_cli_registered(self):
        from gene_finder.__main__ import COMMANDS

        self.assertEqual(COMMANDS["tune-partial"]["module"], "gene_finder.inference.post_processing.partial_genes.tune")
        ap = T.build_parser()
        a = ap.parse_args(["--ckpt", "m.pt", "--train-dir", "d", "--out-dir", "o", "--alphabetical-last"])
        self.assertTrue(a.alphabetical_last)
        self.assertEqual((a.n_tune, a.hexamer_genomes, a.lock_min_len), (16, 150, 20000))
        self.assertEqual(a.precision, "fp16")  # as inference
        self.assertEqual((a.n_train_genomes, a.training_list), (668, None))  # build-halo-cache --n-genomes


if __name__ == "__main__":
    unittest.main()
