"""``predict --per-genome``: each input's folder holds exactly the files a run on that input alone writes."""

import gzip
import os
import tempfile
import unittest
from pathlib import Path

from gene_finder.inference import run

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CKPT = REPO / "models" / "genemodel" / "lean_cl1_edge.pt"
CONTIGS = REPO / "tests" / "inference" / "data" / "partial_genes" / "contigs.fa"


def _records(path):
    text = path.read_text()
    return [">" + r for r in text.split(">") if r.strip()]


@unittest.skipUnless(DEFAULT_CKPT.exists() and CONTIGS.exists(), "default model or test contigs missing")
class PerGenomeTest(unittest.TestCase):
    def test_each_folder_equals_a_run_on_that_genome(self):
        records = _records(CONTIGS)
        with tempfile.TemporaryDirectory() as d:
            genomes = Path(d, "genomes")
            genomes.mkdir()
            (genomes / "alpha.fa").write_text("".join(records[:12]))
            with gzip.open(genomes / "beta.fasta.gz", "wt") as f:  # the folder name drops .fasta.gz
                f.write("".join(records[12:]))
            common = ["--device", "cpu", "--out-format", "gff3,tsv", "--faa", "-q"]

            run.main([str(genomes), "-o", os.path.join(d, "all"), "--per-genome", *common])
            for name, fasta in (("alpha", "alpha.fa"), ("beta", "beta.fasta.gz")):
                alone = os.path.join(d, "alone_" + name)
                run.main([str(genomes / fasta), "-o", alone, *common])
                with self.subTest(genome=name):
                    folder = Path(d, "all", name)
                    expected = sorted(os.listdir(alone))
                    self.assertEqual(sorted(os.listdir(folder)), expected)
                    self.assertIn("predictions.gff3", expected)
                    self.assertIn("inference_config.json", expected)
                    for f in expected:
                        self.assertEqual((folder / f).read_bytes(), Path(alone, f).read_bytes(), f)
            self.assertEqual(sorted(os.listdir(os.path.join(d, "all"))), ["alpha", "beta"])  # nothing pooled


class PerGenomeDirsTest(unittest.TestCase):
    def test_names(self):
        self.assertEqual(run.per_genome_dirs(["x/a.fa", "x/b.fasta.gz", "x/c.d.fna"]), ["a", "b", "c.d"])

    def test_two_inputs_one_folder(self):
        with self.assertRaises(SystemExit) as cm:
            run.per_genome_dirs(["x/a.fa", "x/a.fna"])
        self.assertIn("a.fa and a.fna would both write to a/", str(cm.exception.code))


if __name__ == "__main__":
    unittest.main()
