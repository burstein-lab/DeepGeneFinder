"""``predict`` on input without any gene call still writes every requested output file (header only), as
``dgf_infer`` writes its output for any input, so a workflow that expects the files does not fail on an empty bin."""

import os
import tempfile
import unittest
from pathlib import Path

from gene_finder.inference import run
from gene_finder.inference.parquet_schema import have_pyarrow

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CKPT = REPO / "models" / "genemodel" / "lean_cl1_edge.pt"
# parquet only with the optional [parquet] extra (pyarrow); every other format always
FORMATS = (("parquet",) if have_pyarrow() else ()) + ("csv", "tsv", "gff3", "bed", "faa", "ffn")


@unittest.skipUnless(DEFAULT_CKPT.exists(), f"default model missing: {DEFAULT_CKPT}")
class TestPredictNoCalls(unittest.TestCase):
    def _predict(self, fasta_text, *extra):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        fasta = os.path.join(tmp.name, "in.fa")
        with open(fasta, "w") as f:
            f.write(fasta_text)
        out = os.path.join(tmp.name, "out")
        argv = [
            fasta,
            "--ckpt",
            str(DEFAULT_CKPT),
            "--device",
            "cpu",
            "-o",
            out,
            "--out-format",
            ",".join(FORMATS),
            "--report",
        ]
        run.main(argv + list(extra))
        return Path(out)

    def _check(self, out, partial=False):
        for fmt in FORMATS:
            self.assertTrue((out / f"predictions.{fmt}").is_file(), fmt)
        self.assertTrue((out / "report.html").is_file())
        if "parquet" in FORMATS:
            import pyarrow.parquet as pq

            table = pq.read_table(out / "predictions.parquet")
            self.assertEqual(table.num_rows, 0)
            self.assertEqual("partial" in table.column_names, partial)
        header = (out / "predictions.tsv").read_text().splitlines()
        self.assertEqual(len(header), 1)
        self.assertEqual("partial" in header[0].split("\t"), partial)
        self.assertTrue((out / "predictions.gff3").read_text().startswith("##gff-version 3"))
        for fmt in ("bed", "faa", "ffn"):
            self.assertEqual((out / f"predictions.{fmt}").read_text(), "", fmt)

    def test_records_without_orfs(self):
        self._check(self._predict(">c1\nACGTACGTAC\n>c2\nNNNNNNNNNN\n"))

    def test_empty_fasta(self):
        self._check(self._predict(""))

    def test_partial_genes_columns(self):
        self._check(self._predict(">c1\nACGTACGTAC\n", "--partial-genes"), partial=True)


if __name__ == "__main__":
    unittest.main()
