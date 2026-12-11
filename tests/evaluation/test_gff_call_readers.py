"""One GFF call reader (``ground_truth.read_gff_cds`` / ``iter_gff_cds``) behind every consumer.

On DGF's own GFF3 (Python ``write_gff3`` and the C++ golden ``cpp.gff3``, partial genes on) the shared reader
gives exactly what each consumer's straightforward reference reader (below) gives; on a third-party gene + CDS GFF
only the CDS lines count.
"""

import gzip
import os
import re
import shutil
import tempfile
import unittest

from gene_finder.data.ground_truth import read_gff_cds
from gene_finder.evaluation import fragment_scoring as S
from gene_finder.evaluation.regression.checks import _gff_calls
from gene_finder.inference.cpp_manifest import read_cds_calls
from gene_finder.inference.output_writers import write_gff3

GOLDEN_CPP = os.path.join(os.path.dirname(__file__), "..", "inference", "data", "partial_genes", "cpp.gff3")


# ----------------------------------------------------------------- reference readers the shared ones must match
def _ref_read_cds_calls(gff, keep=None):
    calls = set()
    with open(gff) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if line.startswith("#") or len(p) < 7 or p[2] != "CDS" or (keep is not None and p[0] not in keep):
                continue
            calls.add((p[0], int(p[3]) - 1, int(p[4]), -1 if p[6] == "-" else 1))
    return calls


def _ref_gff_calls(path):
    out = {}
    with gzip.open(path, "rt") if str(path).endswith(".gz") else open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 9 or p[2] != "CDS":
                continue
            m = re.search(r"partial=(\d\d)", p[8])
            out[(p[0], int(p[3]), int(p[4]), p[6], m.group(1) if m else "00")] = p[5]
    return out


def _ref_read_calls_gff(path):
    out = {}
    with gzip.open(path, "rt") if str(path).endswith(".gz") else open(path) as fh:
        for line in fh:
            if line[0] == "#" or not line.strip():
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 9 or f[2] not in ("CDS", "gene"):
                continue
            st = -1 if f[6] == "-" else 1
            attrs = dict(kv.split("=", 1) for kv in f[8].split(";") if "=" in kv)
            out.setdefault(f[0], []).append(
                (int(f[3]) - 1, int(f[4]), st, S.kind_from_partial(st, attrs.get("partial")))
            )
    return out


class TestSharedReaderOnDgfOutput(unittest.TestCase):
    def setUp(self):
        from tests.inference.test_partial_writers import _golden_df

        self.tmp = tempfile.TemporaryDirectory()
        self.py_gff = os.path.join(self.tmp.name, "py.gff3")
        write_gff3(_golden_df(), self.py_gff)
        self.cpp_gff = os.path.join(self.tmp.name, "cpp.gff3")
        shutil.copy(GOLDEN_CPP, self.cpp_gff)

    def tearDown(self):
        self.tmp.cleanup()

    def test_matches_reference_readers(self):
        for gff in (self.py_gff, self.cpp_gff):
            with self.subTest(gff=os.path.basename(gff)):
                self.assertIn("partial=", open(gff).read())  # partial calls are exercised
                self.assertEqual(read_cds_calls(gff), _ref_read_cds_calls(gff))
                keep = {next(iter(_ref_read_cds_calls(gff)))[0]}
                self.assertEqual(read_cds_calls(gff, keep), _ref_read_cds_calls(gff, keep))
                self.assertEqual(_gff_calls(gff), _ref_gff_calls(gff))
                self.assertEqual(S.read_calls(gff), _ref_read_calls_gff(gff))

    def test_gzip(self):
        gz = self.py_gff + ".gz"
        with open(self.py_gff, "rb") as src, gzip.open(gz, "wb") as dst:
            dst.write(src.read())
        self.assertEqual(read_cds_calls(gz), _ref_read_cds_calls(self.py_gff))
        self.assertEqual(_gff_calls(gz), _ref_gff_calls(self.py_gff))
        self.assertEqual(S.read_calls(gz), _ref_read_calls_gff(self.py_gff))


class TestThirdPartyGeneAndCds(unittest.TestCase):
    def test_gene_lines_are_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            gff = os.path.join(tmp, "ncbi.gff")
            with open(gff, "w") as fh:
                fh.write("##gff-version 3\n")
                fh.write("c1\tRefSeq\tgene\t1\t300\t.\t+\t.\tID=gene-a\n")
                fh.write("c1\tRefSeq\tCDS\t1\t300\t.\t+\t0\tID=cds-a;Parent=gene-a;partial=10\n")
            # only the CDS line counts: a gene line read too would survive _dedup_calls as a "complete" duplicate
            self.assertEqual(S.read_calls(gff), {"c1": [(0, 300, 1, "p5")]})
            self.assertEqual(read_gff_cds(gff, with_partial=True), [("c1", 0, 300, 1, "10")])
            self.assertEqual(read_gff_cds(gff), [("c1", 0, 300, 1)])


if __name__ == "__main__":
    unittest.main()
