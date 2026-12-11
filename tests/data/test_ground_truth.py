"""Tests for gene_finder.data.ground_truth module."""

import os
import tempfile
import unittest

from gene_finder.data.ground_truth import (
    auto_detect_gt_format,
    discover_ground_truth_folder,
    gff_for,
    gff_or_warn,
    load_ground_truth_by_seqid,
    load_ground_truth_gff,
    load_ground_truth_ncbi,
    read_gff_genes,
)


class TestLoadGroundTruthNCBI(unittest.TestCase):
    """Tests for NCBI tab-separated ground truth loading."""

    def test_basic_loading(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("Left-End-Position\tRight-End-Position\tStrand\n")
            f.write("100\t400\t+\n")
            f.write("500\t800\t-\n")
            path = f.name
        try:
            genes = load_ground_truth_ncbi(path)
            # 1-indexed to 0-indexed: (100-1, 400) = (99, 400), (500-1, 800) = (499, 800)
            self.assertIn((99, 400, 1), genes)
            self.assertIn((499, 800, -1), genes)
            self.assertEqual(len(genes), 2)
        finally:
            os.unlink(path)

    def test_column_order_does_not_matter(self):
        """The "Left-End-Position" column also contains "end"; with Right before Left it must not become the stop column."""
        for header, row in (
            ("Right-End-Position\tLeft-End-Position\tStrand\n", "400\t100\t+\n"),
            ("Strand\tLeft-End-Position\tRight-End-Position\n", "+\t100\t400\n"),
            ("Gene-Name\tStart\tEnd\tDirection\n", "x\t100\t400\t+\n"),
        ):
            with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
                f.write(header)
                f.write(row)
                path = f.name
            try:
                self.assertEqual(load_ground_truth_ncbi(path), {(99, 400, 1)}, header)
            finally:
                os.unlink(path)

    def test_no_strand_column_defaults_unknown(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("Left-End-Position\tRight-End-Position\n")
            f.write("100\t400\n")
            path = f.name
        try:
            genes = load_ground_truth_ncbi(path)
            # No strand column -> strand=0 (unknown)
            self.assertIn((99, 400, 0), genes)
        finally:
            os.unlink(path)

    def test_missing_columns_raises(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("Name\tDescription\n")
            f.write("gene1\tfoo\n")
            path = f.name
        try:
            with self.assertRaises(ValueError):
                load_ground_truth_ncbi(path)
        finally:
            os.unlink(path)

    def test_skips_na_values(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("Start\tEnd\n")
            f.write("100\t400\n")
            f.write("\t\n")
            path = f.name
        try:
            genes = load_ground_truth_ncbi(path)
            self.assertEqual(len(genes), 1)
        finally:
            os.unlink(path)


class TestLoadGroundTruthGFF(unittest.TestCase):
    """Tests for GFF/GFF3 ground truth loading."""

    def _make_gff(self, lines):
        f = tempfile.NamedTemporaryFile(mode="w", suffix=".gff", delete=False)
        f.write("\n".join(lines) + "\n")
        f.close()
        return f.name

    def test_basic_loading(self):
        path = self._make_gff(
            [
                "##gff-version 3",
                "seq1\tEcoCyc\tCDS\t100\t400\t.\t+\t0\tID=gene1",
                "seq1\tEcoCyc\tCDS\t500\t800\t.\t-\t0\tID=gene2",
            ]
        )
        try:
            genes = load_ground_truth_gff(path)
            self.assertIn((99, 400, 1), genes)  # forward
            self.assertIn((499, 800, -1), genes)  # reverse
            self.assertEqual(len(genes), 2)
        finally:
            os.unlink(path)

    def test_skips_non_cds_features(self):
        path = self._make_gff(
            [
                "seq1\tEcoCyc\tregion\t1\t5000\t.\t+\t.\tID=reg1",
                "seq1\tEcoCyc\tCDS\t100\t400\t.\t+\t0\tID=gene1",
            ]
        )
        try:
            genes = load_ground_truth_gff(path)
            self.assertEqual(len(genes), 1)
        finally:
            os.unlink(path)

    def test_skips_comments(self):
        path = self._make_gff(
            [
                "# This is a comment",
                "##gff-version 3",
                "seq1\tEcoCyc\tCDS\t100\t400\t.\t+\t.\tID=gene1",
            ]
        )
        try:
            genes = load_ground_truth_gff(path)
            self.assertEqual(len(genes), 1)
        finally:
            os.unlink(path)


class TestReadGffGenes(unittest.TestCase):
    def test_cds_by_contig(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "g.gff")
            with open(p, "w") as fh:
                fh.write("#x\nc1\tRefSeq\tCDS\t101\t400\t.\t+\t0\tID=a\nc1\tRefSeq\tgene\t101\t400\t.\t+\t.\tID=b\n")
            self.assertEqual(read_gff_genes(p), {"c1": {(100, 400, 1)}})


class TestAutoDetectGTFormat(unittest.TestCase):
    """Tests for ground truth format auto-detection."""

    def test_detects_gff(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".gff", delete=False) as f:
            f.write("##gff-version 3\n")
            f.write("seq1\tEcoCyc\tCDS\t100\t400\t.\t+\t0\tID=gene1\n")
            path = f.name
        try:
            self.assertEqual(auto_detect_gt_format(path), "gff")
        finally:
            os.unlink(path)

    def test_detects_ncbi(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("Left-End-Position\tRight-End-Position\tStrand\n")
            f.write("100\t400\t+\n")
            path = f.name
        try:
            self.assertEqual(auto_detect_gt_format(path), "ncbi")
        finally:
            os.unlink(path)

    def test_empty_file_raises(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            path = f.name
        try:
            with self.assertRaises(ValueError):
                auto_detect_gt_format(path)
        finally:
            os.unlink(path)

    def test_unrecognized_format_raises(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("foo\tbar\n")
            f.write("1\t2\n")
            path = f.name
        try:
            with self.assertRaises(ValueError):
                auto_detect_gt_format(path)
        finally:
            os.unlink(path)


class TestDiscoverGroundTruthFolder(unittest.TestCase):
    """Tests for folder-based FASTA + annotation discovery."""

    def test_matches_fasta_and_gff(self):
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "ecoli.fasta"), "w").close()
            open(os.path.join(d, "ecoli.gff"), "w").close()
            open(os.path.join(d, "salmonella.fasta"), "w").close()
            # No matching annotation for salmonella

            result = discover_ground_truth_folder(d)
            self.assertIn("ecoli", result)
            self.assertNotIn("salmonella", result)
            self.assertTrue(result["ecoli"].endswith("ecoli.gff"))

    def test_matches_multiple_extensions(self):
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "genome.fna"), "w").close()
            open(os.path.join(d, "genome.txt"), "w").close()

            result = discover_ground_truth_folder(d)
            self.assertIn("genome", result)

    def test_no_matches_raises(self):
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "only_fasta.fasta"), "w").close()
            with self.assertRaises(ValueError):
                discover_ground_truth_folder(d)

    def test_missing_folder_raises(self):
        with self.assertRaises(FileNotFoundError):
            discover_ground_truth_folder("/nonexistent/path/xyz123")


class TestGffPathsAndGzip(unittest.TestCase):
    """One FASTA -> GFF mapping, gzip auto-detection, opt-in GT filters."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_gff_for_replaces_only_the_file_extension(self):
        self.assertEqual(gff_for("/data/v3.fasta_sets/g.fasta"), "/data/v3.fasta_sets/g.gff")
        for ext in (".fasta", ".fna", ".fa", ".fasta.gz", ".fna.gz"):
            self.assertEqual(gff_for("/d/GCF_1.1" + ext), "/d/GCF_1.1.gff")

    def test_gff_for_prefers_plain_then_gz(self):
        fa = os.path.join(self.d, "g.fasta")
        self.assertEqual(gff_for(fa), os.path.join(self.d, "g.gff"))  # neither exists
        open(os.path.join(self.d, "g.gff.gz"), "wb").close()
        self.assertEqual(gff_for(fa), os.path.join(self.d, "g.gff.gz"))
        open(os.path.join(self.d, "g.gff"), "w").close()
        self.assertEqual(gff_for(fa), os.path.join(self.d, "g.gff"))

    def test_gff_or_warn_logs_the_skip(self):
        with self.assertLogs("gene_finder.data.ground_truth", level="WARNING") as cm:
            self.assertIsNone(gff_or_warn(os.path.join(self.d, "missing.fasta")))
        self.assertIn("missing.fasta", cm.output[0])

    def test_auto_detect_reads_gzip(self):
        import gzip

        p = os.path.join(self.d, "x.gff.gz")
        with gzip.open(p, "wt") as f:
            f.write("##gff-version 3\nc1\tRefSeq\tCDS\t10\t99\t.\t+\t0\tID=a\n")
        self.assertEqual(auto_detect_gt_format(p), "gff")
        self.assertEqual(load_ground_truth_by_seqid(p), {"c1": {(9, 99, 1)}})

    def test_discover_folder_accepts_gz(self):
        import gzip

        with gzip.open(os.path.join(self.d, "g.fna.gz"), "wt") as f:
            f.write(">c\nACGT\n")
        with gzip.open(os.path.join(self.d, "g.gff.gz"), "wt") as f:
            f.write("c\tR\tCDS\t1\t3\t.\t+\t0\tID=a\n")
        self.assertEqual(discover_ground_truth_folder(self.d), {"g": os.path.join(self.d, "g.gff.gz")})

    def test_pseudo_and_segment_options_default_off(self):
        p = os.path.join(self.d, "x.gff")
        with open(p, "w") as f:
            f.write("c\tR\tCDS\t1\t90\t.\t+\t0\tID=cds-a\n")
            f.write("c\tR\tCDS\t200\t290\t.\t+\t0\tID=cds-p;pseudo=true\n")
            f.write("c\tR\tCDS\t400\t480\t.\t-\t0\tID=cds-s\n")
            f.write("c\tR\tCDS\t480\t600\t.\t-\t0\tID=cds-s\n")
        default = read_gff_genes(p)["c"]
        self.assertEqual(default, {(0, 90, 1), (199, 290, 1), (399, 480, -1), (479, 600, -1)})
        self.assertEqual(read_gff_genes(p, exclude_pseudo=True)["c"], default - {(199, 290, 1)})
        self.assertEqual(read_gff_genes(p, merge_segments=True)["c"], {(0, 90, 1), (199, 290, 1), (399, 600, -1)})


if __name__ == "__main__":
    unittest.main()
