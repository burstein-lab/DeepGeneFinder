"""
Tests for gene_finder.data.taxonomy - header parsing, tax groups, and cache.

Covers:
- parse_fasta_header: brackets, fallback, no-organism, strain
- tax_group_from_lineage: known group, no match, None lineage, case insensitive
- TaxonomyCache: empty load, cache hit, cache miss
"""

import json
import os
import tempfile
import unittest

from gene_finder.data.taxonomy import (
    TaxonomyCache,
    parse_fasta_header,
    tax_group_from_lineage,
)


class TestParseFastaHeader(unittest.TestCase):
    def test_header_with_brackets(self):
        acc, org = parse_fasta_header("NZ_123 complete genome [Escherichia coli]")
        self.assertEqual(acc, "NZ_123")
        self.assertEqual(org, "Escherichia coli")

    def test_header_without_brackets_fallback(self):
        acc, org = parse_fasta_header("NZ_123 Bacillus subtilis genome assembly")
        self.assertEqual(acc, "NZ_123")
        self.assertEqual(org, "Bacillus subtilis")

    def test_header_no_organism(self):
        acc, org = parse_fasta_header("NZ_123")
        self.assertEqual(acc, "NZ_123")
        self.assertIsNone(org)

    def test_header_with_strain_in_brackets(self):
        """Should extract genus+species, not full strain."""
        acc, org = parse_fasta_header("NZ_123 genome [Escherichia coli K-12 MG1655]")
        self.assertEqual(acc, "NZ_123")
        self.assertEqual(org, "Escherichia coli")

    def test_header_sp_in_brackets(self):
        """'sp.' - regex matches 'Pseudomonas sp' (dot excluded from [a-z]+ capture)."""
        acc, org = parse_fasta_header("NZ_123 genome [Pseudomonas sp. PA14]")
        self.assertEqual(acc, "NZ_123")
        self.assertEqual(org, "Pseudomonas sp")

    def test_sp_without_brackets(self):
        """RefSeq headers without brackets: 'Genus sp.' pattern."""
        acc, org = parse_fasta_header("NZ_XXX.1 Acinetobacter sp. 216872 contig_1, wgs")
        self.assertEqual(acc, "NZ_XXX.1")
        self.assertEqual(org, "Acinetobacter sp")

    def test_mag_prefix_stripped(self):
        """MAG (metagenome-assembled genome) prefix should be stripped."""
        acc, org = parse_fasta_header("NZ_XXX.1 MAG Tabrizicola sp. isolate NC_metabat")
        self.assertEqual(acc, "NZ_XXX.1")
        self.assertEqual(org, "Tabrizicola sp")

    def test_genus_species_without_brackets(self):
        """Standard 'Genus species' in description without brackets."""
        acc, org = parse_fasta_header("NZ_XXX.1 Klebsiella pneumoniae strain K12 complete genome")
        self.assertEqual(acc, "NZ_XXX.1")
        self.assertEqual(org, "Klebsiella pneumoniae")

    def test_contig_header(self):
        """Draft assembly contig header - common in RefSeq release."""
        acc, org = parse_fasta_header(
            "NZ_QBKY01000062.1 Staphylococcus aureus strain LBMM3245 NODE_62_length_10837_cov_16, wgs"
        )
        self.assertEqual(acc, "NZ_QBKY01000062.1")
        self.assertEqual(org, "Staphylococcus aureus")

    def test_candidatus(self):
        """A "Candidatus Genus species" name is parsed, not None (None gets no Tax_ID)."""
        _, org = parse_fasta_header("NZ_X.1 Candidatus Gracilibacteria bacterium isolate GN02 contig_1")
        self.assertEqual(org, "Candidatus Gracilibacteria bacterium")
        _, org = parse_fasta_header("NZ_X.1 genome [Candidatus Pelagibacter ubique]")
        self.assertEqual(org, "Candidatus Pelagibacter ubique")

    def test_bracketed_genus(self):
        """A bracketed (misclassified) genus, "[Clostridium] scindens" -> the unbracketed NCBI synonym."""
        _, org = parse_fasta_header("NZ_X.1 [Clostridium] scindens ATCC 35704 chromosome, complete genome")
        self.assertEqual(org, "Clostridium scindens")

    def test_uncultured(self):
        _, org = parse_fasta_header("NZ_X.1 uncultured Candidatus Gracilibacteria bacterium isolate X")
        self.assertEqual(org, "Candidatus Gracilibacteria bacterium")
        _, org = parse_fasta_header("NZ_X.1 uncultured bacterium clone 7")
        self.assertIsNone(org)


class TestTaxGroupFromLineage(unittest.TestCase):
    def test_known_group_found(self):
        lineage = ["Bacteria", "Pseudomonadota", "Gammaproteobacteria", "Enterobacterales"]
        result = tax_group_from_lineage(lineage)
        self.assertEqual(result, "Gammaproteobacteria")

    def test_no_match_returns_default(self):
        lineage = ["Archaea", "Euryarchaeota", "Methanobacteria"]
        result = tax_group_from_lineage(lineage)
        self.assertEqual(result, "Other")

    def test_none_lineage_returns_default(self):
        result = tax_group_from_lineage(None)
        self.assertEqual(result, "Other")

    def test_empty_lineage_returns_default(self):
        result = tax_group_from_lineage([])
        self.assertEqual(result, "Other")

    def test_case_insensitive(self):
        lineage = ["bacteria", "pseudomonadota", "gammaproteobacteria"]
        result = tax_group_from_lineage(lineage)
        self.assertEqual(result, "Gammaproteobacteria")


class TestTaxonomyCache(unittest.TestCase):
    def test_load_empty_cache(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "nonexistent.json")
            cache = TaxonomyCache(path)
            self.assertEqual(cache.data, {})

    def test_cache_hit(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "cache.json")
            data = {
                "Escherichia coli": {
                    "tax_id": "562",
                    "tax_lineage": ["Bacteria", "Gammaproteobacteria"],
                    "tax_group": "Gammaproteobacteria",
                    "translation_table": 11,
                }
            }
            with open(path, "w") as f:
                json.dump(data, f)

            cache = TaxonomyCache(path)
            tid, lineage, group, gc = cache.get_taxonomy("Escherichia coli", use_ncbi=False)
            self.assertEqual(tid, "562")
            self.assertEqual(group, "Gammaproteobacteria")
            self.assertEqual(gc, 11)

    def test_cache_miss_no_ncbi(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "cache.json")
            cache = TaxonomyCache(path)
            tid, lineage, group, gc = cache.get_taxonomy("Unknown organism", use_ncbi=False)
            self.assertIsNone(tid)
            self.assertIsNone(lineage)
            self.assertEqual(group, "Unknown")
            self.assertIsNone(gc)

    def test_empty_organism_returns_unknown(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "cache.json")
            cache = TaxonomyCache(path)
            tid, lineage, group, gc = cache.get_taxonomy("", use_ncbi=False)
            self.assertIsNone(tid)
            self.assertEqual(group, "Unknown")
            self.assertIsNone(gc)

    def test_save_and_reload(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "cache.json")
            cache = TaxonomyCache(path)
            cache.data["Test organism"] = {
                "tax_id": "1",
                "tax_lineage": ["Bacteria"],
                "tax_group": "Other",
                "translation_table": 11,
            }
            cache.save()

            cache2 = TaxonomyCache(path)
            self.assertIn("Test organism", cache2.data)
            self.assertEqual(cache2.data["Test organism"]["translation_table"], 11)


if __name__ == "__main__":
    unittest.main(verbosity=2)
