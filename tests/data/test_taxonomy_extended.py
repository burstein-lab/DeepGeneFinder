"""
Extended tests for gene_finder.data.taxonomy module.

Covers functions NOT already tested in tests/data/test_taxonomy.py:
- TaxonomyCache.__init__ with corrupted JSON
- TaxonomyCache.save with IOError
- TaxonomyCache.get_taxonomy with use_ncbi=True (mocked NCBI)
- get_taxid: mocked Entrez.esearch success, empty result, error
- get_taxonomic_lineage: mocked Entrez.efetch success, retry, max retries
- parse_fasta_header: additional edge cases
- process_fasta_files: mocked Bio.SeqIO iteration
- tax_group_from_lineage: custom groups, multiple matches (priority)
"""

import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from gene_finder.data.taxonomy import (
    TaxonomyCache,
    _taxid_cache,
    _taxonomy_record_cache,
    get_taxid,
    get_taxonomic_lineage,
    get_translation_table,
    parse_fasta_header,
    process_fasta_files,
    tax_group_from_lineage,
)

# ---------------------------------------------------------------------------
# TaxonomyCache - extended
# ---------------------------------------------------------------------------

_LOG = "gene_finder.data.taxonomy"


class TestTaxonomyCacheExtended(unittest.TestCase):
    def test_corrupted_json_starts_empty(self):
        """If the cache file contains invalid JSON, start with empty dict."""
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "bad.json")
            with open(path, "w") as f:
                f.write("{not valid json!!!")
            cache = TaxonomyCache(path)
            self.assertEqual(cache.data, {})

    def test_save_writes_valid_json(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "cache.json")
            cache = TaxonomyCache(path)
            cache.data["org1"] = {"tax_id": "1", "tax_lineage": ["A"], "tax_group": "Other", "translation_table": 11}
            cache.data["org2"] = {"tax_id": "2", "tax_lineage": ["B"], "tax_group": "Other", "translation_table": 11}
            cache.save()

            with open(path, "r") as f:
                loaded = json.load(f)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded["org1"]["tax_id"], "1")

    def test_save_ioerror_does_not_raise(self):
        """save() logs error but does not raise on IOError."""
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "cache.json")
            cache = TaxonomyCache(path)
            cache.data["x"] = {"tax_id": "1"}

            with patch("builtins.open", side_effect=IOError("disk full")):
                with self.assertLogs(_LOG, level="ERROR") as cm:
                    cache.save()  # logs, does not raise
            self.assertIn("disk full", "\n".join(cm.output))
            self.assertFalse(os.path.exists(path))
            self.assertFalse(os.path.exists(path + ".tmp"))

    @patch("gene_finder.data.taxonomy.get_translation_table", return_value=11)
    @patch("gene_finder.data.taxonomy.get_taxid", return_value="562")
    @patch(
        "gene_finder.data.taxonomy.get_taxonomic_lineage",
        return_value=["Bacteria", "Gammaproteobacteria"],
    )
    def test_get_taxonomy_use_ncbi_true(self, mock_lineage, mock_taxid, mock_tt):
        """When use_ncbi=True and organism not in cache, queries NCBI and caches."""
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "cache.json")
            cache = TaxonomyCache(path)

            tid, lineage, group, tt = cache.get_taxonomy("Escherichia coli", use_ncbi=True)

            self.assertEqual(tid, "562")
            self.assertEqual(lineage, ["Bacteria", "Gammaproteobacteria"])
            self.assertEqual(group, "Gammaproteobacteria")
            self.assertEqual(tt, 11)
            # Should now be cached
            self.assertIn("Escherichia coli", cache.data)
            mock_taxid.assert_called_once_with("Escherichia coli")

    def test_get_taxonomy_missing_group_defaults_to_other(self):
        """If tax_group is missing from cached entry, default to 'Other'."""
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "cache.json")
            data = {"org": {"tax_id": "1", "tax_lineage": ["X"], "translation_table": 11}}  # no tax_group
            with open(path, "w") as f:
                json.dump(data, f)

            cache = TaxonomyCache(path)
            tid, lineage, group, tt = cache.get_taxonomy("org")
            self.assertEqual(group, "Other")
            self.assertEqual(tt, 11)

    def test_get_taxonomy_none_organism(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "c.json")
            cache = TaxonomyCache(path)
            tid, lineage, group, tt = cache.get_taxonomy(None)
            self.assertIsNone(tid)
            self.assertEqual(group, "Unknown")
            self.assertIsNone(tt)


# ---------------------------------------------------------------------------
# get_taxid (mocked Entrez)
# ---------------------------------------------------------------------------


class TestGetTaxid(unittest.TestCase):
    def setUp(self):
        # Clear the taxid cache between tests
        _taxid_cache.clear()

    @patch("gene_finder.data.taxonomy.Entrez.read")
    @patch("gene_finder.data.taxonomy.Entrez.esearch")
    def test_returns_taxid(self, mock_esearch, mock_read):
        mock_handle = MagicMock()
        mock_esearch.return_value = mock_handle
        mock_read.return_value = {"IdList": ["562"]}

        result = get_taxid("Escherichia coli")
        self.assertEqual(result, "562")
        mock_handle.close.assert_called_once()

    @patch("gene_finder.data.taxonomy.Entrez.read")
    @patch("gene_finder.data.taxonomy.Entrez.esearch")
    def test_empty_id_list_returns_none(self, mock_esearch, mock_read):
        _taxid_cache.clear()
        mock_handle = MagicMock()
        mock_esearch.return_value = mock_handle
        mock_read.return_value = {"IdList": []}

        result = get_taxid("Nonexistent organism xyz")
        self.assertIsNone(result)

    @patch("gene_finder.data.taxonomy.Entrez.esearch", side_effect=Exception("Network error"))
    def test_error_returns_none(self, mock_esearch):
        _taxid_cache.clear()
        result = get_taxid("Error organism")
        self.assertIsNone(result)

    def test_empty_name_returns_none(self):
        _taxid_cache.clear()
        result = get_taxid("")
        self.assertIsNone(result)

    def test_none_name_returns_none(self):
        _taxid_cache.clear()
        # None is falsy, so should return None
        result = get_taxid(None)
        self.assertIsNone(result)


# ---------------------------------------------------------------------------
# get_taxonomic_lineage (mocked Entrez)
# ---------------------------------------------------------------------------


class TestGetTaxonomicLineage(unittest.TestCase):
    def setUp(self):
        _taxonomy_record_cache.clear()

    @patch("gene_finder.data.taxonomy.Entrez.read")
    @patch("gene_finder.data.taxonomy.Entrez.efetch")
    def test_returns_lineage_list(self, mock_efetch, mock_read):
        mock_handle = MagicMock()
        mock_efetch.return_value = mock_handle
        mock_read.return_value = [{"Lineage": "Bacteria; Gammaproteobacteria; Enterobacterales"}]

        result = get_taxonomic_lineage("562")
        self.assertEqual(result, ["Bacteria", "Gammaproteobacteria", "Enterobacterales"])
        mock_handle.close.assert_called_once()

    @patch("gene_finder.data.taxonomy.Entrez.read")
    @patch("gene_finder.data.taxonomy.Entrez.efetch")
    def test_empty_records_returns_none(self, mock_efetch, mock_read):
        _taxonomy_record_cache.clear()
        mock_handle = MagicMock()
        mock_efetch.return_value = mock_handle
        mock_read.return_value = []

        result = get_taxonomic_lineage("99999")
        self.assertIsNone(result)

    def test_none_taxid_returns_none(self):
        _taxonomy_record_cache.clear()
        result = get_taxonomic_lineage(None)
        self.assertIsNone(result)

    def test_empty_taxid_returns_none(self):
        _taxonomy_record_cache.clear()
        result = get_taxonomic_lineage("")
        self.assertIsNone(result)

    @patch("gene_finder.data.taxonomy.time.sleep")
    @patch("gene_finder.data.taxonomy.Entrez.efetch", side_effect=Exception("timeout"))
    def test_retries_and_returns_none(self, mock_efetch, mock_sleep):
        """After max_retries, returns None."""
        _taxonomy_record_cache.clear()
        result = get_taxonomic_lineage("562", max_retries=3, delay=0)
        self.assertIsNone(result)
        self.assertEqual(mock_efetch.call_count, 3)

    @patch("gene_finder.data.taxonomy.time.sleep")
    @patch("gene_finder.data.taxonomy.Entrez.read")
    @patch("gene_finder.data.taxonomy.Entrez.efetch")
    def test_succeeds_after_retry(self, mock_efetch, mock_read, mock_sleep):
        """Succeeds on second attempt after first failure."""
        _taxonomy_record_cache.clear()
        mock_handle = MagicMock()

        # First call raises, second succeeds
        mock_efetch.side_effect = [Exception("transient"), mock_handle]
        mock_read.return_value = [{"Lineage": "Bacteria; Firmicutes"}]

        result = get_taxonomic_lineage("1423", max_retries=3, delay=0)
        self.assertEqual(result, ["Bacteria", "Firmicutes"])
        self.assertEqual(mock_efetch.call_count, 2)


# ---------------------------------------------------------------------------
# get_translation_table (mocked Entrez)
# ---------------------------------------------------------------------------


class TestGetTranslationTable(unittest.TestCase):
    def setUp(self):
        _taxonomy_record_cache.clear()

    @patch("gene_finder.data.taxonomy.Entrez.read")
    @patch("gene_finder.data.taxonomy.Entrez.efetch")
    def test_returns_translation_table(self, mock_efetch, mock_read):
        mock_efetch.return_value = MagicMock()
        mock_read.return_value = [{"Lineage": "Bacteria", "GeneticCode": {"GCId": "11"}}]

        result = get_translation_table("562")
        self.assertEqual(result, 11)

    @patch("gene_finder.data.taxonomy.Entrez.read")
    @patch("gene_finder.data.taxonomy.Entrez.efetch")
    def test_rejects_unknown_table_id(self, mock_efetch, mock_read):
        """An unknown table id should be rejected via CodonTable validation."""
        mock_efetch.return_value = MagicMock()
        mock_read.return_value = [{"Lineage": "Bacteria", "GeneticCode": {"GCId": "999"}}]

        result = get_translation_table("562")
        self.assertIsNone(result)

    @patch("gene_finder.data.taxonomy.Entrez.read")
    @patch("gene_finder.data.taxonomy.Entrez.efetch")
    def test_missing_genetic_code_field(self, mock_efetch, mock_read):
        """NCBI record without a GeneticCode field yields None."""
        mock_efetch.return_value = MagicMock()
        mock_read.return_value = [{"Lineage": "Bacteria"}]

        result = get_translation_table("562")
        self.assertIsNone(result)

    @patch("gene_finder.data.taxonomy.Entrez.read")
    @patch("gene_finder.data.taxonomy.Entrez.efetch")
    def test_missing_gcid_key(self, mock_efetch, mock_read):
        mock_efetch.return_value = MagicMock()
        mock_read.return_value = [{"Lineage": "Bacteria", "GeneticCode": {}}]

        result = get_translation_table("562")
        self.assertIsNone(result)

    @patch("gene_finder.data.taxonomy.Entrez.read")
    @patch("gene_finder.data.taxonomy.Entrez.efetch")
    def test_non_numeric_gcid(self, mock_efetch, mock_read):
        mock_efetch.return_value = MagicMock()
        mock_read.return_value = [{"Lineage": "Bacteria", "GeneticCode": {"GCId": "abc"}}]

        result = get_translation_table("562")
        self.assertIsNone(result)

    def test_none_taxid_returns_none(self):
        self.assertIsNone(get_translation_table(None))

    def test_empty_taxid_returns_none(self):
        self.assertIsNone(get_translation_table(""))

    @patch("gene_finder.data.taxonomy.time.sleep")
    @patch("gene_finder.data.taxonomy.Entrez.efetch", side_effect=Exception("timeout"))
    def test_retries_and_returns_none(self, mock_efetch, mock_sleep):
        result = get_translation_table("562", max_retries=3, delay=0)
        self.assertIsNone(result)
        self.assertEqual(mock_efetch.call_count, 3)

    @patch("gene_finder.data.taxonomy.Entrez.read")
    @patch("gene_finder.data.taxonomy.Entrez.efetch")
    def test_shares_record_cache_with_lineage(self, mock_efetch, mock_read):
        """One efetch should serve both lineage and translation-table lookups."""
        mock_efetch.return_value = MagicMock()
        mock_read.return_value = [{"Lineage": "Bacteria; Gammaproteobacteria", "GeneticCode": {"GCId": "11"}}]

        lineage = get_taxonomic_lineage("562")
        tt = get_translation_table("562")

        self.assertEqual(lineage, ["Bacteria", "Gammaproteobacteria"])
        self.assertEqual(tt, 11)
        # Only one network fetch despite two public calls
        self.assertEqual(mock_efetch.call_count, 1)


# ---------------------------------------------------------------------------
# parse_fasta_header - additional edge cases
# ---------------------------------------------------------------------------


class TestParseFastaHeaderExtended(unittest.TestCase):
    def test_multiple_brackets(self):
        """Should extract from the first bracket pair."""
        acc, org = parse_fasta_header("NC_001 genome [Salmonella enterica] [chromosome]")
        self.assertEqual(acc, "NC_001")
        self.assertEqual(org, "Salmonella enterica")

    def test_no_description(self):
        acc, org = parse_fasta_header("NC_001")
        self.assertEqual(acc, "NC_001")
        self.assertIsNone(org)

    def test_empty_string(self):
        acc, org = parse_fasta_header("")
        self.assertEqual(acc, "")
        self.assertIsNone(org)

    def test_bracket_with_no_genus_species(self):
        """Brackets containing non-genus-species text."""
        acc, org = parse_fasta_header("NC_001 genome [assembly=GCA_000001]")
        self.assertEqual(acc, "NC_001")
        # No Genus species match in brackets, fallback also won't match
        self.assertIsNone(org)

    def test_genus_species_fallback_no_brackets(self):
        """Without brackets, genus+species fallback should work."""
        acc, org = parse_fasta_header("ACC Mycobacterium tuberculosis H37Rv")
        self.assertEqual(acc, "ACC")
        self.assertEqual(org, "Mycobacterium tuberculosis")

    def test_lowercase_first_word_no_match(self):
        """Genus must start with uppercase for regex to match."""
        acc, org = parse_fasta_header("ACC lowercase word")
        self.assertEqual(acc, "ACC")
        self.assertIsNone(org)

    def test_single_word_description(self):
        """One-word description cannot form Genus species."""
        acc, org = parse_fasta_header("ACC Genome")
        self.assertEqual(acc, "ACC")
        self.assertIsNone(org)

    def test_complex_real_header(self):
        header = "NZ_CP012345.1 Klebsiella pneumoniae strain ATCC 13883 chromosome, complete genome"
        acc, org = parse_fasta_header(header)
        self.assertEqual(acc, "NZ_CP012345.1")
        self.assertEqual(org, "Klebsiella pneumoniae")

    def test_accession_with_pipe(self):
        """Accession delimited with pipe."""
        acc, org = parse_fasta_header("gi|12345|ref|NC_001.1| genome [Vibrio cholerae]")
        self.assertEqual(acc, "gi|12345|ref|NC_001.1|")
        self.assertEqual(org, "Vibrio cholerae")


# ---------------------------------------------------------------------------
# process_fasta_files (mocked I/O)
# ---------------------------------------------------------------------------


class TestProcessFastaFiles(unittest.TestCase):
    def test_no_fasta_files_found(self):
        """If directory has no FASTA files, should return without error."""
        with tempfile.TemporaryDirectory() as td:
            cache = TaxonomyCache(os.path.join(td, "cache.json"))
            with self.assertLogs(_LOG, level="WARNING") as cm:
                process_fasta_files(td, cache, use_ncbi=False)
            self.assertIn("No FASTA files found", "\n".join(cm.output))
            self.assertFalse(os.path.exists(os.path.join(td, "cache.json")))

    @patch("gene_finder.data.taxonomy.SeqIO.parse")
    def test_processes_fasta_files(self, mock_parse):
        """Should iterate over records and query taxonomy."""
        with tempfile.TemporaryDirectory() as td:
            # Create a dummy fasta file
            fasta_path = os.path.join(td, "test.fasta")
            with open(fasta_path, "w") as f:
                f.write(">seq1 genome [Escherichia coli]\nATGC\n")

            mock_record = MagicMock()
            mock_record.id = "seq1"
            mock_record.description = "seq1 genome [Escherichia coli]"
            mock_parse.return_value = [mock_record]

            cache_path = os.path.join(td, "cache.json")
            cache = TaxonomyCache(cache_path)

            with patch.object(cache, "get_taxonomy", return_value=(None, None, "Unknown", None)) as mock_get:
                process_fasta_files(td, cache, use_ncbi=False)
                mock_get.assert_called()

    @patch("gene_finder.data.taxonomy.SeqIO.parse", side_effect=Exception("parse error"))
    def test_handles_file_error(self, mock_parse):
        """Should log error and continue on file processing failure."""
        with tempfile.TemporaryDirectory() as td:
            fasta_path = os.path.join(td, "bad.fna")
            with open(fasta_path, "w") as f:
                f.write(">seq\nATGC\n")

            cache = TaxonomyCache(os.path.join(td, "cache.json"))
            with self.assertLogs(_LOG, level="ERROR") as cm:
                process_fasta_files(td, cache, use_ncbi=False)  # logs, does not raise
            self.assertIn("parse error", "\n".join(cm.output))
            self.assertEqual(mock_parse.call_count, 1)
            self.assertFalse(os.path.exists(os.path.join(td, "cache.json")))  # failed file -> no save

    @patch("gene_finder.data.taxonomy.SeqIO.parse")
    def test_saves_cache_after_each_file(self, mock_parse):
        """Cache should be saved after each file is processed."""
        with tempfile.TemporaryDirectory() as td:
            for name in ["a.fasta", "b.fna"]:
                with open(os.path.join(td, name), "w") as f:
                    f.write(">seq1\nATGC\n")

            mock_record = MagicMock()
            mock_record.id = "seq1"
            mock_record.description = "seq1"
            mock_parse.return_value = [mock_record]

            cache = TaxonomyCache(os.path.join(td, "cache.json"))
            with patch.object(cache, "save") as mock_save:
                with patch.object(cache, "get_taxonomy", return_value=(None, None, "Unknown", None)):
                    process_fasta_files(td, cache, use_ncbi=False)
                # save should be called once per file
                self.assertEqual(mock_save.call_count, 2)


# ---------------------------------------------------------------------------
# tax_group_from_lineage - extended
# ---------------------------------------------------------------------------


class TestTaxGroupFromLineageExtended(unittest.TestCase):
    def test_custom_groups(self):
        lineage = ["Archaea", "Euryarchaeota"]
        result = tax_group_from_lineage(lineage, groups=["Euryarchaeota"], default="Unclassified")
        self.assertEqual(result, "Euryarchaeota")

    def test_priority_first_match(self):
        """Should return the first group that matches (by group list order)."""
        lineage = ["Bacteria", "Bacillota", "Gammaproteobacteria"]
        # TAX_GROUPS has Gammaproteobacteria before Bacillota
        result = tax_group_from_lineage(lineage)
        self.assertEqual(result, "Gammaproteobacteria")

    def test_custom_default(self):
        result = tax_group_from_lineage(["Archaea"], groups=["NotPresent"], default="Custom")
        self.assertEqual(result, "Custom")

    def test_duplicate_in_lineage(self):
        lineage = ["Bacteria", "Bacillota", "Bacillota"]
        result = tax_group_from_lineage(lineage)
        self.assertEqual(result, "Bacillota")


if __name__ == "__main__":
    unittest.main(verbosity=2)
