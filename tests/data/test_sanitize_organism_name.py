"""Tests for gene_finder.data.taxonomy.sanitize_organism_name."""

import unittest

from gene_finder.data.taxonomy import sanitize_organism_name


class TestSanitizeOrganismName(unittest.TestCase):
    def test_basic_name(self):
        self.assertEqual(sanitize_organism_name("Escherichia coli"), "escherichia_coli")

    def test_brackets_removed(self):
        self.assertEqual(sanitize_organism_name("[Clostridium] difficile 630"), "clostridium_difficile_630")

    def test_parentheses_removed(self):
        self.assertEqual(sanitize_organism_name("Bacillus (cereus) group"), "bacillus_cereus_group")

    def test_special_chars_replaced(self):
        self.assertEqual(sanitize_organism_name("E. coli str. K-12"), "e_coli_str_k")

    def test_max_parts_truncation(self):
        result = sanitize_organism_name("one two three four five six", max_parts=3)
        self.assertEqual(result, "one_two_three")

    def test_default_max_parts_is_4(self):
        result = sanitize_organism_name("one two three four five")
        self.assertEqual(result, "one_two_three_four")

    def test_empty_string(self):
        self.assertEqual(sanitize_organism_name(""), "")

    def test_only_special_chars(self):
        self.assertEqual(sanitize_organism_name("---!!!"), "")

    def test_lowercased(self):
        self.assertEqual(sanitize_organism_name("ECOLI"), "ecoli")

    def test_digits_preserved(self):
        self.assertEqual(sanitize_organism_name("Strain 123"), "strain_123")

    def test_leading_trailing_whitespace(self):
        self.assertEqual(sanitize_organism_name("  E coli  "), "e_coli")


if __name__ == "__main__":
    unittest.main(verbosity=2)
