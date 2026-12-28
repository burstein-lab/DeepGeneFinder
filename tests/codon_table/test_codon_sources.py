"""One source of truth for codon sets and codon -> amino acid.

``codon_table`` owns the start / stop sets and ``inference.protein`` the translation; every other module must agree
with them exactly.
"""

import itertools
import unittest

from gene_finder.codon_table.classifier import PROKARYOTIC_TABLES, start_set_for, stop_set_for
from gene_finder.inference.protein import codon_table
from gene_finder.preprocess.orf_types import DEFAULT_START_CODONS, DEFAULT_STOP_CODONS

# An independent hand-typed table-11 map (NCBI order TCAG x TCAG x TCAG) to check against.
_REF_AAS = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
_REF_TABLE_11 = {"".join(c): a for c, a in zip(itertools.product("TCAG", repeat=3), _REF_AAS)}


class CodonSetsAgree(unittest.TestCase):
    def test_orf_finder_defaults_are_table_11(self):
        self.assertEqual(DEFAULT_START_CODONS, start_set_for(11))
        self.assertEqual(DEFAULT_STOP_CODONS, stop_set_for(11))

    def test_recoded_stop_sets(self):
        self.assertEqual(set(stop_set_for(4)), {"TAA", "TAG"})
        self.assertEqual(set(stop_set_for(25)), {"TAA", "TAG"})
        self.assertEqual(set(stop_set_for(15)), {"TAA", "TGA"})

    def test_partial_bundle_codons_literal(self):
        # tune-partial writes these into v3_bundle.json; the C++ engine reads them back (byte-identical JSON)
        starts = list(start_set_for(11))
        stops = {str(t): list(stop_set_for(t)) for t in (11, 4, 25)}
        self.assertEqual(starts, ["ATG", "GTG", "TTG"])
        self.assertEqual(stops, {"11": ["TAA", "TAG", "TGA"], "4": ["TAA", "TAG"], "25": ["TAA", "TAG"]})
        self.assertEqual(list(stops), ["11", "4", "25"])

    def test_protein_table_stops_match_classifier(self):
        for t in (11, 4, 15, 25):
            stops = {c for c, a in codon_table(t).items() if a == "*"}
            self.assertEqual(stops, set(PROKARYOTIC_TABLES[t]["stops"]), t)
        self.assertEqual(codon_table(11), _REF_TABLE_11)
