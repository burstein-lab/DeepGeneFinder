"""What `tune-reranker` tunes on, and what it says when that is not what was asked for.

The tuning and GBM sets are the end of the genome list, so a directory whose tail cannot be scored - no
annotation, or no contig the scorer keeps - used to train the GBM on almost nothing without saying so.
"""

import os
import tempfile
import unittest

from gene_finder.inference.reranker import longest_contig, usable_genomes
from gene_finder.inference.thresholds_sidecar import gbm_tuning_mismatch, gbm_tuning_rule
from gene_finder.preprocess.candidate_windows import MIN_CONTIG


def write_genome(d, name, bp, with_gff=True, records=1):
    with open(os.path.join(d, f"{name}.fasta"), "w") as fh:
        for i in range(records):
            fh.write(f">{name}_{i}\n")
            for j in range(0, bp, 70):
                fh.write("A" * min(70, bp - j) + "\n")
    if with_gff:
        with open(os.path.join(d, f"{name}.gff"), "w") as fh:
            fh.write("##gff-version 3\n")
    return os.path.join(d, f"{name}.fasta")


class LongestContig(unittest.TestCase):
    def test_measures_the_longest_record(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_genome(d, "g", 500, records=3)
            self.assertEqual(longest_contig(p, 10**9), 500)

    def test_stops_early_once_the_target_is_reached(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_genome(d, "g", 5000)
            self.assertGreaterEqual(longest_contig(p, 100), 100)


class UsableGenomes(unittest.TestCase):
    def test_splits_by_annotation_and_contig_length(self):
        with tempfile.TemporaryDirectory() as d:
            big = write_genome(d, "big", MIN_CONTIG + 100)
            small = write_genome(d, "small", 4000)
            bare = write_genome(d, "bare", MIN_CONTIG + 100, with_gff=False)
            usable, no_gff, too_short = usable_genomes([big, small, bare], MIN_CONTIG)
            self.assertEqual(usable, [big])
            self.assertEqual(no_gff, [bare])
            self.assertEqual(too_short, [small])

    def test_a_tail_of_short_genomes_does_not_become_the_tuning_set(self):
        """The RefSeq case: the genomes sorting last are 4 kbp phages the scorer skips."""
        with tempfile.TemporaryDirectory() as d:
            keep = [write_genome(d, f"a{i:02d}", MIN_CONTIG + 100) for i in range(5)]
            tail = [write_genome(d, f"z{i:02d}", 4000) for i in range(20)]
            usable, _, too_short = usable_genomes(keep + tail, MIN_CONTIG)
            self.assertEqual(usable, keep)
            self.assertEqual(len(too_short), 20)
            self.assertEqual(usable[-2:], keep[-2:])  # a --n-tune 2 slice is real genomes


class TuningRuleMismatch(unittest.TestCase):
    def test_agreeing_rules_say_nothing(self):
        rule = gbm_tuning_rule(100_000, orf_min=90, orf_max=100_000)
        self.assertEqual(gbm_tuning_mismatch(rule, True, 100_000, orf_min=90, orf_max=100_000), "")

    def test_a_different_orf_min_is_reported(self):
        rule = gbm_tuning_rule(100_000, orf_min=90)
        msg = gbm_tuning_mismatch(rule, True, 100_000, orf_min=60)
        self.assertIn("60", msg)
        self.assertIn("90", msg)

    def test_both_differences_are_reported_together(self):
        rule = gbm_tuning_rule(100_000, orf_min=90)
        msg = gbm_tuning_mismatch(rule, False, 100_000, orf_min=60)
        self.assertIn("re-ranks", msg)
        self.assertIn("orf-min", msg)

    def test_a_different_orf_max_is_reported(self):
        rule = gbm_tuning_rule(100_000, orf_min=90, orf_max=100_000)
        msg = gbm_tuning_mismatch(rule, True, 100_000, orf_min=90, orf_max=30_000)
        self.assertIn("--orf-max", msg)
        self.assertIn("30,000", msg)
        self.assertNotIn("--orf-min", msg)

    def test_a_rule_without_orf_min_is_not_a_mismatch(self):
        """Sidecars tuned before --orf-min existed record nothing, and must not start warning."""
        rule = {"auto_gbm_min_len": 100_000}
        self.assertEqual(gbm_tuning_mismatch(rule, True, 100_000, orf_min=60), "")


if __name__ == "__main__":
    unittest.main()
