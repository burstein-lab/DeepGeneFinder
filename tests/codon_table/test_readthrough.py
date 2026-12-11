"""Tests for the TGA read-through test (second stage of the codon-table classifier).

The decision tree picks 4/25 on compact table-11 genomes (phages) whose few long ORFs run on past TGA stops; the
read-through test asks whether the sequence on both sides of each internal TGA reads as the same gene in the same
frame. These tests pin the statistic on hand-built ORFs, the end-to-end calls on synthetic genomes (a phage-like
table-11 run-on genome, small recoded genomes), the sampling hash shared with the C++ port, and agreement between
the streaming scan and the ORF-list (inference) paths.
"""

import math
import random
import unittest

import numpy as np

from gene_finder.codon_table import classifier as C
from gene_finder.codon_table import classify_from_set_b_orfs, classify_genome, start_set_for, stop_set_for
from gene_finder.preprocess.orf_api import ORFFinder
from tests.codon_table.synth import (
    _CODON_BIAS,
    _sense_codons,
    synthesize_fasta_records,
    synthesize_runon_t11_records,
)


def _gene_codons(rng, k):
    sense = _sense_codons(11)  # no TGA: the tests place TGAs explicitly
    return rng.choices(sense, weights=[_CODON_BIAS[c] for c in sense], k=k)


def _set_b_orfs_by_orf_finder(sequences, max_n_fraction=0.1):
    """Set-B ORFs (seq_idx, start, stop, strand) from the real ORFFinder, as the inference pipeline extracts them
    (every in-frame start per stop; N-rich ORFs dropped above ``max_n_fraction``)."""
    finder = ORFFinder(
        start_codons=start_set_for(11), stop_codons=stop_set_for(4), min_len=90, max_n_fraction=max_n_fraction
    )
    rows = []
    for si, seq in enumerate(sequences):
        res = finder.find(seq)
        for strand, part in ((1, res.forward), (-1, res.reverse)):
            rows += [(si, int(a), int(b), strand) for a, b in zip(part.starts.tolist(), part.stops.tolist())]
    return rows


def _n_rich(records, runs=40, run_len=150, seed=0):
    """Mask ``runs`` stretches of ``run_len`` bases per contig with N (an N-rich draft assembly)."""
    rng = random.Random(seed)
    out = []
    for name, seq in records:
        s = list(seq)
        for _ in range(runs):
            p = rng.randrange(0, len(s) - run_len)
            s[p : p + run_len] = "N" * run_len
        out.append((name, "".join(s)))
    return out


def _stats_key(r):
    return (
        r.best_table,
        r.rule_table,
        r.n_long_t11_set,
        r.n_long_t4_25_set,
        r.t4_25_stats.in_frame_tga_count_in_long,
        r.t11_stats.max_codons,
        r.readthrough_sites,
        r.readthrough_continued,
    )


def _two_zone_gene_orf(rng, n_codons=400, tga_at=(130, 260)):
    """One gene-like set-B ORF (biased codon usage, no TAA/TAG) with internal TGAs at the given codon indices."""
    g = _gene_codons(rng, n_codons)
    for i in tga_at:
        g[i] = "TGA"
    return "ATG" + "".join(g) + "TAA"


class TestReadthroughStatistic(unittest.TestCase):
    def test_internal_tgas_continue_runons_do_not(self):
        rng = random.Random(5)
        any_codons = [c for c in _sense_codons(11)]
        sense, runon = [], []
        for _ in range(60):
            g = _gene_codons(rng, 400)
            for i in (50, 150, 250, 350):
                g[i] = "TGA"
            sense.append("ATG" + "".join(g) + "TAA")
            r = _gene_codons(rng, 250) + ["TGA"] + rng.choices(any_codons, k=149)
            runon.append("ATG" + "".join(r) + "TAG")
        n_s, k_s = C.readthrough_test(sense)
        n_r, k_r = C.readthrough_test(runon)
        self.assertEqual(n_s, 240)
        self.assertEqual(n_r, 60)
        self.assertGreater(k_s, 200)
        self.assertLess(k_r, 15)
        self.assertGreater(C.readthrough_llr(n_s, k_s), C.READTHROUGH_MIN_LLR)
        self.assertLess(C.readthrough_llr(n_r, k_r), C.READTHROUGH_MIN_LLR)

    def test_tga_at_orf_edges_is_a_site_but_cannot_continue(self):
        rng = random.Random(1)
        body = _gene_codons(rng, 200)
        orf = "ATG" + "TGA" + "".join(body) + "TGA" + "TAA"  # TGA right after the start and right before the stop
        n, k = C.readthrough_test([orf] * 3)
        self.assertEqual((n, k), (6, 0))

    def test_empty_and_degenerate_inputs(self):
        self.assertEqual(C.readthrough_test([]), (0, 0))
        self.assertEqual(C.readthrough_test(["ATGTAA", "ATGAAATA"]), (0, 0))
        self.assertLess(C.readthrough_llr(0, 0) + 1e-12, C.READTHROUGH_MIN_LLR)

    def test_lowercase_and_n_are_handled(self):
        rng = random.Random(2)
        g = _gene_codons(rng, 300)
        g[100] = "TGA"
        g[10] = "NNN"
        orf = "ATG" + "".join(g) + "TAA"
        self.assertEqual(C.readthrough_test([orf]), C.readthrough_test([orf.lower()]))


class TestSamplingHash(unittest.TestCase):
    def test_pinned_values_shared_with_cpp(self):
        # gene_finder_cpp/tests/test_codon_classifier.cpp ReadthroughHashAndStride pins the same value.
        self.assertEqual(C._orf_hash(0, 0, 1), 0xE220A8397B1DCDAF)

    def test_numpy_matches_scalar(self):
        rng = np.random.default_rng(0)
        contig = rng.integers(0, 1 << 30, 500)
        start = rng.integers(0, 1 << 33, 500)
        strand = rng.choice([-1, 1], 500)
        h = C._orf_hash_np(contig, start, strand)
        for i in range(500):
            self.assertEqual(int(h[i]), C._orf_hash(int(contig[i]), int(start[i]), int(strand[i])))

    def test_stride(self):
        K = C.READTHROUGH_MAX_ORFS
        self.assertEqual([C.readthrough_stride(n) for n in (0, K, K + 1, 2 * K, 2 * K + 1, 5 * K)], [1, 1, 2, 2, 4, 8])

    def test_streaming_sampler_matches_offline_selection(self):
        rng = random.Random(3)
        sampler = C._LongOrfSampler(max_orfs=50)
        items = [(rng.randrange(20), rng.randrange(10**6), rng.choice([1, -1])) for _ in range(777)]
        for k, (c, s, st) in enumerate(items):
            sampler.add(c, s, st, f"ORF{k}", 0, len(f"ORF{k}"))
        stride = C.readthrough_stride(len(items), 50)
        want = [f"ORF{k}" for k, (c, s, st) in enumerate(items) if C._orf_hash(c, s, st) % stride == 0]
        self.assertEqual(sampler.stride, stride)
        self.assertEqual(sorted(sampler.sequences()), sorted(want))


class TestReadthroughDecision(unittest.TestCase):
    def test_phage_like_runon_genome_is_table_11(self):
        # The decision tree alone picks 4/25 on most of these (the phage failure mode stage 2 fixes).
        n_rule_alt = 0
        for seed in (0, 2, 3, 4):
            r = classify_genome(synthesize_runon_t11_records(seed))
            n_rule_alt += r.rule_table in (4, 25)
            self.assertEqual(r.best_table, 11, msg=r.explain())
            if r.rule_table in (4, 25):
                self.assertEqual(r.method, "readthrough")
                self.assertLess(r.readthrough_continued, 0.1 * r.readthrough_sites)
        self.assertGreaterEqual(n_rule_alt, 3)

    def test_small_recoded_genomes_keep_their_table(self):
        for table in (4, 25):
            r = classify_genome(synthesize_fasta_records(table, n_contigs=1, n_orfs=40, seed=7))
            self.assertEqual(r.rule_table, table)
            self.assertEqual(r.best_table, table, msg=r.explain())
            self.assertEqual(r.method, "readthrough")
            self.assertGreater(r.readthrough_llr, C.READTHROUGH_MIN_LLR)

    def test_inconclusive_evidence_keeps_a_rule_resting_on_two_long_orfs(self):
        # Two TGAs per gene can never reach ln 1000; a positive LLR is inconclusive. Two long ORFs: the rule's 4
        # stands; the same evidence on a single long ORF (the pattern of tiny table-11 viruses) calls 11.
        for n_genes, want in ((2, 4), (1, 11)):
            rng = random.Random(1)
            parts = ["".join(rng.choices("ACGT", k=60))]
            for _ in range(n_genes):
                parts += [_two_zone_gene_orf(rng), "".join(rng.choices("ACGT", k=60))]
            r = classify_genome([("g", "".join(parts))])
            self.assertEqual((r.rule_table, r.n_long_t4_25_set), (4, n_genes))
            self.assertTrue(C.READTHROUGH_STOP_LLR < r.readthrough_llr < C.READTHROUGH_MIN_LLR, msg=r.explain())
            self.assertEqual(r.best_table, want, msg=r.explain())
            self.assertAlmostEqual(r.confidence, C.readthrough_confidence(r.readthrough_llr, want != 11))

    def test_small_recoded_genomes_are_not_flipped_to_11(self):
        # 8-25 genes: the read-through test is often inconclusive; a correct stage-1 table-4/25 call must stand.
        for table in (4, 25):
            for n_orfs in (8, 12, 25):
                for seed in range(20):
                    r = classify_genome(synthesize_fasta_records(table, n_contigs=1, n_orfs=n_orfs, seed=seed))
                    if r.rule_table == table:
                        self.assertEqual(r.best_table, table, msg=f"N={n_orfs} seed={seed}\n{r.explain()}")

    def test_confidence_is_a_monotone_map_of_the_llr(self):
        conf = C.readthrough_confidence
        self.assertEqual(conf(0.0, True), 0.5)
        self.assertEqual(conf(0.0, False), 0.5)
        xs = [-1e5, -50.0, -3.0, -0.5, 0.5, 3.0, 50.0, 1e5]  # no overflow at either end
        for sense in (True, False):
            ys = [conf(x, sense) for x in xs]
            self.assertEqual(ys, sorted(ys, reverse=not sense))
            self.assertTrue(all(0.0 <= y <= 1.0 for y in ys))
        self.assertAlmostEqual(conf(math.log(1000.0), True), 1000.0 / 1001.0)
        self.assertAlmostEqual(conf(-math.log(5.0), False), 5.0 / 6.0)

    def test_table_11_by_rule_skips_the_test(self):
        r = classify_genome(synthesize_fasta_records(11, n_contigs=1, n_orfs=200, seed=1))
        self.assertEqual((r.best_table, r.method, r.readthrough_sites), (11, "rule", 0))

    def test_scan_and_orf_list_paths_agree(self):
        # The ORF-list path on the real ORFFinder's output reproduces the genome scan (identify-table, the C++
        # classify_scan) on N-free input, statistics included.
        for records in (
            synthesize_runon_t11_records(0),
            synthesize_fasta_records(4, n_contigs=2, n_orfs=60, seed=8),
            synthesize_fasta_records(25, n_contigs=1, n_orfs=60, seed=9),
        ):
            seqs = [s for _, s in records]
            a = classify_genome(records)
            b, _ = classify_from_set_b_orfs(seqs, _set_b_orfs_by_orf_finder(seqs), return_set_a=False)
            self.assertEqual(_stats_key(a), _stats_key(b))

    def test_n_rich_input_orf_filter_changes_the_statistics(self):
        # ORFFinder's max_n_fraction filter drops N-rich ORFs the scan keeps, so on an N-rich assembly the ORF-list
        # path only agrees with the scan when given the unfiltered ORFs -- one reason the inference pipeline
        # classifies with the scan (test_pipeline_classifies_n_rich_input_like_the_scan).
        records = _n_rich(synthesize_fasta_records(4, n_contigs=2, n_orfs=150, seed=3), seed=3)
        seqs = [s for _, s in records]
        scan = classify_genome(records)
        filtered, _ = classify_from_set_b_orfs(seqs, _set_b_orfs_by_orf_finder(seqs), return_set_a=False)
        unfiltered, _ = classify_from_set_b_orfs(seqs, _set_b_orfs_by_orf_finder(seqs, 1.0), return_set_a=False)
        self.assertEqual(_stats_key(scan), _stats_key(unfiltered))
        self.assertLess(filtered.n_long_t4_25_set, scan.n_long_t4_25_set)

    def _pipeline_classifier_inputs(self, records_list):
        """Run score_candidates (auto mode, scoring mocked) on each record set; yield (records, the one
        ClassifierResult the pipeline computed, the pipeline)."""
        from unittest import mock

        import gene_finder.inference.pipeline as P
        from gene_finder.inference.inference_config import InferenceConfig

        pipe = P.GenePredictionPipeline.__new__(P.GenePredictionPipeline)
        pipe.cfg = InferenceConfig(genetic_code="auto", tqdm_bar=False)
        pipe.device_id = 0
        pipe.model = None
        pipe._score_single_pass = lambda *a, **k: "scored"
        # The pipeline's array module must follow the ORFFinder backend orf_api picked (CPU without a device).
        gpu_orfs = P._HAS_CUPY and P.ORFFinder.__module__ == "gene_finder.preprocess.find_orf"
        seen = []

        def record(fn):
            def wrapped(*a, **k):
                out = fn(*a, **k)
                seen.append(out[0] if isinstance(out, tuple) else out)
                return out

            return wrapped

        for records in records_list:
            seqs = [s for _, s in records]
            seen.clear()
            with (
                mock.patch.object(P, "classify_genome", record(P.classify_genome)),
                mock.patch.object(P, "classify_from_set_b_orfs", record(P.classify_from_set_b_orfs)),
                mock.patch.object(P, "_HAS_CUPY", gpu_orfs),
            ):
                self.assertEqual(pipe.score_candidates(seqs), "scored")
            self.assertEqual(len(seen), 1)
            yield records, seen[0], pipe

    def test_pipeline_classifies_n_rich_input_like_the_scan(self):
        for records, res, pipe in self._pipeline_classifier_inputs(
            (
                _n_rich(synthesize_fasta_records(4, n_contigs=2, n_orfs=150, seed=3), seed=3),
                _n_rich(synthesize_fasta_records(25, n_contigs=1, n_orfs=150, seed=4), seed=4),
                synthesize_fasta_records(4, n_contigs=2, n_orfs=60, seed=8),  # N-free, two contigs: scanned too
                synthesize_fasta_records(25, n_contigs=1, n_orfs=60, seed=9),  # one N-free contig: ORF-list path
            )
        ):
            self.assertEqual(_stats_key(res), _stats_key(classify_genome(records)))
            self.assertEqual(pipe.predicted_genetic_code, res.best_table)

    def test_pipeline_counts_set_a_orfs_inside_run_off_end_set_b_orfs(self):
        # Each contig: ATG + 350 sense codons + TGA + 20 sense codons, then the contig ends (no TAA/TAG in frame).
        # Under set B that ORF runs off the end, so ORFFinder lists no set-B ORF and the ORF-list path never sees
        # the long TGA-closed set-A ORF inside it; the genome scan (identify-table, C++ classify_scan) counts it.
        # Multi-contig input must classify like the scan; a single N-free contig keeps the ORF-list path.
        def contig(i):
            return ("c%d" % i, "CC" + "ATG" + "GCT" * 350 + "TGA" + "GCT" * 20)

        for records in ([contig(0)], [contig(i) for i in range(3)]):
            seqs = [s for _, s in records]
            scan = classify_genome(records)
            orf_list, _ = classify_from_set_b_orfs(seqs, _set_b_orfs_by_orf_finder(seqs), return_set_a=False)
            self.assertEqual(scan.t11_stats.n_long, len(records))  # the scan sees the set-A ORFs ...
            self.assertEqual(orf_list.t11_stats.n_long, 0)  # ... the ORF list does not
            ((_, res, _),) = self._pipeline_classifier_inputs([records])
            self.assertEqual(_stats_key(res), _stats_key(scan if len(records) > 1 else orf_list))

    def test_gate(self):
        def result(a_max, tga_rate, long_ratio, table):
            from gene_finder.codon_table.classifier import ClassifierResult, StopSetStats

            return ClassifierResult(
                best_table=table, confidence=1.0, long_ratio=long_ratio, n_long_t11_set=0, n_long_t4_25_set=0,
                in_frame_tga_rate=tga_rate, nt_scanned=0, long_threshold_codons=300,
                t11_stats=StopSetStats(max_codons=a_max), t4_25_stats=StopSetStats(), rule_table=table,
            )  # fmt: skip

        self.assertTrue(C._readthrough_gate(result(500, 0.008, 0.3, 4)))
        self.assertTrue(C._readthrough_gate(result(500, 0.02, 0.1, 25)))
        # 11 via the a_max override while the TGA statistics say 4 / 25: re-checked
        self.assertTrue(C._readthrough_gate(result(3000, 0.011, 0.25, 11)))
        self.assertTrue(C._readthrough_gate(result(3000, 0.027, 0.25, 11)))
        # 11 by the TGA-rate / long-ratio rules: never re-checked
        self.assertFalse(C._readthrough_gate(result(3000, 0.002, 0.3, 11)))
        self.assertFalse(C._readthrough_gate(result(3000, 0.008, 0.7, 11)))
        self.assertFalse(C._readthrough_gate(result(800, 0.002, 0.9, 11)))

    def test_result_fields_and_explain(self):
        r = classify_genome(synthesize_runon_t11_records(0))
        text = r.explain()
        self.assertIn("readthrough", text)
        self.assertIn("rule picked 4", text)


if __name__ == "__main__":
    unittest.main()
