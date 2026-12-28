"""One genetic code per contig (``genetic_code="contig"``): the decision, the C++ port and the candidates."""

import unittest
from unittest.mock import patch

import numpy as np

from gene_finder.codon_table import classifier as C
from gene_finder.codon_table import classify_contigs, classify_genome, start_set_for, stop_set_for
from gene_finder.inference.inference_config import InferenceConfig
from gene_finder.inference.pipeline import GenePredictionPipeline
from gene_finder.preprocess.candidate_windows import enumerate_candidates
from gene_finder.preprocess.fasta import revcomp
from tests.codon_table.synth import synthesize_fasta_records

try:
    import dgf_cpp
except ImportError:
    dgf_cpp = None


def _contigs(table, n, seed, n_orfs=20):
    return [s for _, s in synthesize_fasta_records(table, n_contigs=n, n_orfs=n_orfs * n, seed=seed)]


def _spans(orf_data, contig):
    return sorted(tuple(r[1:]) for r in np.asarray(orf_data).tolist() if r[0] == contig)


class ContigTableTest(unittest.TestCase):
    def test_rule(self):
        big, few = C.CONTIG_MIN_LONG_CODONS, C.CONTIG_MIN_LONG_CODONS - 1
        hi = C.CONTIG_MIN_LLR
        for file_table, codons, low_gc, llr, want in (
            (11, big, True, hi, 4),
            (11, big, True, hi - 0.01, 11),
            (11, few, True, 50.0, 11),
            (11, big, False, 50.0, 11),  # GC-rich: read-through is no evidence
            (4, big, True, -hi, 11),
            (25, big, False, -hi, 11),
            (4, big, True, -hi + 0.01, 4),
            (25, few, True, -50.0, 25),
            (25, big, True, 50.0, 25),
        ):
            with self.subTest(file_table=file_table, codons=codons, low_gc=low_gc, llr=llr):
                self.assertEqual(C.contig_table(file_table, C.ContigEvidence(codons, low_gc, llr)), want)

    def test_tag_rule(self):
        big, few = C.CONTIG_MIN_LONG_CODONS, C.CONTIG_MIN_LONG_CODONS - 1
        hi = C.CONTIG_MIN_LLR
        for file_table, low_gc, tga_llr, tag_codons, tag_llr, want in (
            (11, True, -50.0, big, hi, 15),
            (11, True, -50.0, big, hi - 0.01, 11),
            (11, True, 0.0, few, 50.0, 11),
            (11, False, 0.0, big, 50.0, 11),  # GC-rich
            (11, True, 20.0, big, 30.0, 15),  # the stronger test decides
            (11, True, 30.0, big, 20.0, 4),
            (4, True, 30.0, big, 50.0, 15),
            (4, True, 50.0, big, 30.0, 4),
            (25, True, 2.0, big, 30.0, 15),
            (4, False, 2.0, big, 30.0, 4),
        ):
            with self.subTest(file_table=file_table, low_gc=low_gc, tga_llr=tga_llr, tag=(tag_codons, tag_llr)):
                ev = C.ContigEvidence(big, low_gc, tga_llr, tag_codons, tag_llr)
                self.assertEqual(C.contig_table(file_table, ev), want)


class TwoTableTest(unittest.TestCase):
    def test_switch(self):
        self.assertTrue(C.two_table_switch(1000.0, 1500.0))
        self.assertFalse(C.two_table_switch(1000.0, 1499.0))  # gain < 50 %
        self.assertFalse(C.two_table_switch(100.0, 599.0))  # gain < 500
        self.assertTrue(C.two_table_switch(0.0, 500.0))
        self.assertFalse(C.two_table_switch(5000.0, 4000.0))

    def test_unclear_contigs(self):
        evidence = [
            C.ContigEvidence(400, True, 1.0),
            C.ContigEvidence(400, True, 0.99),
            C.ContigEvidence(400, False, 5.0),  # GC-rich
            C.ContigEvidence(2000, True, 20.0),  # table 4 already
            C.ContigEvidence(),
        ]
        for file_table, want in ((11, [0]), (4, []), (25, [])):
            result = classify_genome([("", "")])
            result.best_table = file_table
            with patch.object(C, "classify_genome", lambda _, evidence: (evidence.extend(self.evidence), result)[1]):
                self.evidence, unclear = evidence, []
                tables = C.classify_contigs([""] * 5, unclear=unclear)[1]
            self.assertEqual(unclear, want)
            self.assertEqual(tables[3], 4 if file_table == 11 else file_table)


class ClassifyContigsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # uniform synthetic codons sit at GC 1/2; the GC gate has its own test above
        gate = patch.object(C, "_contig_evidence", _no_gc_gate(C._contig_evidence))
        gate.start()
        cls.addClassCleanup(gate.stop)
        cls.t11, cls.t4 = _contigs(11, 6, seed=1), _contigs(4, 2, seed=2)
        cls.t15 = [_at_richer(s) for s in _contigs(15, 2, seed=9)]
        cls.mixed = cls.t11[:3] + cls.t4[:1] + cls.t11[3:] + cls.t4[1:]

    def test_mixed_file(self):
        result, tables = classify_contigs(self.mixed)
        self.assertEqual(result.best_table, 11)
        self.assertEqual(tables.tolist(), [11, 11, 11, 4, 11, 11, 11, 4])

    def test_table_15(self):
        result, tables = classify_contigs(self.t11[:3] + self.t15 + self.t4[:1])
        self.assertEqual(result.best_table, 11)
        self.assertEqual(tables.tolist(), [11, 11, 11, 15, 15, 4])
        self.assertEqual(classify_contigs(self.t15[:1])[1].tolist(), [15])

    def test_long_tag_orfs(self):
        seq = self.t15[0][:20000] + "N" + self.t15[0][20000:]
        for s in (seq, revcomp(seq)):
            got = C._long_tag_orfs(s, 100)
            longest = {}
            for a, z, strand in enumerate_candidates(s, 303, start_set_for(15), stop_set_for(15)):
                key = (strand, z if strand == 1 else a)
                longest[key] = max(longest.get(key, (0, 0, 0)), (a, z, strand), key=lambda o: o[1] - o[0])
            self.assertEqual(sorted(got), sorted(longest.values()))
            self.assertGreater(len(got), 10)

    def test_candidates_use_the_table_of_the_contig(self):
        # each contig's candidates in a mixed file are those of the contig alone with its table pinned
        for seqs, want in ((self.t11[:3] + self.t15 + self.t4[:1], [11, 11, 11, 15, 15, 4]), (self.t15, [15, 15])):
            pipe = object.__new__(GenePredictionPipeline)
            pipe.cfg, pipe.device_id = InferenceConfig(tqdm_bar=False), 0
            with patch.object(pipe, "_score_single_pass", lambda orf_data, *_: orf_data):
                got = pipe.score_candidates(seqs)
            self.assertEqual([pipe.contig_table(i) for i in range(len(seqs))], want)
            for i, table in enumerate(want):
                self.assertEqual(_spans(got, i), _spans(pipe._extract_all_orfs([seqs[i]], table=table), 0), table)

    def test_file_result_is_auto(self):
        a, b = classify_contigs(self.mixed)[0], classify_genome(("", s) for s in self.mixed)
        self.assertEqual(vars(a), vars(b))

    def test_evidence_does_not_depend_on_the_file(self):
        alone, again = [], []
        classify_genome([("", self.t4[0])], evidence=alone)
        classify_genome((("", s) for s in self.mixed), evidence=again)
        self.assertEqual(alone[0], again[3])

    def test_lower_case(self):
        tables = classify_contigs([s.lower() for s in self.mixed])[1]
        self.assertEqual(tables.tolist(), classify_contigs(self.mixed)[1].tolist())

    def test_short_and_empty(self):
        self.assertEqual(classify_contigs([])[1].tolist(), [])
        self.assertEqual(classify_contigs(["", "ACGT", self.t4[0][:900]])[1].tolist(), [11, 11, 11])


def _at_richer(seq):  # below the GC gate, genes untouched
    return seq + "A" * (len(seq) // 4)


def _no_gc_gate(fn):
    def evidence(*args):
        ev = fn(*args)
        ev.low_gc = True
        return ev

    return evidence


@unittest.skipIf(dgf_cpp is None or not hasattr(dgf_cpp, "classify_contigs"), "dgf_cpp not built")
class CppParityTest(unittest.TestCase):
    def test_backends_agree(self):
        rng = np.random.default_rng(5)
        at_rich = ["".join(rng.choice(list("ACGT"), 30000, p=[0.35, 0.15, 0.15, 0.35])) for _ in range(2)]
        for seqs in (
            _contigs(11, 5, seed=3) + _contigs(4, 3, seed=4) + at_rich,
            _contigs(25, 5, seed=6) + _contigs(11, 2, seed=7),
            _contigs(11, 4, seed=10) + [_at_richer(s) for s in _contigs(15, 2, seed=11)],
            [_at_richer(s) for s in _contigs(15, 1, seed=12, n_orfs=700)],
            _contigs(4, 1, seed=8, n_orfs=700),  # more long ORFs than the test samples
            ["", "ACGTN" * 10],
        ):
            result, tables = classify_contigs(seqs)
            for backend in (dgf_cpp.ClassifyBackend.CPU, dgf_cpp.ClassifyBackend.GPU):
                got = dgf_cpp.classify_contigs(seqs, backend)[1]
                self.assertEqual(got, tables.tolist())


if __name__ == "__main__":
    unittest.main()
