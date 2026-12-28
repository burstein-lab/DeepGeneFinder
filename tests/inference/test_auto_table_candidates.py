"""Auto genetic-code candidate set == the pinned table-11 set (and the C++ engine's).

In ``genetic_code="file"`` mode the table-11 candidates must not be derived by splitting the set-B ({TAA, TAG})
ORFs at internal TGAs: a TGA-terminated ORF whose set-B ORF would close at a TAA/TAG *past the contig end* is never
found under set B, so the split would lose it, while the C++ engine
(``InferencePipeline::rebuild_orf_finder_for_table``) re-runs its ORF finder with set A and keeps it.

CPU-only: drives the NumPy ORF finder through ``GenePredictionPipeline.score_candidates`` with the scorer
stubbed out, so no GPU, model or checkpoint is needed.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from gene_finder.inference import pipeline as pipeline_mod
from gene_finder.inference.inference_config import InferenceConfig
from gene_finder.preprocess.find_orf_cpu import ORFFinder as CpuORFFinder


def _rc(s):
    return s[::-1].translate(str.maketrans("ACGT", "TGCA"))


def _candidates(sequences, genetic_code):
    """The (seq, start, stop, strand) set ``score_candidates`` hands to the scorer, plus the resolved table."""
    pipe = pipeline_mod.GenePredictionPipeline.__new__(pipeline_mod.GenePredictionPipeline)
    pipe.cfg = InferenceConfig(device="cpu", genetic_code=genetic_code, tqdm_bar=False)
    pipe.device_id = 0
    pipe.model = object()  # the scorer is stubbed below
    captured = {}

    def fake_score(orf_data, sequences, _progress):
        captured["orfs"] = np.asarray(orf_data)
        return (None, [], [], [], [], 0)

    pipe._score_single_pass = fake_score
    with patch.object(pipeline_mod, "ORFFinder", CpuORFFinder), patch.object(pipeline_mod, "_HAS_CUPY", False):
        pipe.score_candidates(sequences)
    orfs = captured.get("orfs", np.empty((0, 4), dtype=np.int64))
    return {tuple(int(v) for v in r) for r in orfs.tolist()}, pipe.resolved_genetic_code


class AutoTableCandidatesTest(unittest.TestCase):
    def _random_contigs(self, n, length, seed):
        rng = np.random.default_rng(seed)
        return ["".join(rng.choice(list("ACGT"), size=length, p=[0.3, 0.2, 0.2, 0.3])) for _ in range(n)]

    def test_tga_orf_without_downstream_set_b_stop_is_kept(self):
        # ATG + 60 sense codons + TGA, then a tail with no in-frame TAA/TAG before the contig end (both strands'
        # flanks are stop-free in that frame): only a native set-A scan finds this ORF.
        body = "ATG" + "GCT" * 60 + "TGA"
        tail = "GCC" * 10 + "GC"
        head = "CC" + "GCC" * 10 + "C"
        contig = head + body + tail
        start = len(head)
        stop = start + len(body)
        cands, table = _candidates([contig], "file")
        self.assertEqual(table, 11)
        self.assertIn((0, start, stop, 1), cands)
        # the same gene on the reverse strand
        rc = _rc(contig)
        cands_rc, _ = _candidates([rc], "file")
        self.assertIn((0, len(contig) - stop, len(contig) - start, -1), cands_rc)

    def test_auto_equals_pinned_table_11_on_short_contigs(self):
        contigs = self._random_contigs(60, 1000, seed=7)
        auto, table = _candidates(contigs, "file")
        if table != 11:
            self.skipTest(f"classifier picked table {table} on the synthetic contigs")
        pinned, _ = _candidates(contigs, 11)
        self.assertEqual(auto, pinned)


class ContigTableCandidatesTest(unittest.TestCase):
    """``genetic_code="contig"``: each contig's candidates are those of its own table, pinned."""

    def _check(self, sequences, file_table, tables):
        from gene_finder.codon_table import classify_genome

        result = classify_genome([("", "")])
        result.best_table = file_table
        with patch.object(pipeline_mod, "classify_contigs", return_value=(result, np.array(tables))):
            got, resolved = _candidates(sequences, "contig")
        want = set()
        for t in set(tables):
            want |= {r for r in _candidates(sequences, t)[0] if tables[r[0]] == t}
        self.assertEqual(got, want)
        return resolved

    def test_mixed_and_uniform(self):
        rng = np.random.default_rng(11)
        seqs = ["".join(rng.choice(list("ACGT"), size=6000, p=[0.3, 0.2, 0.2, 0.3])) for _ in range(4)]
        self.assertEqual(self._check(seqs, 11, [11, 4, 11, 4]), 11)
        self.assertEqual(self._check(seqs, 25, [25, 25, 11, 25]), 25)
        self.assertEqual(self._check(seqs, 11, [11] * 4), 11)
        self.assertEqual(self._check(seqs, 11, [4] * 4), 4)  # every contig switched: that is the file's table

    def test_two_table_scoring(self):
        """The unclear contigs are scored under tables 4 and 11 (pinned, no partial genes); the better one is kept."""
        cfg = InferenceConfig(device="cpu", genetic_code="contig", two_table_scoring=True, partial_genes=True)
        pipe = pipeline_mod.GenePredictionPipeline.__new__(pipeline_mod.GenePredictionPipeline)
        pipe.cfg, pipe.partial_caller = cfg, object()
        sums, calls = {4: [2000.0, 900.0], 11: [1000.0, 1000.0]}, []

        class Genes(SimpleNamespace):
            def __len__(self):
                return len(self.positions)

        def score(self, contigs):
            calls.append((self.cfg.genetic_code, self.cfg.two_table_scoring, self.partial_caller, list(contigs)))
            return ("logits", [0])

        def post_process(self, scored, sequences, names):
            table = self.cfg.genetic_code
            genes = Genes(
                positions=np.array([[0, 100], [0, 100]]),
                probabilities=torch.tensor([[0.0, v / 100] for v in sums[table]]),
                sequence_ids=[0, 1],
            )
            return genes, None

        cls = pipeline_mod.GenePredictionPipeline
        tables = np.array([11, 11, 11])
        with patch.object(cls, "score_candidates", score), patch.object(cls, "_post_process", post_process):
            pipe._score_two_tables(["a", "b", "c"], [0, 2], tables)
        self.assertEqual(tables.tolist(), [4, 11, 11])
        self.assertEqual(calls, [(4, False, None, ["a", "c"]), (11, False, None, ["a", "c"])])
        self.assertEqual((cfg.genetic_code, cfg.two_table_scoring), ("contig", True))

    def test_two_table_scoring_needs_contig(self):
        with self.assertRaises(ValueError):
            InferenceConfig(device="cpu", genetic_code="file", two_table_scoring=True)


if __name__ == "__main__":
    unittest.main()
