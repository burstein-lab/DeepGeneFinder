"""
Comparison tests between C++ and Python implementations.

These tests ensure the C++ NucleotideEncoder, codon-GC features, ORF finder and pipeline
produce the same output as the Python implementations.

Run (as the ctest ``cpp_python_parity`` does; the GPU tests need a deployed engine):
    cd gene_finder_cpp && PYTHONPATH=build:.. python -m unittest discover -s tests -t tests \
        -p test_cpp_python_comparison.py -v
"""

import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# C++ module (must be built first)
try:
    import dgf_cpp

    HAS_CPP = True
except ImportError:
    HAS_CPP = False
    dgf_cpp = None

# Python reference implementation
try:
    import bioenc

    HAS_BIOENC = True
except ImportError:
    HAS_BIOENC = False
    bioenc = None


@unittest.skipIf(not HAS_CPP, "C++ module not built")
class TestNucleotideEncoderComparison(unittest.TestCase):
    """Compare C++ NucleotideEncoder vs Python bioenc."""

    def setUp(self):
        self.cpp_encoder = dgf_cpp.NucleotideEncoder()

    def test_token_constants(self):
        """Verify token constants match expected values."""
        self.assertEqual(self.cpp_encoder.PAD_TOKEN, 0)
        self.assertEqual(self.cpp_encoder.UNK_TOKEN, 1)
        self.assertEqual(self.cpp_encoder.A_TOKEN, 2)
        self.assertEqual(self.cpp_encoder.C_TOKEN, 3)
        self.assertEqual(self.cpp_encoder.G_TOKEN, 4)
        self.assertEqual(self.cpp_encoder.T_TOKEN, 5)
        self.assertEqual(self.cpp_encoder.VOCAB_SIZE, 6)

    def test_encode_sequences(self):
        """Verify encoding produces expected tokens."""
        test_sequences = [
            "ACGT",
            "AAAA",
            "TTTT",
            "CCCC",
            "GGGG",
            "ACGTNACGT",
            "NNNNN",
            "acgt",  # lowercase
            "AcGt",  # mixed case
            "",  # empty
            "A",  # single base
            "ACGTACGTACGTACGT",  # longer sequence
        ]

        for seq in test_sequences:
            with self.subTest(seq=seq):
                cpp_result = self.cpp_encoder.encode(seq)

                # Build expected result manually
                expected = []
                for c in seq:
                    if c in "Aa":
                        expected.append(2)
                    elif c in "Cc":
                        expected.append(3)
                    elif c in "Gg":
                        expected.append(4)
                    elif c in "Tt":
                        expected.append(5)
                    else:
                        expected.append(1)  # UNK

                np.testing.assert_array_equal(
                    cpp_result, np.array(expected, dtype=np.int64), f"Mismatch for sequence '{seq}'"
                )

    @unittest.skipIf(not HAS_BIOENC, "bioenc not installed")
    def test_encode_matches_bioenc(self):
        """Verify encoding produces identical tokens to Python bioenc.tokenize_dna()."""
        test_sequences = [
            "ACGT",
            "AAAA",
            "TTTT",
            "ACGTNACGT",
            "NNNNN",
            "ACGTACGTACGTACGT",
        ]

        for seq in test_sequences:
            with self.subTest(seq=seq):
                cpp_result = self.cpp_encoder.encode(seq)
                seq_bytes = np.frombuffer(seq.upper().encode(), dtype=np.uint8)
                py_result = bioenc.tokenize_dna(seq_bytes, k=1, stride=1)
                np.testing.assert_array_equal(
                    cpp_result, np.asarray(py_result, dtype=np.int64), f"Mismatch for sequence '{seq}'"
                )

    def test_encode_padded(self):
        """Verify padded encoding (content at start, PAD at end)."""
        test_cases = [
            ("ACGT", 10),
            ("ACGT", 4),
            ("A", 5),
            ("", 3),
            ("ACGTNACGT", 20),
            ("ACGTACGTACGT", 8),  # Truncation case
        ]

        for seq, padded_len in test_cases:
            with self.subTest(seq=seq, padded_len=padded_len):
                cpp_result = self.cpp_encoder.encode_padded(seq, padded_len)

                # Build expected result
                tokens = self.cpp_encoder.encode(seq)
                expected = np.zeros(padded_len, dtype=np.int64)
                actual_len = min(len(tokens), padded_len)
                expected[:actual_len] = tokens[:actual_len]

                np.testing.assert_array_equal(cpp_result, expected)

    def test_single_base_encoding(self):
        """Verify individual base token IDs."""
        self.assertEqual(self.cpp_encoder.encode_base("A"), 2)
        self.assertEqual(self.cpp_encoder.encode_base("C"), 3)
        self.assertEqual(self.cpp_encoder.encode_base("G"), 4)
        self.assertEqual(self.cpp_encoder.encode_base("T"), 5)
        self.assertEqual(self.cpp_encoder.encode_base("N"), 1)  # UNK
        self.assertEqual(self.cpp_encoder.encode_base("X"), 1)  # Unknown -> UNK
        self.assertEqual(self.cpp_encoder.encode_base("a"), 2)  # lowercase
        self.assertEqual(self.cpp_encoder.encode_base("t"), 5)  # lowercase

    def test_n_maps_to_unk(self):
        """Verify 'N' maps to UNK token (1), not A."""
        result = self.cpp_encoder.encode("NNN")
        expected = np.array([1, 1, 1], dtype=np.int64)
        np.testing.assert_array_equal(result, expected)


@unittest.skipIf(not HAS_CPP, "C++ module not built")
class TestCodonGcFeatures(unittest.TestCase):
    """C++ codon_gc_features vs the Python definition (codon_features.codon_gc_loglen)."""

    def test_matches_python_on_random_orfs(self):
        from gene_finder.preprocess.codon_features import codon_gc_loglen
        from gene_finder.preprocess.sequence_encoder import C_TOKEN, G_TOKEN

        rng = np.random.default_rng(7)
        seq = "".join(rng.choice(list("ACGTacgtN"), size=5000))
        comp = str.maketrans("ACGTacgtN", "TGCAtgcaN")
        tok = {"C": C_TOKEN, "G": G_TOKEN, "c": C_TOKEN, "g": G_TOKEN}
        for _ in range(500):
            start = int(rng.integers(0, 4900))
            stop = int(rng.integers(start + 1, min(start + 2000, 5000) + 1))
            for strand in (1, -1):
                body = seq[start:stop] if strand == 1 else seq[start:stop].translate(comp)[::-1]
                ref = codon_gc_loglen(np.array([tok.get(c, 2) for c in body]), stop - start)
                got = dgf_cpp.codon_gc_features(seq, start, stop, strand)
                np.testing.assert_allclose(got, ref, rtol=0, atol=1e-6, err_msg=f"{start}-{stop} {strand}")


@unittest.skipIf(not HAS_CPP, "C++ module not built")
class TestPipelineConfig(unittest.TestCase):
    """Test PipelineConfig Python bindings."""

    def test_default_config(self):
        """Test default configuration values."""
        config = dgf_cpp.PipelineConfig()
        self.assertEqual(config.min_orf_len, 90)
        self.assertEqual(config.max_orf_len, 100000)
        self.assertAlmostEqual(config.score_threshold, 0.5)

    def test_from_engine_needs_a_sidecar(self):
        with self.assertRaises(ValueError):
            dgf_cpp.PipelineConfig.from_engine("model.engine")


@unittest.skipIf(not HAS_CPP, "C++ module not built")
class TestDefaultsMatchPython(unittest.TestCase):
    """include/dgf/defaults.hpp (dgf_cpp.defaults) equals the Python package's defaults."""

    def test_shared_defaults(self):
        from gene_finder.inference.inference_config import InferenceConfig
        from gene_finder.inference.pipeline import DEFAULT_SCORE_THRESHOLD
        from gene_finder.inference.post_processing.wis import DEFAULT_WIS_OVERLAP_BUDGET
        from gene_finder.preprocess import coding_potential as cp

        d, cfg = dgf_cpp.defaults, InferenceConfig()
        self.assertEqual((d.MIN_ORF_LEN, d.MAX_ORF_LEN), tuple(cfg.orf_valid_length))
        self.assertEqual(d.WIS_OVERLAP_BUDGET, DEFAULT_WIS_OVERLAP_BUDGET)
        self.assertEqual(d.WIS_OVERLAP_BUDGET, cfg.wis_overlap_budget)
        self.assertEqual(d.AUTO_GBM_MIN_LEN, cfg.auto_gbm_min_len)
        self.assertEqual(d.CODING_VOCAB, cp.VOCAB)
        self.assertEqual(d.MIN_CODING_LEN, cp.MIN_CODING_LEN)
        self.assertAlmostEqual(d.SCORE_THRESHOLD, DEFAULT_SCORE_THRESHOLD)
        self.assertAlmostEqual(dgf_cpp.PipelineConfig().max_n_fraction, cfg.max_n_fraction, places=6)

    def test_configs_use_them(self):
        d = dgf_cpp.defaults
        pc, pp = dgf_cpp.PipelineConfig(), dgf_cpp.PostProcessConfig()
        self.assertEqual((pc.min_orf_len, pc.max_orf_len), (d.MIN_ORF_LEN, d.MAX_ORF_LEN))
        self.assertEqual(pp.wis_overlap_budget, d.WIS_OVERLAP_BUDGET)
        self.assertEqual(pc.auto_gbm_min_len, d.AUTO_GBM_MIN_LEN)
        self.assertAlmostEqual(pc.score_threshold, d.SCORE_THRESHOLD)


@unittest.skipIf(not HAS_CPP, "C++ module not built")
class TestModuleAttributes(unittest.TestCase):
    """Test module-level attributes."""

    def test_version(self):
        """Test version attribute exists."""
        self.assertTrue(hasattr(dgf_cpp, "__version__"))
        self.assertIsInstance(dgf_cpp.__version__, str)

    def test_cuda_version(self):
        """Test cuda_version attribute exists."""
        self.assertTrue(hasattr(dgf_cpp, "cuda_version"))

    def test_has_tensorrt(self):
        """Test has_tensorrt attribute exists."""
        self.assertTrue(hasattr(dgf_cpp, "has_tensorrt"))
        self.assertIsInstance(dgf_cpp.has_tensorrt, bool)


# ============================================================================
# Integration Tests with Python ORF Finder
# ============================================================================


@unittest.skipIf(not HAS_CPP, "C++ module not built")
class TestORFFinderComparison(unittest.TestCase):
    """The C++ GPU ORF finder vs the Python one (``preprocess.orf_api``, via ``enumerate_candidates``): the same
    candidate set (start, stop, strand; forward 0-based half-open coordinates), table 11, 90-100000 bp.

    The C++ finder has no binding of its own: it runs inside an ``InferencePipeline`` (the deployed
    ``lean_cl1_edge`` engine, or ``DGF_PARITY_ENGINE``) that keeps every candidate (``save_all_orfs``, no
    per-stop argmax, no post-processing). Skipped without a GPU engine."""

    @staticmethod
    def _random(length, seed):
        rng = np.random.default_rng(seed)
        return "".join(rng.choice(list("ACGT"), length))

    def _contigs(self):
        nested = "AAA" * 10 + "ATG" + "GGG" * 9 + "ATG" + "CCC" * 9 + "ATG" + "TTT" * 29 + "TAA" + "AAA" * 10
        simple = "AAAA" * 25 + "ATG" + "GGG" * 30 + "TAA" + "CCCC" * 25
        # asymmetric padding: a reverse-strand ORF whose forward coordinates differ from its own-strand ones
        rev = ("AAA" * 10 + "ATG" + "GGG" * 40 + "TAA" + "AAA" * 30)[::-1].translate(str.maketrans("ACGT", "TGCA"))
        return {
            "nested": nested,
            "simple": simple,
            "rev": rev,
            "r1k": self._random(1000, 1),
            "r10k": self._random(10000, 2),
            "r100k": self._random(100000, 3),
        }

    def test_candidate_sets_match(self):
        import tempfile

        repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        engine = os.environ.get("DGF_PARITY_ENGINE") or _deployed_engine(repo)
        if not engine or not os.path.isfile(engine):
            self.skipTest("no single-pass engine (DGF_PARITY_ENGINE, or gene-finder deploy lean_cl1_edge)")
        from gene_finder.preprocess.candidate_windows import enumerate_candidates

        contigs = self._contigs()
        with tempfile.TemporaryDirectory() as d:
            fasta = os.path.join(d, "orfs.fa")
            with open(fasta, "w") as f:
                for name, seq in contigs.items():
                    f.write(f">{name}\n{seq}\n")
            cfg, _ = dgf_cpp.PipelineConfig.from_engine(engine)
            cfg.model_path = engine
            cfg.genetic_code = 11
            cfg.min_orf_len, cfg.max_orf_len = 90, 100000
            cfg.save_all_orfs = True
            cfg.max_score_per_stop_frame = False
            cfg.gbm_reranker_enabled = False
            pipe = dgf_cpp.InferencePipeline(cfg)
            preds = pipe.predict(fasta, False)
        names = list(contigs)
        for sid, name in enumerate(names):
            with self.subTest(contig=name):
                cpp = {(p.start, p.stop, p.strand) for p in preds if p.sequence_id == sid}
                py = {c for c in enumerate_candidates(contigs[name], 90) if c[1] - c[0] <= 100000}
                self.assertTrue(py, "the fixture has candidates")
                self.assertEqual(cpp, py, f"only C++: {sorted(cpp - py)[:5]}  only Python: {sorted(py - cpp)[:5]}")
        # the nested case: every start pairs with the first in-frame stop (no shadowing)
        self.assertEqual(
            {c for c in enumerate_candidates(contigs["nested"], 90) if c[2] == 1},
            {(30, 183, 1), (60, 183, 1), (90, 183, 1)},
        )


# ============================================================================
# End-to-End Inference Parity (C++ CLI vs Python CLI)
# ============================================================================


def _deployed_engine(repo, stem="lean_cl1_edge"):
    """The ``<stem>`` engine ``gene-finder deploy`` installed for GPU 0, or None (``deploy.deployed_sidecar``)."""
    from gene_finder.inference.deploy import deployed_sidecar

    return deployed_sidecar(repo, stem)


def _parity_fixture():
    """Resolve (fasta, ckpt, engine) for the C++<->Python parity tests.

    Env vars win (DGF_PARITY_FASTA / DGF_PARITY_CKPT / DGF_PARITY_ENGINE); otherwise fall back to repo
    defaults - the production ``lean_cl1_edge`` checkpoint + the engine ``gene-finder deploy`` installed for
    this GPU + the tracked 42-contig fixture ``gene_finder_cpp/tests/data/v3_golden.fa`` - so the tests run
    without manual setup on any machine with the engine deployed. Returns None (-> skip) when a piece is
    missing (e.g. no engine on a CPU-only / no-TensorRT machine, where these cannot run).
    """
    import os

    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    def _first(cands):
        for c in cands:
            if c and os.path.isfile(c):
                return c
        return None

    fasta = os.environ.get("DGF_PARITY_FASTA") or _first(
        [os.path.join(repo, "gene_finder_cpp", "tests", "data", "v3_golden.fa")]
    )
    ckpt = os.environ.get("DGF_PARITY_CKPT") or _first([os.path.join(repo, "models", "genemodel", "lean_cl1_edge.pt")])
    engine = os.environ.get("DGF_PARITY_ENGINE") or _first([_deployed_engine(repo)])
    if fasta and ckpt and engine:
        return fasta, ckpt, engine
    return None


_NO_FIXTURE = (
    "no C++\N{LEFT RIGHT ARROW}Python parity fixture - set DGF_PARITY_FASTA/CKPT/ENGINE, or provide the repo "
    "default checkpoint + a TensorRT engine (needs GPU/TensorRT to export)."
)


@unittest.skipIf(not HAS_CPP, "C++ module not built")
class TestEndToEndParity(unittest.TestCase):
    """Run both backends on the same FASTA + model and verify scoring / selection parity.

    Fixtures resolve from env vars (DGF_PARITY_FASTA/CKPT/ENGINE) or repo defaults via _parity_fixture();
    the tests skip only when no TensorRT engine is available (e.g. a CPU-only machine).
    """

    def test_score_parity(self):
        fx = _parity_fixture()
        if fx is None:
            self.skipTest(_NO_FIXTURE)
        fasta, ckpt, engine = fx

        import pandas as pd

        from gene_finder.inference.inference_config import InferenceConfig
        from gene_finder.inference.pipeline import GenePredictionPipeline

        # C++ side: use the binding so we can disable dedup without a CLI flag.
        cpp_cfg, _ = dgf_cpp.PipelineConfig.from_engine(engine)
        cpp_cfg.model_path = engine
        cpp_cfg.min_orf_len = 120
        cpp_cfg.max_orf_len = 2049
        cpp_cfg.save_all_orfs = True
        cpp_cfg.max_score_per_stop_frame = False
        # This test checks NEURAL score parity; the GBM re-ranker is a separate post-scoring step
        # (own bit-exact parity coverage) that would move cliff scores past the strict corr tolerance.
        cpp_cfg.gbm_reranker_enabled = False
        cpp_pipe = dgf_cpp.InferencePipeline(cpp_cfg)
        cpp_preds = cpp_pipe.predict(fasta)
        cpp = pd.DataFrame(
            {
                "start": [p.start for p in cpp_preds],
                "stop": [p.stop for p in cpp_preds],
                "strand": ["+" if p.strand == 1 else "-" for p in cpp_preds],
                "score": [p.score for p in cpp_preds],
            }
        )

        py_pipe = GenePredictionPipeline(
            InferenceConfig(
                ckpt_path=ckpt,
                batch_size=2048,
                max_score_per_stop_frame=False,
                gbm_reranker_enabled=False,
                orf_valid_length=(120, 2049),
            )
        )
        py_df = py_pipe.predict(fasta).to_dataframe()
        py_df["strand"] = py_df["strand"].astype(str)

        join_keys = ["start", "stop", "strand"]
        merged = cpp.merge(
            py_df[join_keys + ["score"]].rename(columns={"score": "score_py"}),
            on=join_keys,
            how="inner",
        )
        self.assertGreater(len(merged), 100, "expected non-trivial overlap")

        diff = (merged["score"] - merged["score_py"]).abs()
        corr = merged["score"].corr(merged["score_py"])
        # fp16 (TensorRT engine vs PyTorch autocast) can move softmax-cliff ORFs by ~0.25; mean stays small.
        self.assertLess(diff.mean(), 0.01, f"mean |diff|={diff.mean():.4f}")
        self.assertGreater(corr, 0.999, f"correlation={corr:.4f}")

    def test_top_k_filter_parity(self):
        """C++ and Python top-K pre-filter must produce near-identical ORF sets at K=2."""
        fx = _parity_fixture()
        if fx is None:
            self.skipTest(_NO_FIXTURE)
        fasta, ckpt, engine = fx

        from gene_finder.inference.inference_config import InferenceConfig
        from gene_finder.inference.pipeline import GenePredictionPipeline

        K = 2

        cpp_cfg, _ = dgf_cpp.PipelineConfig.from_engine(engine)
        cpp_cfg.model_path = engine
        cpp_cfg.min_orf_len = 120
        cpp_cfg.max_orf_len = 2049
        cpp_cfg.save_all_orfs = True
        cpp_cfg.max_score_per_stop_frame = False
        cpp_cfg.top_k_per_stop_frame = K
        # Top-K set parity is about ORF selection, not coding-potential re-scoring - keep the re-ranker off.
        cpp_cfg.gbm_reranker_enabled = False
        cpp_pipe = dgf_cpp.InferencePipeline(cpp_cfg)
        cpp_preds = cpp_pipe.predict(fasta)
        cpp_set = {(p.start, p.stop, p.strand) for p in cpp_preds}

        py_pipe = GenePredictionPipeline(
            InferenceConfig(
                ckpt_path=ckpt,
                batch_size=2048,
                max_score_per_stop_frame=False,
                gbm_reranker_enabled=False,
                top_k_per_stop_frame=K,
                orf_valid_length=(120, 2049),
            )
        )
        py_df = py_pipe.predict(fasta).to_dataframe()
        py_set = {(int(r.start), int(r.stop), 1 if r.strand == "+" else -1) for r in py_df.itertuples(index=False)}

        # The candidate enumeration matches exactly (TestORFFinderComparison) and the K-longest filter is
        # deterministic, so the sets are identical on the fixture; the Jaccard bound only leaves room for scores
        # near a gate that the two backends' fp16 arithmetic rounds differently. The SCORE agreement on the
        # shared ORFs is verified separately by test_score_parity.
        union = len(cpp_set | py_set)
        jaccard = len(cpp_set & py_set) / union if union else 1.0
        self.assertGreater(
            jaccard,
            0.90,
            f"C++ kept {len(cpp_set)} ORFs, Python kept {len(py_set)}, Jaccard={jaccard:.4f}, "
            f"symdiff={len(cpp_set ^ py_set)}",
        )

    def test_keep_argmax_with_wis_parity(self):
        """keep_argmax_with_wis=True keeps the per-stop argmax active alongside WIS on BOTH
        backends (argmax -> WIS), producing matching final gene sets."""
        fx = _parity_fixture()
        if fx is None:
            self.skipTest(_NO_FIXTURE)
        fasta, ckpt, engine = fx

        from gene_finder.inference.inference_config import InferenceConfig
        from gene_finder.inference.pipeline import GenePredictionPipeline

        cpp_cfg, _ = dgf_cpp.PipelineConfig.from_engine(engine)
        cpp_cfg.model_path = engine
        cpp_cfg.min_orf_len = 120
        cpp_cfg.max_orf_len = 2049
        cpp_cfg.keep_argmax_with_wis = True
        cpp_cfg.post_process.wis_enabled = True
        cpp_cfg.post_process.length_threshold_enabled = False
        # This test pins the argmax+WIS decision parity, not coding-potential re-scoring - re-ranker off.
        cpp_cfg.gbm_reranker_enabled = False
        # keep_argmax_with_wis keeps the per-stop argmax on under WIS.
        self.assertTrue(cpp_cfg.max_score_per_stop_frame)
        cpp_pipe = dgf_cpp.InferencePipeline(cpp_cfg)
        cpp_set = {(p.start, p.stop, p.strand) for p in cpp_pipe.predict(fasta)}

        py_cfg = InferenceConfig(
            ckpt_path=ckpt,
            batch_size=2048,
            keep_argmax_with_wis=True,
            gbm_reranker_enabled=False,
            wis_enabled=True,
            length_threshold_enabled=False,
            orf_valid_length=(120, 2049),
        )
        self.assertTrue(py_cfg.max_score_per_stop_frame)  # not force-disabled by WIS
        py_pipe = GenePredictionPipeline(py_cfg)
        py_df = py_pipe.predict(fasta).to_dataframe()
        # C++ predict() applies the model's score threshold internally; the Python DataFrame is unthresholded
        # (to_dataframe emits every scored ORF), so gate it the same way before comparing the final gene sets -
        # otherwise Python's set also carries all the sub-threshold negatives WIS lets pass through.
        py_df = py_df[py_df["score"] >= py_pipe.threshold]
        py_set = {(int(r.start), int(r.stop), 1 if r.strand == "+" else -1) for r in py_df.itertuples(index=False)}

        union = len(cpp_set | py_set)
        jaccard = len(cpp_set & py_set) / union if union else 1.0
        # fp16 TensorRT vs fp16 PyTorch scores can flip a handful of WIS-boundary ORFs; the argmax + WIS
        # decision must otherwise agree.
        self.assertGreater(
            jaccard,
            0.98,
            f"C++ {len(cpp_set)} / Python {len(py_set)} gene sets, Jaccard={jaccard:.4f}, "
            f"symdiff={len(cpp_set ^ py_set)}",
        )


@unittest.skipIf(not HAS_CPP, "C++ module not built")
class TestProteinTranslationComparison(unittest.TestCase):
    """Compare C++ dgf::translate_cds / FaaWriter vs gene_finder.inference.protein.

    Protein output is the one place both backends turn coordinates back into sequence, so the
    codon table, the M-initiator / dropped-terminal-stop / X-ambiguity rules and the .faa header
    layout must agree exactly - a .faa from either engine has to be the same file.
    """

    TABLES = (11, 4, 25)

    def _corpus(self):
        """Deterministic CDS corpus: every codon in frame 2, ambiguity, odd tails, both cases."""
        import random

        bases = "ACGT"
        codons = [a + b + c for a in bases for b in bases for c in bases]
        rng = random.Random(20240517)
        out = ["ATGAAAGGGCCCTAA", "ATGTGAAAATAA", "GTGAAATAA", "TTGAAATAA", "ATGNAAGGGTAA", "ATGAAAGG", ""]
        out.append("ATG" + "".join(codons) + "TAA")  # every codon, including all three stops
        out.append("atgaaagggccctaa")
        for _ in range(50):
            n = rng.randrange(1, 40)
            out.append("ATG" + "".join(rng.choice(codons) for _ in range(n)) + "TAA")
        return out

    def test_translate_cds_matches(self):
        from gene_finder.inference.protein import translate_cds as py_translate

        for table in self.TABLES:
            for cds in self._corpus():
                with self.subTest(table=table, cds=cds[:24]):
                    self.assertEqual(dgf_cpp.translate_cds(cds, table), py_translate(cds, table))
                    self.assertEqual(
                        dgf_cpp.translate_cds(cds, table, False),
                        py_translate(cds, table, force_met_start=False),
                    )

    def test_faa_and_ffn_files_are_byte_identical(self):
        import tempfile

        import pandas as pd

        from gene_finder.inference.protein import write_faa, write_ffn

        # Two forward genes, one reverse gene, and one prediction on an out-of-range contig
        # (index 3) that both backends must skip while still consuming its gene_N.
        contig = (
            "N" * 10
            + "ATGAAAGGGCCCTAA"  # [10, 25)  -> MKGP
            + "N" * 5
            + "TTAGCACCACAT"  # [30, 42) reverse -> MWC
            + "N" * 3
            + "GTGTGGAAATGA"  # [45, 57)  -> table-dependent (TGA is the terminal stop under 11)
        )
        rows = [(0, 10, 25, 1, 1, 0.9), (0, 30, 42, -1, 0, 0.8125), (0, 45, 57, 1, 2, 0.5), (3, 10, 25, 1, 1, 0.25)]
        py_df = pd.DataFrame(
            {
                "sequence_id": ["c1", "c1", "c1", "missing"],
                "start": [r[1] for r in rows],
                "stop": [r[2] for r in rows],
                "strand": ["+" if r[3] == 1 else "-" for r in rows],
                "frame": [r[4] for r in rows],
                "score": [r[5] for r in rows],
                "length": [r[2] - r[1] for r in rows],
            }
        )
        cpp_preds = [dgf_cpp.GenePrediction(r[0], r[1], r[2], r[3], r[4], r[5]) for r in rows]

        for table in self.TABLES:
            with self.subTest(table=table), tempfile.TemporaryDirectory() as td:
                py_path = str(Path(td) / "py.faa")
                cpp_path = str(Path(td) / "cpp.faa")
                write_faa(py_df, py_path, sequences={"c1": contig}, genetic_code=table)
                dgf_cpp.write_faa(cpp_preds, cpp_path, ["c1"], [contig], table, 60)
                self.assertEqual(Path(py_path).read_bytes(), Path(cpp_path).read_bytes())

        # .ffn carries no table, so one comparison covers it - including the mixed case the
        # writers must pass through unchanged and the reverse-complement path.
        with tempfile.TemporaryDirectory() as td:
            py_path = str(Path(td) / "py.ffn")
            cpp_path = str(Path(td) / "cpp.ffn")
            mixed = contig[:30].lower() + contig[30:]
            write_ffn(py_df, py_path, sequences={"c1": mixed})
            dgf_cpp.write_ffn(cpp_preds, cpp_path, ["c1"], [mixed], 60)
            self.assertEqual(Path(py_path).read_bytes(), Path(cpp_path).read_bytes())

    def test_contig_ranks_match(self):
        """The {contig}_N id must number genes the same way in both backends."""
        import tempfile

        import pandas as pd

        from gene_finder.inference.protein import contig_ranks, write_faa

        # Same start on opposite strands exercises the '+' before '-' tiebreak.
        rows = [
            (0, 300, 600, 1, 0, 0.9),
            (0, 100, 400, -1, 1, 0.8),
            (0, 100, 400, 1, 2, 0.7),
            (1, 50, 200, 1, 0, 0.6),
            (0, 900, 1200, -1, 1, 0.5),
        ]
        contigs = ["ATG" + "AAA" * 500 + "TAA", "ATG" + "AAA" * 100 + "TAA"]
        py_df = pd.DataFrame(
            {
                "sequence_id": ["c0" if r[0] == 0 else "c1" for r in rows],
                "start": [r[1] for r in rows],
                "stop": [r[2] for r in rows],
                "strand": ["+" if r[3] == 1 else "-" for r in rows],
                "frame": [r[4] for r in rows],
                "score": [r[5] for r in rows],
                "length": [r[2] - r[1] for r in rows],
            }
        )
        self.assertEqual(contig_ranks(py_df).tolist(), [3, 2, 1, 1, 4])
        cpp_preds = [dgf_cpp.GenePrediction(r[0], r[1], r[2], r[3], r[4], r[5]) for r in rows]
        with tempfile.TemporaryDirectory() as td:
            py_path = str(Path(td) / "py.faa")
            cpp_path = str(Path(td) / "cpp.faa")
            write_faa(py_df, py_path, sequences=dict(zip(["c0", "c1"], contigs)))
            dgf_cpp.write_faa(cpp_preds, cpp_path, ["c0", "c1"], contigs, 11, 60)
            self.assertEqual(Path(py_path).read_bytes(), Path(cpp_path).read_bytes())


@unittest.skipIf(not HAS_CPP, "C++ module not built")
class TestProteinIdComparison(unittest.TestCase):
    """Per-record ids on a synthetic multi-file input with repeated contig names: the two writers must produce
    byte-identical .faa/.ffn - {contig}#{k}_{rank} for a repeated name, {stem}|{contig}_{rank} when pooled."""

    # Two "files" with MEGAHIT-style names: k141_1 repeats within s1 and across s1/s2, and record 3 has no call.
    NAMES = ["k141_1", "k141_2", "k141_1", "k141_9", "k141_1", "k141_2"]
    STEMS = ["s1", "s1", "s1", "s1", "s2", "s2"]
    ROWS = [  # (record, start, stop, strand, frame, score)
        (0, 300, 600, 1, 0, 0.9),
        (2, 300, 600, 1, 0, 0.8),  # same coordinates as record 0, same name
        (2, 100, 400, -1, 1, 0.7),
        (4, 300, 600, 1, 0, 0.6),  # same name in the other file
        (1, 50, 200, 1, 2, 0.5),
        (5, 50, 200, 1, 2, 0.4),
        (0, 900, 1200, -1, 1, 0.3),
    ]

    def _contigs(self):
        import random

        rng = random.Random(7)
        return ["".join(rng.choice("ACGT") for _ in range(1500)) for _ in self.NAMES]

    def _write_both(self, td, stems, ext):
        import pandas as pd

        from gene_finder.inference.protein import contig_labels, write_faa, write_ffn

        contigs = self._contigs()
        labels, n_renamed = contig_labels(self.NAMES, stems)
        self.assertEqual(dgf_cpp.contig_labels(self.NAMES, stems or []), (labels, n_renamed))
        py_df = pd.DataFrame(
            {
                "sequence_id": [self.NAMES[r[0]] for r in self.ROWS],
                "start": [r[1] for r in self.ROWS],
                "stop": [r[2] for r in self.ROWS],
                "strand": ["+" if r[3] == 1 else "-" for r in self.ROWS],
                "frame": [r[4] for r in self.ROWS],
                "score": [r[5] for r in self.ROWS],
                "length": [r[2] - r[1] for r in self.ROWS],
            }
        )
        seq_of = {str(i): c for i, c in enumerate(contigs)}  # by record: the names repeat
        by_record = py_df.assign(sequence_id=[str(r[0]) for r in self.ROWS])
        row_labels = [labels[r[0]] for r in self.ROWS]
        cpp_preds = [dgf_cpp.GenePrediction(*r) for r in self.ROWS]
        py_path, cpp_path = str(Path(td) / f"py.{ext}"), str(Path(td) / f"cpp.{ext}")
        if ext == "faa":
            from gene_finder.inference.protein import translate_predictions

            write_faa(py_df, py_path, proteins=translate_predictions(by_record, seq_of), labels=row_labels)
            dgf_cpp.write_faa(cpp_preds, cpp_path, self.NAMES, contigs, 11, 60, stems or [])
        else:
            from gene_finder.inference.protein import extract_cds

            write_ffn(py_df, py_path, cds=extract_cds(by_record, seq_of), labels=row_labels)
            dgf_cpp.write_ffn(cpp_preds, cpp_path, self.NAMES, contigs, 60, stems or [])
        return Path(py_path).read_bytes(), Path(cpp_path).read_bytes()

    def _ids(self, data):
        return [ln.split()[0][1:] for ln in data.decode().splitlines() if ln.startswith(">")]

    def test_repeated_names_single_input(self):
        import tempfile

        for ext in ("faa", "ffn"):
            with tempfile.TemporaryDirectory() as td:
                py, cpp = self._write_both(td, None, ext)
            self.assertEqual(py, cpp, ext)
            self.assertEqual(
                self._ids(py),
                ["k141_1_1", "k141_1#1_2", "k141_1#1_1", "k141_1#2_1", "k141_2_1", "k141_2#1_1", "k141_1_2"],
            )

    def test_pooled_files(self):
        import tempfile

        for ext in ("faa", "ffn"):
            with tempfile.TemporaryDirectory() as td:
                py, cpp = self._write_both(td, self.STEMS, ext)
            self.assertEqual(py, cpp, ext)
            ids = self._ids(py)
            self.assertEqual(
                ids,
                [
                    "s1|k141_1_1",
                    "s1|k141_1#1_2",
                    "s1|k141_1#1_1",
                    "s2|k141_1_1",
                    "s1|k141_2_1",
                    "s2|k141_2_1",
                    "s1|k141_1_2",
                ],
            )
            self.assertEqual(len(set(ids)), len(ids))


def _repeated_names_inputs(td):
    """Two FASTAs cut from the short-contig fixture with MEGAHIT-style repeated names: ``s1.fa`` repeats a name
    within the file, ``s2.fa`` reuses ``s1``'s names for other contigs. Returns the two paths. The contigs are
    1 kb, so the calls are mostly partial genes (both CLIs run with --partial-genes)."""
    src = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "tests",
        "inference",
        "data",
        "partial_genes",
        "contigs.fa",
    )
    seqs, cur = [], None
    with open(src) as f:
        for ln in f:
            if ln.startswith(">"):
                cur = []
                seqs.append(cur)
            elif cur is not None:
                cur.append(ln.strip())
    seqs = ["".join(s) for s in seqs]
    names = ["k141_1", "k141_2", "k141_1", "k141_3", "k141_1", "k141_2", "k141_3", "k141_1"]
    layout = {
        "s1.fa": [(n, i) for i, n in enumerate(names)],
        "s2.fa": [(n, 8 + i) for i, n in enumerate(names[:6])],
    }
    paths = []
    for fname, recs in layout.items():
        path = os.path.join(td, "in", fname)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            for name, i in recs:
                f.write(f">{name}\n{seqs[i]}\n")
        paths.append(path)
    return paths


class TestProteinIdCliParity(unittest.TestCase):
    """``dgf_infer`` vs Python ``predict`` (CLI to CLI) on two FASTAs with repeated contig names.

    Per file, the GFF3 / .faa / .ffn are identical apart from the score digits (TensorRT fp16 vs PyTorch): the
    same ``{contig}#{k}_{rank}`` ids, the same proteins and CDSs. A pooled Python run over the directory writes the
    same records with ``{stem}|`` ids (dgf_infer writes one output per FASTA, so it never pools)."""

    @classmethod
    def setUpClass(cls):
        fx = _partial_parity_fixture()  # same pieces: dgf_infer, the deployed lean_cl1_edge engine, its ckpt
        if isinstance(fx, str):
            raise unittest.SkipTest(fx)
        cls.dgf_infer, cls.engine, cls.ckpt, _ = fx
        import tempfile

        cls._tmp = tempfile.TemporaryDirectory()
        d = cls._tmp.name
        cls.inputs = _repeated_names_inputs(d)
        repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

        def predict(inp, out):
            r = subprocess.run(
                [sys.executable, "-m", "gene_finder", "predict", inp, "--ckpt", cls.ckpt, "-o", out, "--partial-genes"]
                + ["--backend", "python"]
                + ["--out-format", "gff3,faa,ffn"],
                capture_output=True,
                encoding="utf-8",
                cwd=repo,
            )
            if r.returncode != 0:
                raise AssertionError(f"predict failed:\n{r.stdout[-2000:]}{r.stderr[-2000:]}")
            return r

        for fa in cls.inputs:
            stem = os.path.splitext(os.path.basename(fa))[0]
            r = subprocess.run(
                [
                    cls.dgf_infer,
                    "-q",
                    "--partial-genes",
                    "--faa",
                    "--ffn",
                    fa,
                    cls.engine,
                    os.path.join(d, f"cpp_{stem}.gff3"),
                ],
                capture_output=True,
                encoding="utf-8",
            )
            if r.returncode != 0:
                raise AssertionError(f"dgf_infer failed:\n{r.stdout[-2000:]}{r.stderr[-2000:]}")
            if stem == "s1":
                cls.cpp_stderr = r.stderr
            predict(fa, os.path.join(d, f"py_{stem}"))
        predict(os.path.join(d, "in"), os.path.join(d, "py_pooled"))

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "_tmp", None) is not None:
            cls._tmp.cleanup()

    @staticmethod
    def _norm(path):
        """Lines with the score digits blanked (GFF3 column 6 + score=, FASTA header score=)."""
        out = []
        with open(path) as f:
            for ln in f:
                ln = ln.rstrip("\n")
                if not ln or ln.startswith("#"):
                    continue
                if "\t" in ln:
                    cols = ln.split("\t")
                    cols[5] = "."
                    ln = "\t".join(cols)
                out.append(re.sub(r"score=[^;\s]*", "score=", ln))
        return out

    def _pair(self, stem, ext):
        d = self._tmp.name
        return self._norm(os.path.join(d, f"cpp_{stem}.{ext}")), self._norm(
            os.path.join(d, f"py_{stem}", f"predictions.{ext}")
        )

    def test_per_file_outputs_identical_except_score(self):
        for stem in ("s1", "s2"):
            for ext in ("gff3", "faa", "ffn"):
                cpp, py = self._pair(stem, ext)
                self.assertGreater(len(cpp), 0, f"{stem}.{ext}: no calls")
                self.assertEqual(cpp, py, f"{stem}.{ext} differs beyond the score")
        ids = [ln.split()[0] for ln in self._pair("s1", "faa")[0] if ln.startswith(">")]
        self.assertEqual(len(set(ids)), len(ids), "duplicate ids in the C++ .faa")
        self.assertTrue(any(i.startswith(">k141_1#1_") for i in ids), f"fixture should repeat a name: {ids}")
        self.assertIn("repeat an earlier contig name", self.cpp_stderr)

    def test_pooled_python_output_is_the_per_file_records_with_stems(self):
        d = self._tmp.name
        for ext in ("faa", "ffn"):
            expect = []
            for stem in ("s1", "s2"):
                for ln in self._pair(stem, ext)[0]:
                    if ln.startswith(">"):
                        ln = f">{stem}|" + ln[1:].split(" ", 1)[0]  # gene_id= is run-wide when pooled: id only
                    expect.append(ln)
            pooled = [
                ">" + ln[1:].split(" ", 1)[0] if ln.startswith(">") else ln
                for ln in self._norm(os.path.join(d, "py_pooled", f"predictions.{ext}"))
            ]
            self.assertEqual(pooled, expect, ext)


@unittest.skipIf(not HAS_CPP, "C++ module not built")
@unittest.skipUnless(os.environ.get("DGF_TEST_SP_ENGINE"), "DGF_TEST_SP_ENGINE not set (a *.singlepass.json)")
class CppPythonEndToEndTests(unittest.TestCase):
    """End-to-end backend parity: same genome, same checkpoint, same call set.

    The encoder / ORF-finder tests above compare primitives; a post-processing difference (argmax, score
    gates, re-ranker) changes the call set while every primitive stays identical: this test compares the
    default-config call sets.

    Opt-in, with the single-pass sidecar variable of tests/test_pipeline.cpp (absolute paths: the run
    changes into gene_finder_cpp/), from the repo root:
        DGF_TEST_SP_ENGINE=$PWD/outputs/rt_engines/<gpu-key>/lean_cl1_edge/lean_cl1_edge.singlepass.json \
        DGF_TEST_CKPT=$PWD/models/genemodel/lean_cl1_edge.pt DGF_TEST_FASTA=/abs/path/genome.fasta \
        sh -c 'cd gene_finder_cpp && PYTHONPATH=build:.. python -m unittest discover -s tests -t tests \
            -p test_cpp_python_comparison.py -k CppPythonEndToEndTests -v'
    """

    @classmethod
    def setUpClass(cls):
        cls.engine = os.environ["DGF_TEST_SP_ENGINE"]
        repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        cls.ckpt = os.environ.get("DGF_TEST_CKPT", os.path.join(repo, "models", "genemodel", "lean_cl1_edge.pt"))
        cls.fasta = os.environ.get("DGF_TEST_FASTA", "")
        if not cls.fasta or not os.path.exists(cls.fasta):
            raise unittest.SkipTest("DGF_TEST_FASTA not set or missing")

    @staticmethod
    def _key(record, start, stop, strand):
        """(record index, start, stop, strand) in one convention: C++ emits 0-based half-open starts. The record
        index (FASTA order, both backends) keeps calls on different contigs apart."""
        return (int(record), int(start), int(stop), 1 if strand in (1, "+") else -1)

    def _cpp_calls(self):
        cfg, _ = dgf_cpp.PipelineConfig.from_engine(self.engine)
        cfg.device_id = 0
        pipe = dgf_cpp.InferencePipeline(cfg)
        pipe.warmup()
        return {self._key(p.sequence_id, p.start, p.stop, p.strand) for p in pipe.predict(self.fasta)}

    def _python_calls(self):
        from gene_finder.inference.inference_config import InferenceConfig
        from gene_finder.inference.pipeline import GenePredictionPipeline
        from gene_finder.inference.thresholds_sidecar import load_length_threshold_bins, thresholds_sidecar_path

        sc = thresholds_sidecar_path(self.ckpt)
        # both sets, as predict and the C++ engine use them: GBM bins on re-ranked contigs, plain bins elsewhere
        cfg = InferenceConfig(
            ckpt_path=self.ckpt,
            device="cuda:0",
            length_threshold_bins=load_length_threshold_bins(sc),
            length_threshold_bins_gbm=load_length_threshold_bins(sc, gbm=True),
        )
        out = GenePredictionPipeline(cfg).predict(self.fasta)
        pos, strands, records = np.asarray(out.positions), np.asarray(out.strands), np.asarray(out.sequence_ids)
        keep = (out.probabilities[:, 1] > 0).cpu().numpy()
        return {self._key(records[i], pos[i, 0], pos[i, 1], int(strands[i])) for i in range(len(pos)) if keep[i]}

    # Calls known to differ for numerical-precision reasons only, per (FASTA basename, engine sidecar basename):
    # a candidate whose TensorRT and PyTorch scores fall on either side of a re-ranker split or a length-bin
    # threshold. Tolerated, not required: any OTHER disagreement still fails. None is known for the shipped models.
    KNOWN_PRECISION_BOUNDARY: dict = {}

    def test_backends_agree_on_the_call_set(self):
        cpp, py = self._cpp_calls(), self._python_calls()
        self.assertTrue(cpp, "C++ produced no calls")
        known = self.KNOWN_PRECISION_BOUNDARY.get((os.path.basename(self.fasta), os.path.basename(self.engine)), set())
        only_cpp, only_py = cpp - py - known, py - cpp - known
        # fp16 TensorRT vs PyTorch scores can flip a few calls at a re-ranker split or length-bin threshold
        self.assertLessEqual(
            (len(only_cpp) + len(only_py)) / max(len(cpp), len(py)),
            0.003,
            f"backends disagree: {len(only_cpp)} C++-only, {len(only_py)} Python-only "
            f"of {len(cpp)}/{len(py)} calls. e.g. cpp-only={sorted(only_cpp)[:3]} "
            f"py-only={sorted(only_py)[:3]}",
        )

    def test_one_call_per_biological_stop(self):
        """No two calls may share a biological stop - the argmax contract, in both backends."""
        for name, calls in (("C++", self._cpp_calls()), ("Python", self._python_calls())):
            stops = [(q, b if st == 1 else a, st) for (q, a, b, st) in calls]
            self.assertEqual(len(stops), len(set(stops)), f"{name} emitted two calls for one biological stop")


def _partial_parity_fixture():
    """(dgf_infer, engine sidecar, ckpt, fasta) for the partial-genes parity test, or a skip reason (str).

    Env vars win (DGF_INFER, DGF_PARITY_PARTIAL_ENGINE, DGF_PARITY_CKPT); defaults: ``gene_finder_cpp/build/dgf_infer``, the
    ``lean_cl1_edge`` engine deployed for this GPU under ``outputs/rt_engines/<gpu-key>/lean_cl1_edge/`` (gpu-key
    prefix from nvidia-smi; any TensorRT version), ``models/genemodel/lean_cl1_edge.pt`` and the short-contig
    fixture ``tests/inference/data/partial_genes/contigs.fa``."""
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    dgf_infer = os.environ.get("DGF_INFER") or os.path.join(repo, "gene_finder_cpp", "build", "dgf_infer")
    if not os.path.isfile(dgf_infer):
        return f"dgf_infer not built ({dgf_infer})"
    ckpt = os.environ.get("DGF_PARITY_CKPT") or os.path.join(repo, "models", "genemodel", "lean_cl1_edge.pt")
    fasta = os.path.join(repo, "tests", "inference", "data", "partial_genes", "contigs.fa")
    if not (os.path.isfile(ckpt) and os.path.isdir(os.path.splitext(ckpt)[0] + ".partial")):
        return f"no {ckpt} with its .partial/ assets"
    engine = os.environ.get("DGF_PARITY_PARTIAL_ENGINE") or _deployed_engine(repo)
    if not engine or not os.path.isfile(engine):
        return "no deployed lean_cl1_edge engine for this GPU (gene-finder deploy --ckpt models/genemodel/lean_cl1_edge.pt)"
    with open(engine) as f:
        if "partial_genes" not in json.load(f):
            return f"{engine} was deployed without partial-gene assets"
    return dgf_infer, engine, ckpt, fasta


class TestPartialGenesParity(unittest.TestCase):
    """``dgf_infer --partial-genes`` vs Python ``predict --partial-genes`` on short contigs (CLI to CLI).

    Same call set and the same rows (contig, coordinates, strand, frame, length, ``partial``; GFF3 attributes
    apart from the score), in the same order; only the score digits may differ (TensorRT fp16 vs PyTorch). It
    catches, e.g., one backend losing table-11 candidates near contig ends."""

    SCORE_TOL = 0.02

    @classmethod
    def setUpClass(cls):
        fx = _partial_parity_fixture()
        if isinstance(fx, str):
            raise unittest.SkipTest(fx)
        cls.dgf_infer, cls.engine, cls.ckpt, cls.fasta = fx
        import subprocess
        import tempfile

        cls._tmp = tempfile.TemporaryDirectory()
        d = cls._tmp.name
        repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        for ext in ("tsv", "gff3"):
            r = subprocess.run(
                [cls.dgf_infer, "-q", "--partial-genes", cls.fasta, cls.engine, os.path.join(d, f"cpp.{ext}")],
                capture_output=True,
                encoding="utf-8",
            )
            if r.returncode != 0:
                raise AssertionError(f"dgf_infer --partial-genes failed:\n{r.stdout[-2000:]}{r.stderr[-2000:]}")
        r = subprocess.run(
            [
                sys.executable,
                "-m",
                "gene_finder",
                "predict",
                cls.fasta,
                "--backend",
                "python",
                "--ckpt",
                cls.ckpt,
                "--partial-genes",
                "-o",
                os.path.join(d, "py"),
                "--out-format",
                "tsv,gff3",
            ],
            capture_output=True,
            encoding="utf-8",
            cwd=repo,
        )
        if r.returncode != 0:
            raise AssertionError(f"predict --partial-genes failed:\n{r.stdout[-2000:]}{r.stderr[-2000:]}")

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "_tmp", None) is not None:
            cls._tmp.cleanup()

    def _py_file(self, ext):
        import glob

        found = sorted(glob.glob(os.path.join(self._tmp.name, "py", f"*.{ext}")))
        self.assertEqual(len(found), 1, f"expected one Python .{ext} output, got {found}")
        return found[0]

    @staticmethod
    def _lines(path):
        with open(path) as f:
            return [ln.rstrip("\n") for ln in f if ln.strip() and not ln.startswith("#")]

    def test_tsv_rows_identical_except_score(self):
        cpp, py = self._lines(os.path.join(self._tmp.name, "cpp.tsv")), self._lines(self._py_file("tsv"))
        self.assertEqual(cpp[0], py[0], "TSV headers differ")
        header = cpp[0].split("\t")
        self.assertIn("partial", header)
        si = header.index("score")
        strip = lambda rows: [tuple(c for k, c in enumerate(r.split("\t")) if k != si) for r in rows[1:]]  # noqa: E731
        self.assertGreater(len(cpp), 1, "C++ produced no calls")
        self.assertEqual(
            {r[:4] for r in strip(cpp)} ^ {r[:4] for r in strip(py)},
            set(),
            "call sets differ (contig, start, stop, strand)",
        )
        self.assertEqual(strip(cpp), strip(py), "rows differ beyond the score")
        d = max(abs(float(a.split("\t")[si]) - float(b.split("\t")[si])) for a, b in zip(cpp[1:], py[1:]))
        self.assertLess(d, self.SCORE_TOL, f"max |score diff| {d}")
        kinds = [r.split("\t")[header.index("partial")] for r in cpp[1:]]
        self.assertEqual(header[-1], "transl_table")
        self.assertTrue({"10", "01"} <= set(kinds), f"fixture should exercise 5'- and 3'-open calls: {set(kinds)}")

    def test_gff3_rows_identical_except_score(self):
        import re

        def norm(line):
            f = line.split("\t")
            f[5] = "."  # GFF score column
            f[8] = re.sub(r"score=[^;]*", "score=", f[8])
            return f

        cpp, py = self._lines(os.path.join(self._tmp.name, "cpp.gff3")), self._lines(self._py_file("gff3"))
        self.assertEqual([norm(x) for x in cpp], [norm(x) for x in py])


if __name__ == "__main__":
    unittest.main(verbosity=2)
