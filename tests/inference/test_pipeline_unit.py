"""Unit tests for gene_finder.inference.pipeline without GPU/CuPy dependencies.

The pipeline imports without CuPy (``orf_api`` falls back to NumPy and ``pipeline.cp`` is then ``None``);
``bioenc`` is stubbed only if it is missing. All heavy components (model loading, ORF extraction, neural scoring) are
mocked to isolate the pipeline logic.
"""

import functools
import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Pre-seed external GPU-only dependencies BEFORE importing the pipeline
# ---------------------------------------------------------------------------
# Stub a dep ONLY when the real module is unavailable. Installing a MagicMock into sys.modules for a
# genuinely-installed module leaks it to later test modules that use the real one - e.g. the real encoding path then
# unpacks a MagicMock and raises "not enough values to unpack". CuPy is never stubbed: the pipeline imports without it
# (``pipeline.cp`` is then None, which the tests below patch), and a stub ``cupy`` would leak into every later test
# module (``codon_features._array_module`` would treat NumPy arrays as CuPy ones).
def _stub_if_missing(name, stub):
    try:
        __import__(name)
    except Exception:
        sys.modules.setdefault(name, stub)


_bioenc_mock = MagicMock()
_stub_if_missing("bioenc", _bioenc_mock)

from gene_finder.inference.fasta_io import load_sequences_from_fasta  # noqa: E402
from gene_finder.inference.inference_config import InferenceConfig  # noqa: E402
from gene_finder.inference.pipeline import GenePredictionPipeline  # noqa: E402
from gene_finder.inference.prediction_output import PredictionOutput  # noqa: E402

MODULE = "gene_finder.inference.pipeline"


# ---------------------------------------------------------------------------
# Lightweight test doubles
# ---------------------------------------------------------------------------


class _DummyModel(nn.Module):
    """Minimal model that returns deterministic logits."""

    def __init__(self, **_kwargs):
        super().__init__()
        self.upstream_bp = 90
        self.orf_head_bp = 60

    @classmethod
    def from_checkpoint(cls, checkpoint_path, device=None, **_kwargs):
        return cls()

    def forward(self, x_up=None, x_start=None, fv=None, **_kwargs):
        B = x_start.shape[0]
        logits = torch.zeros(B, 2, dtype=torch.float32, device=x_start.device)
        logits[:, 1] = torch.arange(B, dtype=torch.float32, device=x_start.device) * 0.5
        return logits


def _scored_batches(fn):
    """Feed a test's fake batches through the scoring stage: patches ``_score_single_pass`` with a scorer that runs
    the dummy model on ``fake_batches.return_value`` (a list of batch dicts; empty = nothing scored) and returns the
    flat per-ORF tuple. The test receives the ``fake_batches`` mock first, before the stacked patches."""

    @functools.wraps(fn)
    def wrapper(self, *args):
        from gene_finder.inference.pipeline import _empty_scores

        dl = MagicMock()
        dl.return_value = []

        def _score(pipe, orf_data, sequences, _progress, valid_len=None):
            batches = dl.return_value
            if not batches:
                return _empty_scores()
            logits = torch.cat([pipe.model(x_start=b["x_start"].long()) for b in batches]).float()
            cat = lambda k: [v for b in batches for v in b[k]]  # noqa: E731
            return (
                logits,
                np.asarray(cat("position"), dtype=np.int64).reshape(-1, 2),
                np.asarray(cat("index"), dtype=np.int64),
                np.asarray(cat("strand"), dtype=np.int8),
                np.asarray(cat("frame"), dtype=np.int8),
                len(logits),
            )

        with patch.object(GenePredictionPipeline, "_score_single_pass", _score):
            return fn(self, dl, *args)

    return wrapper


def _stub_load_model(self):
    """Replace _load_model to avoid checkpoint I/O and GPU setup."""
    self.model = _DummyModel()
    self.model.eval()
    self.model.to(self.device)
    first_param = next(self.model.parameters(), None)
    self.model_device = first_param.device if first_param is not None else self.device
    self.model_dtype = first_param.dtype if first_param is not None else torch.float32
    self.amp_dtype = None
    self.amp_enabled = False


def _make_cpu_config(**overrides):
    """Return an InferenceConfig configured for CPU-only testing."""
    defaults = dict(
        device="cpu",
        batch_size=4,
        tqdm_bar=False,
        precision="fp32",
        orf_valid_length=None,
        # These unit tests exercise the raw scoring path; post-processing is on by
        # default, so disable it here and let the post-proc-specific tests opt in explicitly.
        wis_enabled=False,
        length_threshold_enabled=False,
    )
    defaults.update(overrides)
    return InferenceConfig(**defaults)


# ---------------------------------------------------------------------------
# Tests: load_sequences_from_fasta
# ---------------------------------------------------------------------------


class TestLoadSequencesFromFasta(unittest.TestCase):
    def _load(self, text: str):
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            path = f"{d}/x.fasta"
            with open(path, "w") as f:
                f.write(text)
            return load_sequences_from_fasta(path)

    def test_loads_sequences(self):
        """Return (sequences, names) tuple from FASTA records."""
        sequences, names = self._load(">acc_1 desc\nATG\nCCC\n>acc_2\nGGGAAA\n")
        self.assertEqual(sequences, ["ATGCCC", "GGGAAA"])
        self.assertEqual(names, ["acc_1", "acc_2"])

    def test_empty_fasta_returns_empty_list(self):
        """An empty FASTA file returns empty lists."""
        with self.assertLogs("gene_finder.inference.fasta_io", "WARNING"):
            sequences, names = self._load("")
        self.assertEqual(sequences, [])
        self.assertEqual(names, [])


# ---------------------------------------------------------------------------
# Tests: InferenceConfig
# ---------------------------------------------------------------------------


class TestInferenceConfig(unittest.TestCase):
    def test_default_config_creation(self):
        cfg = InferenceConfig()
        self.assertIsNotNone(cfg.ckpt_path)
        self.assertIsNotNone(cfg.device)
        self.assertEqual(cfg.model_name, "GeneModel")

    def test_orf_valid_length_validation(self):
        # min must be positive
        with self.assertRaises(ValueError):
            InferenceConfig(orf_valid_length=(0, 100))
        # max must exceed min
        with self.assertRaises(ValueError):
            InferenceConfig(orf_valid_length=(200, 100))

    def test_custom_fields(self):
        cfg = InferenceConfig(
            ckpt_path="/tmp/test.pt",
            batch_size=32,
            precision="fp32",
        )
        self.assertEqual(cfg.ckpt_path, "/tmp/test.pt")
        self.assertEqual(cfg.batch_size, 32)
        self.assertEqual(cfg.precision, "fp32")


# ---------------------------------------------------------------------------
# Tests: GenePredictionPipeline.__init__
# ---------------------------------------------------------------------------


class TestPipelineInit(unittest.TestCase):
    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    def test_default_config_applied(self):
        cfg = _make_cpu_config()
        pipe = GenePredictionPipeline(cfg=cfg)
        self.assertEqual(pipe.device, torch.device("cpu"))
        self.assertIsNotNone(pipe.model)

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    def test_kwargs_override_config(self):
        cfg = _make_cpu_config()
        pipe = GenePredictionPipeline(cfg=cfg, tqdm_bar=True)
        self.assertTrue(pipe.cfg.tqdm_bar)

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    def test_unknown_kwarg_raises(self):
        cfg = _make_cpu_config()
        with self.assertRaises(ValueError) as ctx:
            GenePredictionPipeline(cfg=cfg, totally_bogus=42)
        self.assertIn("totally_bogus", str(ctx.exception))

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    def test_device_string_coerced_to_torch_device(self):
        cfg = _make_cpu_config(device="cpu")
        pipe = GenePredictionPipeline(cfg=cfg)
        self.assertIsInstance(pipe.device, torch.device)
        self.assertEqual(pipe.device.type, "cpu")

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    def test_device_already_torch_device(self):
        cfg = _make_cpu_config()
        cfg.device = torch.device("cpu")
        pipe = GenePredictionPipeline(cfg=cfg)
        self.assertEqual(pipe.device, torch.device("cpu"))

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    def test_device_id_defaults_to_zero_for_cpu(self):
        cfg = _make_cpu_config()
        pipe = GenePredictionPipeline(cfg=cfg)
        self.assertEqual(pipe.device_id, 0)


# ---------------------------------------------------------------------------
# Tests: _load_model (with mocked torch.load; the class comes from checkpoint_loader.get_model_class)
# ---------------------------------------------------------------------------


class TestLoadModel(unittest.TestCase):
    def _make_checkpoint(self, key="model_state_dict"):
        """Build a minimal checkpoint dict."""
        return {
            key: {},
            "config": {
                "model": {
                    "name": "GeneModel",
                    "params": {"upstream_bp": 90},
                }
            },
        }

    @patch(f"{MODULE}.fuse_bn_recursively", side_effect=lambda m: m)
    @patch("gene_finder.inference.checkpoint_loader.get_model_class")
    @patch("torch.load")
    def test_load_model_state_dict_key(self, mock_load, mock_get_cls, mock_fuse):
        """_load_model with 'model_state_dict' key."""
        mock_load.return_value = self._make_checkpoint("model_state_dict")
        mock_get_cls.return_value = _DummyModel

        cfg = _make_cpu_config()
        pipe = GenePredictionPipeline.__new__(GenePredictionPipeline)
        pipe.cfg = cfg
        pipe.device = torch.device("cpu")
        pipe.device_id = 0
        pipe._load_model()

        mock_load.assert_called_once()
        self.assertIsNotNone(pipe.model)

    @patch(f"{MODULE}.fuse_bn_recursively", side_effect=lambda m: m)
    @patch("gene_finder.inference.checkpoint_loader.get_model_class")
    @patch("torch.load")
    def test_load_model_missing_params_raises(self, mock_load, mock_get_cls, mock_fuse):
        """_load_model raises when checkpoint has no model params."""
        mock_load.return_value = {
            "model_state_dict": {},
            "config": {"model": {}},
        }
        mock_get_cls.return_value = _DummyModel

        cfg = _make_cpu_config()
        pipe = GenePredictionPipeline.__new__(GenePredictionPipeline)
        pipe.cfg = cfg
        pipe.device = torch.device("cpu")
        pipe.device_id = 0

        with self.assertRaises(ValueError) as ctx:
            pipe._load_model()
        self.assertIn("missing model config", str(ctx.exception).lower())

    @patch(f"{MODULE}.fuse_bn_recursively", side_effect=lambda m: m)
    @patch("gene_finder.inference.checkpoint_loader.get_model_class")
    @patch("torch.load")
    def test_load_model_bare_state_dict(self, mock_load, mock_get_cls, mock_fuse):
        """_load_model with bare state_dict (no config wrapper) raises."""
        mock_load.return_value = {"head.weight": torch.randn(2, 4)}
        mock_get_cls.return_value = _DummyModel

        cfg = _make_cpu_config()
        pipe = GenePredictionPipeline.__new__(GenePredictionPipeline)
        pipe.cfg = cfg
        pipe.device = torch.device("cpu")
        pipe.device_id = 0

        with self.assertRaises(ValueError):
            pipe._load_model()


# ---------------------------------------------------------------------------
# Tests: _setup_optimizations (CPU path)
# ---------------------------------------------------------------------------


class TestSetupOptimizations(unittest.TestCase):
    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    def test_cpu_skips_cuda_optimizations(self):
        """On CPU, _setup_optimizations is a no-op (no CUDA calls)."""
        cfg = _make_cpu_config()
        pipe = GenePredictionPipeline(cfg=cfg)
        # If we got here without error, CUDA paths were not executed
        self.assertEqual(pipe.model_device.type, "cpu")


# ---------------------------------------------------------------------------
# Tests: predict (full pipeline flow with mocks)
# ---------------------------------------------------------------------------


class TestPredict(unittest.TestCase):
    def _make_orf_data(self, n=4):
        """Return synthetic orf_data array: (N, 4) with [seq_idx, start, stop, strand]."""
        data = np.zeros((n, 4), dtype=np.int32)
        for i in range(n):
            data[i] = [0, i * 30, (i + 1) * 30, 1 if i % 2 == 0 else -1]
        return data

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    @patch(f"{MODULE}.load_sequences_from_fasta")
    def test_predict_empty_fasta(self, mock_load_seq):
        """Empty FASTA returns empty PredictionOutput."""
        mock_load_seq.return_value = ([], [])
        cfg = _make_cpu_config()
        pipe = GenePredictionPipeline(cfg=cfg)
        pipe.predicted_genetic_code = 4  # left over from a previous file on a reused pipeline
        result = pipe.predict("empty.fasta")
        self.assertIsInstance(result, PredictionOutput)
        self.assertTrue(result.is_empty())
        self.assertIsNone(pipe.predicted_genetic_code)  # not the previous file's table
        self.assertEqual(
            pipe.resolved_genetic_code, 11 if cfg.genetic_code in ("contig", "file") else int(cfg.genetic_code)
        )

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    @patch(f"{MODULE}.load_sequences_from_fasta")
    @patch(f"{MODULE}.GenePredictionPipeline._extract_all_orfs")
    def test_predict_no_orfs(self, mock_extract, mock_load_seq):
        """When ORF extraction finds nothing, returns empty."""
        mock_load_seq.return_value = (["AAAAAAA"], ["seq_0"])
        mock_extract.return_value = np.empty((0, 4), dtype=np.int32)

        cfg = _make_cpu_config()
        pipe = GenePredictionPipeline(cfg=cfg)
        result = pipe.predict("genome.fasta")

        self.assertIsInstance(result, PredictionOutput)
        self.assertTrue(result.is_empty())

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    @patch(f"{MODULE}.load_sequences_from_fasta")
    @patch(f"{MODULE}.GenePredictionPipeline._extract_all_orfs")
    @_scored_batches
    def test_predict_happy_path(self, fake_batches, mock_extract, mock_load_seq):
        """Full predict flow returns correct PredictionOutput."""
        mock_load_seq.return_value = (["ATGAAATGA" * 20], ["seq_0"])

        orf_data = np.array(
            [
                [0, 0, 60, 1],
                [0, 30, 90, -1],
            ],
            dtype=np.int32,
        )
        mock_extract.return_value = orf_data

        # Build a fake batch
        batch = {
            "x_up": torch.zeros(2, 10, dtype=torch.long),
            "x_start": torch.zeros(2, 5, dtype=torch.long),
            "x_end": torch.zeros(2, 5, dtype=torch.long),
            "x_down": torch.zeros(2, 10, dtype=torch.long),
            "position": [(0, 60), (30, 90)],
            "index": [0, 0],
            "strand": [1, -1],
            "frame": [0, 3],
        }
        fake_batches.return_value = [batch]

        cfg = _make_cpu_config()
        pipe = GenePredictionPipeline(cfg=cfg)
        result = pipe.predict("genome.fasta")

        self.assertIsInstance(result, PredictionOutput)
        self.assertEqual(len(result), 2)
        self.assertEqual(result.logits.shape, (2, 2))
        np.testing.assert_array_equal(result.strands, [1, -1])
        np.testing.assert_array_equal(result.sequence_ids, [0, 0])

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    @patch(f"{MODULE}.load_sequences_from_fasta")
    @patch(f"{MODULE}.GenePredictionPipeline._extract_all_orfs")
    @_scored_batches
    def test_predict_multiple_batches(self, fake_batches, mock_extract, mock_load_seq):
        """Predict aggregates results across multiple batches correctly."""
        mock_load_seq.return_value = (["ATGAAATGA" * 30], ["seq_0"])

        orf_data = np.array(
            [
                [0, 0, 30, 1],
                [0, 30, 60, 1],
                [0, 60, 90, -1],
            ],
            dtype=np.int32,
        )
        mock_extract.return_value = orf_data

        batch1 = {
            "x_up": torch.zeros(2, 10, dtype=torch.long),
            "x_start": torch.zeros(2, 5, dtype=torch.long),
            "x_end": torch.zeros(2, 5, dtype=torch.long),
            "x_down": torch.zeros(2, 10, dtype=torch.long),
            "position": [(0, 30), (30, 60)],
            "index": [0, 0],
            "strand": [1, 1],
            "frame": [0, 0],
        }
        batch2 = {
            "x_up": torch.zeros(1, 10, dtype=torch.long),
            "x_start": torch.zeros(1, 5, dtype=torch.long),
            "x_end": torch.zeros(1, 5, dtype=torch.long),
            "x_down": torch.zeros(1, 10, dtype=torch.long),
            "position": [(60, 90)],
            "index": [0],
            "strand": [-1],
            "frame": [3],
        }
        fake_batches.return_value = [batch1, batch2]

        cfg = _make_cpu_config()
        pipe = GenePredictionPipeline(cfg=cfg)
        result = pipe.predict("genome.fasta")

        self.assertEqual(len(result), 3)
        self.assertEqual(result.logits.shape, (3, 2))

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    @patch(f"{MODULE}.load_sequences_from_fasta")
    @patch(f"{MODULE}.GenePredictionPipeline._extract_all_orfs")
    @_scored_batches
    def test_predict_empty_scores_returns_empty(self, fake_batches, mock_extract, mock_load_seq):
        """An empty scoring result returns an empty PredictionOutput."""
        mock_load_seq.return_value = (["ATGATGATG" * 10], ["seq_0"])
        orf_data = np.array([[0, 0, 30, 1]], dtype=np.int32)
        mock_extract.return_value = orf_data

        fake_batches.return_value = []

        cfg = _make_cpu_config()
        pipe = GenePredictionPipeline(cfg=cfg)
        result = pipe.predict("genome.fasta")

        self.assertIsInstance(result, PredictionOutput)
        self.assertTrue(result.is_empty())

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    @patch(f"{MODULE}.load_sequences_from_fasta")
    @patch(f"{MODULE}.GenePredictionPipeline._extract_all_orfs")
    def test_predict_invalid_orf_columns_raises(self, mock_extract, mock_load_seq):
        """3-column orf_data raises ValueError downstream (no explicit shape check)."""
        mock_load_seq.return_value = (["ATGATGATG"], ["seq_0"])
        # 3-column rows: the (n, 4) reshape fails
        mock_extract.return_value = np.array([[0, 0, 30]], dtype=np.int32)

        cfg = _make_cpu_config()
        pipe = GenePredictionPipeline(cfg=cfg)

        with self.assertRaisesRegex(ValueError, "reshape"):  # numpy's (n, 4) unpack of the 3-column rows
            pipe.predict("genome.fasta")

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    @patch(f"{MODULE}.load_sequences_from_fasta")
    @patch(f"{MODULE}.GenePredictionPipeline._extract_all_orfs")
    @_scored_batches
    def test_predict_invalid_strand_logged_debug(self, fake_batches, mock_extract, mock_load_seq):
        """orf_data with strand not in {1, -1} is logged at debug level (not raised)."""
        mock_load_seq.return_value = (["ATGATGATG" * 20], ["seq_0"])
        mock_extract.return_value = np.array([[0, 0, 90, 2]], dtype=np.int32)  # strand=2 invalid
        fake_batches.return_value = [
            {"x_start": torch.zeros(1, 5), "position": [(0, 90)], "index": [0], "strand": [2], "frame": [0]}
        ]

        cfg = _make_cpu_config()
        pipe = GenePredictionPipeline(cfg=cfg)

        with self.assertLogs(MODULE, level="DEBUG") as cm:
            result = pipe.predict("genome.fasta")  # logged, not raised
        self.assertTrue(any("Invalid strand values found" in m for m in cm.output), cm.output)
        self.assertIsInstance(result, PredictionOutput)
        self.assertEqual(len(result), 1)

    def test_reranker_cannot_resurrect_argmax_losers(self):
        """The GBM re-ranker must never undo the per-stop argmax (C++ parity).

        ``_apply_reranker`` rewrites every row it is handed, so the argmax must have *dropped*
        the losers, not masked them: masked non-winners would come back with real scores and
        compete in WIS, moving starts and emitting two calls for the same biological stop at wider
        overlap budgets.
        """

        class _GreedyReranker:
            """Hostile stub: scores every candidate it is given at 0.99."""

            def rescore(self, coords, nn_scores, seq, device=None, table=11):
                return np.full(len(nn_scores), 0.99, dtype=np.float32)

        # Three competing starts on one biological stop (+ strand, stop=900) plus one other gene.
        logits = torch.tensor(
            [[0.0, 3.0], [0.0, 1.0], [0.0, 0.5], [0.0, 2.5]],
            dtype=torch.float32,
        )
        po = PredictionOutput(
            logits=logits,
            positions=[(300, 900), (450, 900), (600, 900), (1000, 1500)],
            sequence_ids=[0, 0, 0, 0],
            strands=[1, 1, 1, 1],
            frames=[0, 0, 0, 0],
            sequence_names=np.array(["seq_0"] * 4, dtype=object),
            confidence_threshold=0.0,
        )
        compacted = po.filter_most_probable_by_stop(compact=True)
        self.assertEqual(len(compacted), 2)  # one winner per biological stop

        pipe = GenePredictionPipeline.__new__(GenePredictionPipeline)
        pipe.cfg = _make_cpu_config(auto_gbm=False)
        pipe.device = torch.device("cpu")
        pipe.reranker = _GreedyReranker()

        out = pipe._apply_reranker(compacted, ["A" * 2000])

        # Still one row per biological stop - the losers are gone, not merely low-scoring.
        self.assertEqual(len(out), 2)
        bio_stops = [
            (int(sid), int(st), int(b) if st == 1 else int(a))
            for (a, b), sid, st in zip(out.positions, out.sequence_ids, out.strands)
        ]
        self.assertEqual(len(bio_stops), len(set(bio_stops)))

        # And the re-ranker did not move the start the argmax chose.
        self.assertEqual({(int(a), int(b)) for a, b in out.positions}, {(300, 900), (1000, 1500)})

    def test_reranker_guard_rejects_competing_starts(self):
        """The guard fires when the re-ranker is handed two starts for one biological stop."""
        pos = np.array([[300, 900], [450, 900]], dtype=np.int64)
        seqids = np.array([0, 0], dtype=np.int64)
        strands = np.array([1, 1], dtype=np.int64)
        with self.assertRaises(RuntimeError) as ctx:
            GenePredictionPipeline._assert_one_row_per_stop(pos, seqids, strands)
        self.assertIn("per-stop argmax survivors", str(ctx.exception))

    def test_reranker_guard_accepts_argmax_survivors(self):
        """The guard passes on distinct stops, including the reverse-strand grouping rule.

        On the reverse strand the biological stop is the LOW coordinate, so two reverse ORFs
        sharing forward_start collide while two sharing forward_stop do not.
        """
        # Distinct stops on both strands: no collision.
        GenePredictionPipeline._assert_one_row_per_stop(
            np.array([[300, 900], [1000, 1500], [2000, 2600]], dtype=np.int64),
            np.array([0, 0, 1], dtype=np.int64),
            np.array([1, -1, 1], dtype=np.int64),
        )
        # Same forward_stop on the reverse strand is NOT a collision (stop is forward_start there).
        GenePredictionPipeline._assert_one_row_per_stop(
            np.array([[300, 900], [400, 900]], dtype=np.int64),
            np.array([0, 0], dtype=np.int64),
            np.array([-1, -1], dtype=np.int64),
        )
        # ...but the same forward_start on the reverse strand is.
        with self.assertRaises(RuntimeError):
            GenePredictionPipeline._assert_one_row_per_stop(
                np.array([[300, 900], [300, 1200]], dtype=np.int64),
                np.array([0, 0], dtype=np.int64),
                np.array([-1, -1], dtype=np.int64),
            )

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    @patch(f"{MODULE}.load_sequences_from_fasta")
    @patch(f"{MODULE}.GenePredictionPipeline._extract_all_orfs")
    @_scored_batches
    def test_predict_argmax_compacts_for_cpp_parity(self, fake_batches, mock_extract, mock_load_seq):
        """The pipeline must request the compacting argmax (compact=True), as C++ keeps only per-stop winners."""
        mock_load_seq.return_value = (["ATGAAATGA" * 20], ["seq_0"])
        mock_extract.return_value = np.array([[0, 0, 60, 1]], dtype=np.int32)
        fake_batches.return_value = [
            {
                "x_up": torch.zeros(1, 10, dtype=torch.long),
                "x_start": torch.zeros(1, 5, dtype=torch.long),
                "x_end": torch.zeros(1, 5, dtype=torch.long),
                "x_down": torch.zeros(1, 10, dtype=torch.long),
                "position": [(0, 60)],
                "index": [0],
                "strand": [1],
                "frame": [0],
            }
        ]
        pipe = GenePredictionPipeline(cfg=_make_cpu_config(max_score_per_stop_frame=True))
        with patch.object(PredictionOutput, "filter_most_probable_by_stop") as mock_filter:
            mock_filter.return_value = PredictionOutput()
            pipe.predict("genome.fasta")
            mock_filter.assert_called_once_with(compact=True)

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    @patch(f"{MODULE}.load_sequences_from_fasta")
    @patch(f"{MODULE}.GenePredictionPipeline._extract_all_orfs")
    @_scored_batches
    def test_predict_max_score_per_stop_frame_applied(self, fake_batches, mock_extract, mock_load_seq):
        """When max_score_per_stop_frame is True, filter_most_probable_by_stop is called."""
        mock_load_seq.return_value = (["ATGAAATGA" * 20], ["seq_0"])
        orf_data = np.array([[0, 0, 60, 1]], dtype=np.int32)
        mock_extract.return_value = orf_data

        batch = {
            "x_up": torch.zeros(1, 10, dtype=torch.long),
            "x_start": torch.zeros(1, 5, dtype=torch.long),
            "x_end": torch.zeros(1, 5, dtype=torch.long),
            "x_down": torch.zeros(1, 10, dtype=torch.long),
            "position": [(0, 60)],
            "index": [0],
            "strand": [1],
            "frame": [0],
        }
        fake_batches.return_value = [batch]

        cfg = _make_cpu_config(max_score_per_stop_frame=True)
        pipe = GenePredictionPipeline(cfg=cfg)

        with patch.object(PredictionOutput, "filter_most_probable_by_stop") as mock_filter:
            mock_filter.return_value = PredictionOutput()
            pipe.predict("genome.fasta")
            mock_filter.assert_called_once()

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    @patch(f"{MODULE}.load_sequences_from_fasta")
    @patch(f"{MODULE}.GenePredictionPipeline._extract_all_orfs")
    @_scored_batches
    def test_predict_argmax_runs_under_wis_when_opted_in(self, fake_batches, mock_extract, mock_load_seq):
        """With wis_enabled=True and keep_argmax_with_wis=True, the argmax still runs (before WIS)."""
        mock_load_seq.return_value = (["ATGAAATGA" * 20], ["seq_0"])
        orf_data = np.array([[0, 0, 60, 1]], dtype=np.int32)
        mock_extract.return_value = orf_data

        batch = {
            "x_up": torch.zeros(1, 10, dtype=torch.long),
            "x_start": torch.zeros(1, 5, dtype=torch.long),
            "x_end": torch.zeros(1, 5, dtype=torch.long),
            "x_down": torch.zeros(1, 10, dtype=torch.long),
            "position": [(0, 60)],
            "index": [0],
            "strand": [1],
            "frame": [0],
        }
        fake_batches.return_value = [batch]

        cfg = _make_cpu_config(wis_enabled=True, keep_argmax_with_wis=True)
        self.assertTrue(cfg.max_score_per_stop_frame)  # not force-disabled by WIS
        pipe = GenePredictionPipeline(cfg=cfg)

        with patch.object(PredictionOutput, "filter_most_probable_by_stop") as mock_filter:
            mock_filter.return_value = PredictionOutput()
            pipe.predict("genome.fasta")
            mock_filter.assert_called_once()

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    @patch(f"{MODULE}.load_sequences_from_fasta")
    @patch(f"{MODULE}.GenePredictionPipeline._extract_all_orfs")
    @_scored_batches
    def test_predict_no_filter_when_disabled(self, fake_batches, mock_extract, mock_load_seq):
        """When max_score_per_stop_frame is False, filter is not called."""
        mock_load_seq.return_value = (["ATGAAATGA" * 20], ["seq_0"])
        orf_data = np.array([[0, 0, 60, 1]], dtype=np.int32)
        mock_extract.return_value = orf_data

        batch = {
            "x_up": torch.zeros(1, 10, dtype=torch.long),
            "x_start": torch.zeros(1, 5, dtype=torch.long),
            "x_end": torch.zeros(1, 5, dtype=torch.long),
            "x_down": torch.zeros(1, 10, dtype=torch.long),
            "position": [(0, 60)],
            "index": [0],
            "strand": [1],
            "frame": [0],
        }
        fake_batches.return_value = [batch]

        cfg = _make_cpu_config(max_score_per_stop_frame=False)
        pipe = GenePredictionPipeline(cfg=cfg)
        result = pipe.predict("genome.fasta")

        self.assertEqual(len(result), 1)


# ---------------------------------------------------------------------------
# Tests: GBM re-ranker post-processing
# ---------------------------------------------------------------------------


class _FixedReranker:
    """Stub re-ranker: every candidate it is handed comes back at ``score``."""

    def __init__(self, score):
        self.score = score
        self.calls = 0

    def rescore(self, coords, nn_scores, seq, device=None, table=11):
        self.calls += 1
        return np.full(len(nn_scores), self.score, dtype=np.float32)


class TestRerankerPostProcessing(unittest.TestCase):
    """Bin-set choice and the final gate around the GBM re-ranker."""

    def _pipe(self, reranker, sequences, **cfg):
        pipe = GenePredictionPipeline.__new__(GenePredictionPipeline)
        pipe.cfg = _make_cpu_config(**cfg)
        pipe.device = torch.device("cpu")
        pipe.reranker = reranker
        pipe.threshold = 0.5 if pipe.cfg.threshold is None else pipe.cfg.threshold
        # one 600 bp candidate per contig, cl1 P(gene) = 0.9
        n = len(sequences)
        logit = float(np.log(0.9 / 0.1))
        scored = (
            torch.tensor([[0.0, logit]] * n, dtype=torch.float32),
            [(1000, 1600)] * n,
            list(range(n)),
            [1] * n,
            [0] * n,
            n,
        )
        pipe.score_candidates = lambda seqs, progress_callback=None: scored
        return pipe

    def _predict(self, pipe, sequences):
        with patch(
            f"{MODULE}.load_sequences_from_fasta", return_value=(sequences, [f"c{i}" for i in range(len(sequences))])
        ):
            return pipe.predict("genome.fasta")

    def test_gbm_bins_only_on_reranked_contigs(self):
        """A contig the GBM skips (< auto_gbm_min_len) keeps the cl1 score and is gated by the plain bins."""
        seqs = ["A" * 200_000, "A" * 50_000]  # long: re-ranked; short: skipped by auto_gbm
        rk = _FixedReranker(0.15)
        pipe = self._pipe(
            rk,
            seqs,
            length_threshold_enabled=True,
            length_threshold_bins=[(None, 0.95)],  # plain: drops cl1 0.9
            length_threshold_bins_gbm=[(None, 0.10)],  # GBM: keeps re-ranked 0.15
        )
        out = self._predict(pipe, seqs)
        self.assertEqual(rk.calls, 1)
        self.assertEqual(list(out.sequence_names), ["c0"])

    def test_gbm_tuning_rule_mismatch_warns(self):
        """GBM bins tuned with another auto_gbm rule than the runtime one -> a warning."""
        from gene_finder.inference.thresholds_sidecar import gbm_tuning_rule

        seqs = ["A" * 200_000]
        kw = dict(length_threshold_enabled=True, length_threshold_bins_gbm=[(None, 0.10)])
        pipe = self._pipe(_FixedReranker(0.15), seqs, gbm_tuning=gbm_tuning_rule(100_000), **kw)
        with self.assertNoLogs(f"{MODULE}", level="WARNING"):
            pipe._check_gbm_tuning()
        pipe = self._pipe(_FixedReranker(0.15), seqs, gbm_tuning=gbm_tuning_rule(100_000), auto_gbm=False, **kw)
        with self.assertLogs(f"{MODULE}", level="WARNING") as cm:
            pipe._check_gbm_tuning()
        self.assertIn("every contig", cm.output[0])
        pipe = self._pipe(_FixedReranker(0.15), seqs, auto_gbm_min_len=5, **kw)  # no gbm_tuning record: unknown rule
        with self.assertNoLogs(f"{MODULE}", level="WARNING"):
            pipe._check_gbm_tuning()

    def test_plain_bins_everywhere_without_gbm_bins(self):
        seqs = ["A" * 200_000, "A" * 50_000]
        pipe = self._pipe(
            _FixedReranker(0.15), seqs, length_threshold_enabled=True, length_threshold_bins=[(None, 0.10)]
        )
        self.assertEqual(len(self._predict(pipe, seqs)), 2)

    def test_scalar_threshold_drops_rows_reranked_below_it(self):
        """--threshold mode: a call the re-ranker scores below the threshold is not emitted."""
        seqs = ["A" * 200_000]
        pipe = self._pipe(_FixedReranker(0.2), seqs, threshold=0.5)
        self.assertEqual(len(self._predict(pipe, seqs)), 0)
        pipe = self._pipe(_FixedReranker(0.7), seqs, threshold=0.5)
        self.assertEqual(len(self._predict(pipe, seqs)), 1)


# ---------------------------------------------------------------------------
# Tests: predict result validation
# ---------------------------------------------------------------------------


class TestPredictResultValidation(unittest.TestCase):
    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    @patch(f"{MODULE}.load_sequences_from_fasta")
    @patch(f"{MODULE}.GenePredictionPipeline._extract_all_orfs")
    @_scored_batches
    def test_result_arrays_consistent(self, fake_batches, mock_extract, mock_load_seq):
        """All result arrays have the same length."""
        mock_load_seq.return_value = (["ATGAAATGA" * 20], ["seq_0"])
        n_orfs = 5
        orf_data = np.array([[0, i * 10, (i + 1) * 10, 1] for i in range(n_orfs)], dtype=np.int32)
        mock_extract.return_value = orf_data

        batch = {
            "x_up": torch.zeros(n_orfs, 10, dtype=torch.long),
            "x_start": torch.zeros(n_orfs, 5, dtype=torch.long),
            "x_end": torch.zeros(n_orfs, 5, dtype=torch.long),
            "x_down": torch.zeros(n_orfs, 10, dtype=torch.long),
            "position": [(i * 10, (i + 1) * 10) for i in range(n_orfs)],
            "index": [0] * n_orfs,
            "strand": [1] * n_orfs,
            "frame": [0] * n_orfs,
        }
        fake_batches.return_value = [batch]

        cfg = _make_cpu_config(max_score_per_stop_frame=False)
        pipe = GenePredictionPipeline(cfg=cfg)
        result = pipe.predict("genome.fasta")

        self.assertEqual(len(result), n_orfs)
        self.assertEqual(result.logits.shape[0], n_orfs)
        self.assertEqual(len(result.positions), n_orfs)
        self.assertEqual(len(result.sequence_ids), n_orfs)
        self.assertEqual(len(result.strands), n_orfs)
        self.assertEqual(len(result.frames), n_orfs)

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    @patch(f"{MODULE}.load_sequences_from_fasta")
    @patch(f"{MODULE}.GenePredictionPipeline._extract_all_orfs")
    @_scored_batches
    def test_predict_returns_prediction_output_with_config(self, fake_batches, mock_extract, mock_load_seq):
        """PredictionOutput.config is set to the pipeline config."""
        mock_load_seq.return_value = (["ATGAAATGA" * 20], ["seq_0"])
        orf_data = np.array([[0, 0, 60, 1]], dtype=np.int32)
        mock_extract.return_value = orf_data

        batch = {
            "x_up": torch.zeros(1, 10, dtype=torch.long),
            "x_start": torch.zeros(1, 5, dtype=torch.long),
            "x_end": torch.zeros(1, 5, dtype=torch.long),
            "x_down": torch.zeros(1, 10, dtype=torch.long),
            "position": [(0, 60)],
            "index": [0],
            "strand": [1],
            "frame": [0],
        }
        fake_batches.return_value = [batch]

        cfg = _make_cpu_config(max_score_per_stop_frame=False)
        pipe = GenePredictionPipeline(cfg=cfg)
        result = pipe.predict("genome.fasta")

        self.assertIs(result.config, pipe.cfg)


# ---------------------------------------------------------------------------
# Tests: tqdm_bar logging branches
# ---------------------------------------------------------------------------


class TestTqdmBarLogging(unittest.TestCase):
    """Cover the logging branches that only fire when tqdm_bar=True."""

    def _make_single_batch(self):
        return {
            "x_up": torch.zeros(1, 10, dtype=torch.long),
            "x_start": torch.zeros(1, 5, dtype=torch.long),
            "x_end": torch.zeros(1, 5, dtype=torch.long),
            "x_down": torch.zeros(1, 10, dtype=torch.long),
            "position": [(0, 60)],
            "index": [0],
            "strand": [1],
            "frame": [0],
        }

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    @patch(f"{MODULE}.load_sequences_from_fasta")
    @patch(f"{MODULE}.GenePredictionPipeline._extract_all_orfs")
    @_scored_batches
    def test_tqdm_bar_enables_logging(self, fake_batches, mock_extract, mock_load_seq):
        """When tqdm_bar=True, the timing log lines execute."""
        mock_load_seq.return_value = (["ATGAAATGA" * 20], ["seq_0"])
        orf_data = np.array([[0, 0, 60, 1]], dtype=np.int32)
        mock_extract.return_value = orf_data

        fake_batches.return_value = [self._make_single_batch()]

        cfg = _make_cpu_config(tqdm_bar=True, max_score_per_stop_frame=False)
        pipe = GenePredictionPipeline(cfg=cfg)

        with patch(f"{MODULE}.logger") as mock_logger:
            pipe.predict("genome.fasta")

        # ORF extraction and total-time lines are logged
        info_calls = [str(c) for c in mock_logger.info.call_args_list]
        combined = " ".join(info_calls)
        self.assertIn("ORF extraction", combined)
        self.assertIn("Total pipeline time", combined)

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    @patch(f"{MODULE}.load_sequences_from_fasta")
    @patch(f"{MODULE}.GenePredictionPipeline._extract_all_orfs")
    @_scored_batches
    def test_tqdm_bar_disabled_skips_logging(self, fake_batches, mock_extract, mock_load_seq):
        """When tqdm_bar=False, timing logs are skipped."""
        mock_load_seq.return_value = (["ATGAAATGA" * 20], ["seq_0"])
        orf_data = np.array([[0, 0, 60, 1]], dtype=np.int32)
        mock_extract.return_value = orf_data

        fake_batches.return_value = [self._make_single_batch()]

        cfg = _make_cpu_config(tqdm_bar=False, max_score_per_stop_frame=False)
        pipe = GenePredictionPipeline(cfg=cfg)

        with patch(f"{MODULE}.logger") as mock_logger:
            pipe.predict("genome.fasta")

        # The timing summary is logged only with tqdm_bar on
        info_calls = [str(c) for c in mock_logger.info.call_args_list]
        combined = " ".join(info_calls)
        self.assertNotIn("Total pipeline time", combined)


# ---------------------------------------------------------------------------
# Tests: _setup_gpu (CUDA-specific, mocked)
# ---------------------------------------------------------------------------


class TestSetupGpu(unittest.TestCase):
    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    def test_setup_gpu_called_for_cuda_device(self):
        """_setup_gpu is called when model_device is cuda."""
        cfg = _make_cpu_config()
        pipe = GenePredictionPipeline(cfg=cfg)
        # Force CUDA-like device for testing the branch
        pipe.model_device = MagicMock()
        pipe.model_device.type = "cuda"
        pipe.cfg.use_tensor_cores = True

        with patch.object(pipe, "_setup_gpu") as mock_setup_gpu:
            pipe._setup_optimizations()
            mock_setup_gpu.assert_called_once()


# ---------------------------------------------------------------------------
# Tests: _extract_all_orfs (mocked at CuPy level)
# ---------------------------------------------------------------------------


class TestExtractAllOrfs(unittest.TestCase):
    """Test _extract_all_orfs with mocked CuPy and ORFFinder."""

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    @patch(f"{MODULE}.cp")
    @patch(f"{MODULE}.ORFFinder")
    def test_extract_no_orfs_returns_empty(self, mock_orf_cls, mock_cp):
        """When ORFFinder returns empty results, returns (0, 4) array."""
        cfg = _make_cpu_config()
        pipe = GenePredictionPipeline(cfg=cfg)

        # Mock ORFFinder to return empty results
        mock_finder = MagicMock()
        mock_orf_cls.return_value = mock_finder

        mock_starts_fwd = MagicMock()
        mock_starts_fwd.size = 0
        mock_stops_fwd = MagicMock()

        mock_starts_rev = MagicMock()
        mock_starts_rev.size = 0
        mock_stops_rev = MagicMock()

        mock_fwd = MagicMock()
        mock_fwd.starts = mock_starts_fwd
        mock_fwd.stops = mock_stops_fwd

        mock_rev = MagicMock()
        mock_rev.starts = mock_starts_rev
        mock_rev.stops = mock_stops_rev

        mock_result = MagicMock()
        mock_result.forward = mock_fwd
        mock_result.reverse = mock_rev
        mock_finder.find.return_value = mock_result

        result = pipe._extract_all_orfs(["AAAA"])

        self.assertEqual(result.shape, (0, 4))
        self.assertEqual(result.dtype, np.int32)


# ---------------------------------------------------------------------------
# Tests: model_name fallback
# ---------------------------------------------------------------------------


class TestModelNameFallback(unittest.TestCase):
    @patch(f"{MODULE}.fuse_bn_recursively", side_effect=lambda m: m)
    @patch("gene_finder.inference.checkpoint_loader.get_model_class")
    @patch("torch.load")
    def test_model_name_from_config(self, mock_load, mock_get_cls, mock_fuse):
        """When checkpoint config specifies model name, it is used."""
        mock_load.return_value = {
            "model_state_dict": {},
            "config": {"model": {"name": "CustomModel", "params": {"foo": 1}}},
        }
        mock_get_cls.return_value = _DummyModel

        cfg = _make_cpu_config()
        pipe = GenePredictionPipeline.__new__(GenePredictionPipeline)
        pipe.cfg = cfg
        pipe.device = torch.device("cpu")
        pipe.device_id = 0
        pipe._load_model()

        mock_get_cls.assert_called_once_with("CustomModel")

    @patch(f"{MODULE}.fuse_bn_recursively", side_effect=lambda m: m)
    @patch("gene_finder.inference.checkpoint_loader.get_model_class")
    @patch("torch.load")
    def test_model_name_fallback_from_cfg(self, mock_load, mock_get_cls, mock_fuse):
        """When checkpoint has no model name, cfg.model_name is used."""
        mock_load.return_value = {
            "model_state_dict": {},
            "config": {"model": {"params": {"bar": 2}}},
        }
        mock_get_cls.return_value = _DummyModel

        cfg = _make_cpu_config()
        cfg.model_name = "FallbackModel"
        pipe = GenePredictionPipeline.__new__(GenePredictionPipeline)
        pipe.cfg = cfg
        pipe.device = torch.device("cpu")
        pipe.device_id = 0
        pipe._load_model()

        mock_get_cls.assert_called_once_with("FallbackModel")


# ---------------------------------------------------------------------------
# Tests: amp_enabled flag
# ---------------------------------------------------------------------------


class TestAmpEnabled(unittest.TestCase):
    @patch(f"{MODULE}.fuse_bn_recursively", side_effect=lambda m: m)
    @patch("gene_finder.inference.checkpoint_loader.get_model_class")
    @patch("torch.load")
    def test_amp_disabled_on_cpu(self, mock_load, mock_get_cls, mock_fuse):
        """AMP is disabled when device is CPU, regardless of precision setting."""
        mock_load.return_value = {
            "model_state_dict": {},
            "config": {"model": {"name": "Test", "params": {"x": 1}}},
        }
        mock_get_cls.return_value = _DummyModel

        cfg = _make_cpu_config(precision="bf16")
        pipe = GenePredictionPipeline.__new__(GenePredictionPipeline)
        pipe.cfg = cfg
        pipe.device = torch.device("cpu")
        pipe.device_id = 0
        pipe._load_model()

        self.assertFalse(pipe.amp_enabled)


# ---------------------------------------------------------------------------
# Tests: _extract_all_orfs with successful ORF processing (mocked CuPy)
# ---------------------------------------------------------------------------


class TestExtractAllOrfsWithResults(unittest.TestCase):
    """Test _extract_all_orfs with mocked CuPy returning valid ORFs."""

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    @patch(f"{MODULE}.cp")
    @patch(f"{MODULE}.ORFFinder")
    def test_extract_orfs_with_valid_results(self, mock_orf_cls, mock_cp):
        """When ORFFinder finds ORFs, they are correctly assembled."""
        cfg = _make_cpu_config()
        pipe = GenePredictionPipeline(cfg=cfg)

        # Mock CuPy functions to behave like numpy
        mock_cp.int64 = np.int64
        mock_cp.asarray = np.asarray
        mock_cp.zeros = np.zeros
        mock_cp.cumsum = np.cumsum
        mock_cp.searchsorted = np.searchsorted
        mock_cp.asnumpy = lambda x: np.asarray(x)
        mock_cp.get_default_memory_pool.return_value.free_all_blocks = MagicMock()

        # Mock ORFFinder
        mock_finder = MagicMock()
        mock_orf_cls.return_value = mock_finder

        # Forward strand ORFs
        f_starts = np.array([0, 9], dtype=np.int64)
        f_stops = np.array([9, 18], dtype=np.int64)
        mock_fwd = MagicMock()
        mock_fwd.starts = f_starts
        mock_fwd.stops = f_stops

        # No reverse strand ORFs
        r_starts = np.array([], dtype=np.int64)
        mock_rev = MagicMock()
        mock_rev.starts = r_starts
        mock_rev.stops = np.array([], dtype=np.int64)

        mock_result = MagicMock()
        mock_result.forward = mock_fwd
        mock_result.reverse = mock_rev
        mock_finder.find.return_value = mock_result

        # Single sequence of length 18
        result = pipe._extract_all_orfs(["ATGAAATGAATGCCCTGA"])

        self.assertEqual(result.shape[1], 4)
        self.assertGreater(len(result), 0)
        # All strands should be 1 (forward)
        np.testing.assert_array_equal(result[:, 3], np.ones(len(result), dtype=np.int32))

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    @patch(f"{MODULE}.cp")
    @patch(f"{MODULE}.ORFFinder")
    def test_extract_orfs_both_strands(self, mock_orf_cls, mock_cp):
        """ORFs from both forward and reverse strands are combined."""
        cfg = _make_cpu_config()
        pipe = GenePredictionPipeline(cfg=cfg)

        mock_cp.int64 = np.int64
        mock_cp.asarray = np.asarray
        mock_cp.zeros = np.zeros
        mock_cp.cumsum = np.cumsum
        mock_cp.searchsorted = np.searchsorted
        mock_cp.asnumpy = lambda x: np.asarray(x)
        mock_cp.get_default_memory_pool.return_value.free_all_blocks = MagicMock()

        mock_finder = MagicMock()
        mock_orf_cls.return_value = mock_finder

        # Forward ORF
        mock_fwd = MagicMock()
        mock_fwd.starts = np.array([0], dtype=np.int64)
        mock_fwd.stops = np.array([9], dtype=np.int64)

        # Reverse ORF
        mock_rev = MagicMock()
        mock_rev.starts = np.array([3], dtype=np.int64)
        mock_rev.stops = np.array([12], dtype=np.int64)

        mock_result = MagicMock()
        mock_result.forward = mock_fwd
        mock_result.reverse = mock_rev
        mock_finder.find.return_value = mock_result

        result = pipe._extract_all_orfs(["ATGAAATGAACC"])

        self.assertEqual(result.shape[1], 4)
        self.assertEqual(len(result), 2)
        strands = result[:, 3]
        self.assertIn(1, strands)
        self.assertIn(-1, strands)

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    @patch(f"{MODULE}.cp")
    @patch(f"{MODULE}.ORFFinder")
    def test_extract_orfs_tqdm_bar_wraps_iterator(self, mock_orf_cls, mock_cp):
        """When tqdm_bar=True, the ORF extraction iterator is wrapped with tqdm."""
        cfg = _make_cpu_config(tqdm_bar=True)
        pipe = GenePredictionPipeline(cfg=cfg)

        mock_cp.int64 = np.int64
        mock_cp.asarray = np.asarray
        mock_cp.zeros = np.zeros
        mock_cp.cumsum = np.cumsum
        mock_cp.searchsorted = np.searchsorted
        mock_cp.asnumpy = lambda x: np.asarray(x)
        mock_cp.get_default_memory_pool.return_value.free_all_blocks = MagicMock()

        mock_finder = MagicMock()
        mock_orf_cls.return_value = mock_finder

        mock_fwd = MagicMock()
        mock_fwd.starts = np.array([], dtype=np.int64)
        mock_fwd.stops = np.array([], dtype=np.int64)
        mock_rev = MagicMock()
        mock_rev.starts = np.array([], dtype=np.int64)
        mock_rev.stops = np.array([], dtype=np.int64)

        mock_result = MagicMock()
        mock_result.forward = mock_fwd
        mock_result.reverse = mock_rev
        mock_finder.find.return_value = mock_result

        # Should not error when tqdm_bar=True
        result = pipe._extract_all_orfs(["AAAA"])
        self.assertEqual(result.shape, (0, 4))

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    @patch(f"{MODULE}.cp")
    @patch(f"{MODULE}.ORFFinder")
    def test_extract_orfs_filters_cross_sequence(self, mock_orf_cls, mock_cp):
        """ORFs spanning across sequence boundaries are filtered out."""
        cfg = _make_cpu_config()
        pipe = GenePredictionPipeline(cfg=cfg)

        mock_cp.int64 = np.int64
        mock_cp.asarray = np.asarray
        mock_cp.zeros = np.zeros
        mock_cp.cumsum = np.cumsum
        mock_cp.searchsorted = np.searchsorted
        mock_cp.asnumpy = lambda x: np.asarray(x)
        mock_cp.get_default_memory_pool.return_value.free_all_blocks = MagicMock()

        mock_finder = MagicMock()
        mock_orf_cls.return_value = mock_finder

        # ORF starts in seq 0 but ends in seq 1 (spans boundary)
        mock_fwd = MagicMock()
        mock_fwd.starts = np.array([3], dtype=np.int64)
        mock_fwd.stops = np.array([12], dtype=np.int64)  # spans past seq0 (len=6) into seq1

        mock_rev = MagicMock()
        mock_rev.starts = np.array([], dtype=np.int64)
        mock_rev.stops = np.array([], dtype=np.int64)

        mock_result = MagicMock()
        mock_result.forward = mock_fwd
        mock_result.reverse = mock_rev
        mock_finder.find.return_value = mock_result

        # Two short sequences: offsets = [0, 6, 12]
        result = pipe._extract_all_orfs(["AAAAAA", "BBBBBB"])

        # The cross-sequence ORF should be filtered out
        self.assertEqual(result.shape, (0, 4))

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    @patch(f"{MODULE}.cp")
    @patch(f"{MODULE}.ORFFinder")
    def test_extract_orfs_filters_non_frame_aligned(self, mock_orf_cls, mock_cp):
        """ORFs not divisible by 3 are filtered out."""
        cfg = _make_cpu_config()
        pipe = GenePredictionPipeline(cfg=cfg)

        mock_cp.int64 = np.int64
        mock_cp.asarray = np.asarray
        mock_cp.zeros = np.zeros
        mock_cp.cumsum = np.cumsum
        mock_cp.searchsorted = np.searchsorted
        mock_cp.asnumpy = lambda x: np.asarray(x)
        mock_cp.get_default_memory_pool.return_value.free_all_blocks = MagicMock()

        mock_finder = MagicMock()
        mock_orf_cls.return_value = mock_finder

        # ORF of length 7 (not divisible by 3) and one of length 9 (divisible)
        mock_fwd = MagicMock()
        mock_fwd.starts = np.array([0, 0], dtype=np.int64)
        mock_fwd.stops = np.array([7, 9], dtype=np.int64)

        mock_rev = MagicMock()
        mock_rev.starts = np.array([], dtype=np.int64)
        mock_rev.stops = np.array([], dtype=np.int64)

        mock_result = MagicMock()
        mock_result.forward = mock_fwd
        mock_result.reverse = mock_rev
        mock_finder.find.return_value = mock_result

        result = pipe._extract_all_orfs(["ATGAAATGA"])  # len=9

        # Only the length-9 ORF should survive
        self.assertEqual(len(result), 1)
        np.testing.assert_array_equal(result[0, 1:3], [0, 9])


# ---------------------------------------------------------------------------
# Tests: _setup_optimizations with CUDA-like device (tensor cores branch)
# ---------------------------------------------------------------------------


class TestSetupOptimizationsDetailed(unittest.TestCase):
    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    def test_tensor_cores_disabled(self):
        """When use_tensor_cores=False, TF32 is switched off (true fp32), even after an earlier pipeline enabled it."""
        cfg = _make_cpu_config()
        pipe = GenePredictionPipeline(cfg=cfg)

        pipe.model_device = MagicMock()
        pipe.model_device.type = "cuda"
        pipe.cfg.use_tensor_cores = False

        saved = (
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
            torch.get_float32_matmul_precision(),
        )
        try:
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
            with patch.object(pipe, "_setup_gpu") as gpu:
                pipe._setup_optimizations()
            self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
            self.assertFalse(torch.backends.cudnn.allow_tf32)
            self.assertEqual(torch.get_float32_matmul_precision(), "highest")
            gpu.assert_called_once()
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved[:2]
            torch.set_float32_matmul_precision(saved[2])


# ---------------------------------------------------------------------------
# Tests: CPU-only numpy fallback (to_numpy, process_strand_orfs, _extract_all_orfs)
# ---------------------------------------------------------------------------

from gene_finder.inference._orf_helpers import (  # noqa: E402
    process_strand_orfs,
    to_numpy,
)


class TestToNumpy(unittest.TestCase):
    """Test to_numpy helper with numpy arrays (cupy arrays tested implicitly on GPU)."""

    def test_numpy_passthrough(self):
        arr = np.array([1, 2, 3])
        result = to_numpy(arr)
        np.testing.assert_array_equal(result, arr)

    def test_list_converted(self):
        result = to_numpy([4, 5, 6])
        np.testing.assert_array_equal(result, np.array([4, 5, 6]))

    def test_cupy_like_with_get(self):
        """Objects with a .get() method (cupy arrays) are handled."""
        mock_arr = MagicMock()
        mock_arr.get.return_value = np.array([7, 8])
        result = to_numpy(mock_arr)
        np.testing.assert_array_equal(result, np.array([7, 8]))
        mock_arr.get.assert_called_once()


class TestProcessStrandOrfsNumpy(unittest.TestCase):
    """Test process_strand_orfs using pure numpy arrays (CPU fallback path)."""

    def test_empty_starts_returns_zero(self):
        starts = np.array([], dtype=np.int64)
        stops = np.array([], dtype=np.int64)
        offsets = np.array([0, 100], dtype=np.int64)
        lengths = np.array([100], dtype=np.int64)
        batches = []
        count = process_strand_orfs(starts, stops, 1, offsets, lengths, 0, batches)
        self.assertEqual(count, 0)
        self.assertEqual(len(batches), 0)

    def test_single_valid_orf(self):
        """Single ORF within one sequence, frame-aligned (length divisible by 3)."""
        # Sequence of length 30, one ORF from position 0 to 9 (length 9, divisible by 3)
        offsets = np.array([0, 30], dtype=np.int64)
        lengths = np.array([30], dtype=np.int64)
        starts = np.array([0], dtype=np.int64)
        stops = np.array([9], dtype=np.int64)
        batches = []

        count = process_strand_orfs(starts, stops, 1, offsets, lengths, 0, batches)

        self.assertEqual(count, 1)
        self.assertEqual(len(batches), 1)
        result = batches[0]
        self.assertEqual(result.shape, (1, 4))
        # seq_idx=0, local_start=0, local_stop=9, strand=1
        np.testing.assert_array_equal(result[0], [0, 0, 9, 1])

    def test_reverse_strand(self):
        offsets = np.array([0, 30], dtype=np.int64)
        lengths = np.array([30], dtype=np.int64)
        starts = np.array([3], dtype=np.int64)
        stops = np.array([12], dtype=np.int64)
        batches = []

        count = process_strand_orfs(starts, stops, -1, offsets, lengths, 0, batches)

        self.assertEqual(count, 1)
        result = batches[0]
        self.assertEqual(result[0, 3], -1)

    def test_cross_sequence_orf_filtered(self):
        """ORF spanning two sequences is filtered out (start in seq0, stop in seq1)."""
        offsets = np.array([0, 6, 12], dtype=np.int64)
        lengths = np.array([6, 6], dtype=np.int64)
        starts = np.array([3], dtype=np.int64)
        stops = np.array([12], dtype=np.int64)
        batches = []

        count = process_strand_orfs(starts, stops, 1, offsets, lengths, 0, batches)
        self.assertEqual(count, 0)

    def test_non_frame_aligned_filtered(self):
        """ORF with length not divisible by 3 is filtered out."""
        offsets = np.array([0, 30], dtype=np.int64)
        lengths = np.array([30], dtype=np.int64)
        starts = np.array([0], dtype=np.int64)
        stops = np.array([7], dtype=np.int64)  # length 7, not divisible by 3
        batches = []

        count = process_strand_orfs(starts, stops, 1, offsets, lengths, 0, batches)
        self.assertEqual(count, 0)

    def test_multiple_orfs_mixed_validity(self):
        """Mix of valid and invalid ORFs: only valid ones pass through."""
        offsets = np.array([0, 30], dtype=np.int64)
        lengths = np.array([30], dtype=np.int64)
        starts = np.array([0, 0, 3], dtype=np.int64)
        stops = np.array([9, 7, 12], dtype=np.int64)  # 9=valid, 7=bad frame, 12=valid
        batches = []

        count = process_strand_orfs(starts, stops, 1, offsets, lengths, 0, batches)

        self.assertEqual(count, 2)

    def test_batch_start_offset_applied(self):
        """batch_start is added to the sequence index."""
        offsets = np.array([0, 30], dtype=np.int64)
        lengths = np.array([30], dtype=np.int64)
        starts = np.array([0], dtype=np.int64)
        stops = np.array([9], dtype=np.int64)
        batches = []

        process_strand_orfs(starts, stops, 1, offsets, lengths, 5, batches)

        result = batches[0]
        self.assertEqual(result[0, 0], 5)  # batch_start + seq_idx(0) = 5

    def test_two_sequences(self):
        """ORFs in two separate sequences get correct local coordinates."""
        offsets = np.array([0, 12, 24], dtype=np.int64)
        lengths = np.array([12, 12], dtype=np.int64)
        # ORF in seq0 at [0,9) and ORF in seq1 at [12,21) (global)
        starts = np.array([0, 12], dtype=np.int64)
        stops = np.array([9, 21], dtype=np.int64)
        batches = []

        count = process_strand_orfs(starts, stops, 1, offsets, lengths, 0, batches)

        self.assertEqual(count, 2)
        result = batches[0]
        # Seq0: seq_idx=0, local_start=0, local_stop=9
        self.assertEqual(result[0, 0], 0)
        self.assertEqual(result[0, 1], 0)
        self.assertEqual(result[0, 2], 9)
        # Seq1: seq_idx=1, local_start=0, local_stop=9
        self.assertEqual(result[1, 0], 1)
        self.assertEqual(result[1, 1], 0)
        self.assertEqual(result[1, 2], 9)


class TestExtractAllOrfsNumpyFallback(unittest.TestCase):
    """Test _extract_all_orfs with _HAS_CUPY=False (pure numpy path)."""

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    @patch(f"{MODULE}._HAS_CUPY", False)
    @patch(f"{MODULE}.ORFFinder")
    def test_extract_orfs_cpu_only(self, mock_orf_cls):
        """_extract_all_orfs works without cupy using numpy fallback."""
        cfg = _make_cpu_config()
        pipe = GenePredictionPipeline(cfg=cfg)

        mock_finder = MagicMock()
        mock_orf_cls.return_value = mock_finder

        mock_fwd = MagicMock()
        mock_fwd.starts = np.array([0, 9], dtype=np.int64)
        mock_fwd.stops = np.array([9, 18], dtype=np.int64)

        mock_rev = MagicMock()
        mock_rev.starts = np.array([], dtype=np.int64)
        mock_rev.stops = np.array([], dtype=np.int64)

        mock_result = MagicMock()
        mock_result.forward = mock_fwd
        mock_result.reverse = mock_rev
        mock_finder.find.return_value = mock_result

        result = pipe._extract_all_orfs(["ATGAAATGAATGCCCTGA"])

        self.assertEqual(result.shape[1], 4)
        self.assertGreater(len(result), 0)
        np.testing.assert_array_equal(result[:, 3], np.ones(len(result), dtype=np.int32))

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    @patch(f"{MODULE}._HAS_CUPY", False)
    @patch(f"{MODULE}.ORFFinder")
    def test_extract_orfs_cpu_no_orfs(self, mock_orf_cls):
        """No ORFs found returns empty (0,4) array on CPU path."""
        cfg = _make_cpu_config()
        pipe = GenePredictionPipeline(cfg=cfg)

        mock_finder = MagicMock()
        mock_orf_cls.return_value = mock_finder

        mock_fwd = MagicMock()
        mock_fwd.starts = np.array([], dtype=np.int64)
        mock_fwd.stops = np.array([], dtype=np.int64)
        mock_rev = MagicMock()
        mock_rev.starts = np.array([], dtype=np.int64)
        mock_rev.stops = np.array([], dtype=np.int64)

        mock_result = MagicMock()
        mock_result.forward = mock_fwd
        mock_result.reverse = mock_rev
        mock_finder.find.return_value = mock_result

        result = pipe._extract_all_orfs(["AAAA"])
        self.assertEqual(result.shape, (0, 4))

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    @patch(f"{MODULE}._HAS_CUPY", False)
    @patch(f"{MODULE}.ORFFinder")
    def test_extract_orfs_cpu_both_strands(self, mock_orf_cls):
        """Both strands processed correctly on CPU path."""
        cfg = _make_cpu_config()
        pipe = GenePredictionPipeline(cfg=cfg)

        mock_finder = MagicMock()
        mock_orf_cls.return_value = mock_finder

        mock_fwd = MagicMock()
        mock_fwd.starts = np.array([0], dtype=np.int64)
        mock_fwd.stops = np.array([9], dtype=np.int64)

        mock_rev = MagicMock()
        mock_rev.starts = np.array([3], dtype=np.int64)
        mock_rev.stops = np.array([12], dtype=np.int64)

        mock_result = MagicMock()
        mock_result.forward = mock_fwd
        mock_result.reverse = mock_rev
        mock_finder.find.return_value = mock_result

        result = pipe._extract_all_orfs(["ATGAAATGAACC"])

        self.assertEqual(result.shape[1], 4)
        self.assertEqual(len(result), 2)
        strands = set(result[:, 3])
        self.assertEqual(strands, {1, -1})

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    @patch(f"{MODULE}._HAS_CUPY", False)
    @patch(f"{MODULE}.ORFFinder")
    def test_extract_orfs_cpu_cross_sequence_filtered(self, mock_orf_cls):
        """Cross-sequence ORFs are filtered on CPU path."""
        cfg = _make_cpu_config()
        pipe = GenePredictionPipeline(cfg=cfg)

        mock_finder = MagicMock()
        mock_orf_cls.return_value = mock_finder

        mock_fwd = MagicMock()
        mock_fwd.starts = np.array([3], dtype=np.int64)
        mock_fwd.stops = np.array([12], dtype=np.int64)  # spans past seq0 (len=6)
        mock_rev = MagicMock()
        mock_rev.starts = np.array([], dtype=np.int64)
        mock_rev.stops = np.array([], dtype=np.int64)

        mock_result = MagicMock()
        mock_result.forward = mock_fwd
        mock_result.reverse = mock_rev
        mock_finder.find.return_value = mock_result

        result = pipe._extract_all_orfs(["AAAAAA", "BBBBBB"])
        self.assertEqual(result.shape, (0, 4))


class TestSetupGpuCupyGuard(unittest.TestCase):
    """Test that _setup_gpu doesn't crash when cupy is unavailable."""

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_stub_load_model)
    @patch(f"{MODULE}._HAS_CUPY", False)
    def test_setup_gpu_without_cupy(self):
        """_setup_gpu skips cupy memory pool setup when cupy unavailable."""
        cfg = _make_cpu_config()
        pipe = GenePredictionPipeline(cfg=cfg)
        pipe.device_id = 0

        # Mock torch.cuda to avoid actual CUDA calls; a cp stand-in records any CuPy pool setup
        with patch("torch.cuda.set_per_process_memory_fraction") as frac, patch(f"{MODULE}.cp") as cp_mock:
            pipe._setup_gpu()  # Should not raise
        frac.assert_called_once_with(cfg.gpu_memory_fraction, 0)
        cp_mock.get_default_memory_pool.assert_not_called()


class TestApplyTopKLongest(unittest.TestCase):
    """Unit tests for apply_top_k_longest."""

    def _make(self, rows):
        """rows = list of (seq, start, stop, strand) -> np.ndarray (N, 4)."""
        return np.array(rows, dtype=np.int64)

    def test_k_zero_is_noop(self):
        from gene_finder.inference._orf_helpers import apply_top_k_longest

        data = self._make([(0, 0, 100, 1), (0, 30, 100, 1), (0, 60, 100, 1)])
        out = apply_top_k_longest(data, 0)
        self.assertEqual(len(out), 3)

    def test_empty_input(self):
        from gene_finder.inference._orf_helpers import apply_top_k_longest

        data = np.zeros((0, 4), dtype=np.int64)
        out = apply_top_k_longest(data, 2)
        self.assertEqual(len(out), 0)

    def test_keeps_k_longest_forward_strand(self):
        from gene_finder.inference._orf_helpers import apply_top_k_longest

        # 3 ORFs sharing (seq=0, strand=+, bio_stop=stop=300): lengths 300, 250, 100.
        # K=2 keeps the longest two.
        data = self._make(
            [
                (0, 0, 300, 1),  # length 300 - longest
                (0, 50, 300, 1),  # length 250 - second
                (0, 200, 300, 1),  # length 100 - dropped
            ]
        )
        out = apply_top_k_longest(data, 2)
        self.assertEqual(len(out), 2)
        starts = sorted(out[:, 1].tolist())
        self.assertEqual(starts, [0, 50])

    def test_keeps_k_longest_reverse_strand(self):
        from gene_finder.inference._orf_helpers import apply_top_k_longest

        # Reverse strand: bio_stop = start (forward coord of biological stop).
        # All 3 ORFs share bio_stop=100, lengths 300, 200, 50.
        data = self._make(
            [
                (0, 100, 400, -1),  # length 300 - longest
                (0, 100, 300, -1),  # length 200 - second
                (0, 100, 150, -1),  # length 50  - dropped
            ]
        )
        out = apply_top_k_longest(data, 2)
        self.assertEqual(len(out), 2)
        stops = sorted(out[:, 2].tolist())
        self.assertEqual(stops, [300, 400])

    def test_groups_are_independent(self):
        from gene_finder.inference._orf_helpers import apply_top_k_longest

        # Two independent groups: forward ORFs sharing stop=300, reverse sharing
        # start=500. Each group has 2 ORFs - both should survive K=2.
        data = self._make(
            [
                (0, 0, 300, 1),
                (0, 50, 300, 1),
                (0, 500, 800, -1),
                (0, 500, 700, -1),
            ]
        )
        out = apply_top_k_longest(data, 2)
        self.assertEqual(len(out), 4)

    def test_k1_keeps_one_of_two_identical_rows(self):
        from gene_finder.inference._orf_helpers import apply_top_k_longest

        # Two identical rows in one group: K=1 keeps one.
        data = self._make(
            [
                (0, 100, 300, 1),  # length 200, start 100
                (0, 100, 300, 1),  # duplicate
                (0, 0, 200, 1),  # length 200, start 0 - different group (bio_stop=200)
            ]
        )
        out = apply_top_k_longest(data, 1)
        # Group A (bio_stop=300) has two length-200 ORFs with same start - keep one.
        # Group B (bio_stop=200) has one ORF.
        self.assertEqual(len(out), 2)

    def test_separates_forward_and_reverse(self):
        from gene_finder.inference._orf_helpers import apply_top_k_longest

        # Both strands coincidentally have the same numerical bio_stop - they
        # must NOT be grouped together.
        data = self._make(
            [
                (0, 0, 500, 1),  # + strand, bio_stop=500 (stop)
                (0, 500, 1000, -1),  # - strand, bio_stop=500 (start)
            ]
        )
        out = apply_top_k_longest(data, 1)
        self.assertEqual(len(out), 2)  # independent groups


if __name__ == "__main__":
    unittest.main(verbosity=2)
