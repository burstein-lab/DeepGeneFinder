import importlib
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

MODULE = "gene_finder.inference.pipeline"
pipeline = importlib.import_module(MODULE)


# ------------------------
# Lightweight test doubles
# ------------------------


class _DummyModel(nn.Module):
    """Stand-in model: scoring goes through :func:`_fake_streamed`, so only a parameter (for the device) is needed."""

    def __init__(self, num_classes=2):
        super().__init__()
        self.head = nn.Linear(4, num_classes)


def _fake_streamed(model, contig, orfs, fv=None, map_budget_bytes=None, sub_batch=None):
    """Deterministic logits for one (contig, strand) group: class-1 logit = 0, 1, 2, ... in ORF order."""
    out = torch.zeros(len(orfs), 2, dtype=torch.float32)
    out[:, 1] = torch.arange(len(orfs), dtype=torch.float32)
    return out


def _dummy_load_model(self):
    self.model = _DummyModel()
    self.model.eval()
    self.model.to(self.device)
    first_param = next(self.model.parameters(), None)
    self.model_device = first_param.device if first_param is not None else self.device
    self.model_dtype = first_param.dtype if first_param is not None else torch.float32
    self.amp_dtype = None
    self.amp_enabled = False


def _df_to_fasta(df, seq_col="seq"):
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".fasta", delete=False) as tmp:
        fasta_path = tmp.name
    with open(fasta_path, "w") as f:
        for i, s in enumerate(df[seq_col].tolist()):
            f.write(f">seq{i}\n{s}\n")
    return fasta_path


# ------------------------
# Tests
# ------------------------


@patch("gene_finder.inference.single_pass.score_orfs_single_pass_streamed", new=_fake_streamed)
class GenePredictionPipelineTests(unittest.TestCase):
    def setUp(self):
        # ensure CPU device with .type attribute to satisfy code paths
        self.cfg = pipeline.InferenceConfig(
            device=torch.device("cpu"), wis_enabled=False, length_threshold_enabled=False
        )
        # No ORF length window: the hand-made ORFs below are shorter than the 90 bp candidate floor
        self.cfg.orf_valid_length = None
        # Mute progress bars
        self.cfg.tqdm_bar = False

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_dummy_load_model)
    def test_predict_empty_fasta_returns_empty_output(self, *_mocks):
        from gene_finder.inference.prediction_output import PredictionOutput as _PO

        pipe = pipeline.GenePredictionPipeline(cfg=self.cfg)
        # Create an empty FASTA file
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".fasta", delete=False) as tmp:
            fasta_path = tmp.name
        output = pipe.predict(fasta_path)
        self.assertIsInstance(output, _PO)
        self.assertTrue(output.is_empty())

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_dummy_load_model)
    @patch(f"{MODULE}.GenePredictionPipeline._extract_all_orfs")
    def test_predict_happy_path_returns_predictionoutput(self, m_extract, *_mocks):
        # Two sequences; produce two ORFs (one per sequence) on plus strand
        # orf_data columns: [seq_idx, start, stop, strand]
        # lengths 9 and 6 bases respectively
        m_extract.return_value = np.array(
            [
                [0, 0, 9, 1],  # seq 0
                [1, 0, 6, 1],  # seq 1
            ],
            dtype=np.int32,
        )

        pipe = pipeline.GenePredictionPipeline(cfg=self.cfg)
        # Build a FASTA file with two sequences
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".fasta", delete=False) as tmp:
            fasta_path = tmp.name
        with open(fasta_path, "w") as f:
            f.write(">seq0\nATGAAATGA\n>seq1\nATGTTT\n")
        out = pipe.predict(fasta_path)

        # Return types and basic shapes
        from gene_finder.inference.prediction_output import PredictionOutput as _PO

        self.assertIsInstance(out, _PO)
        self.assertEqual(len(out), 2)
        self.assertEqual(out.logits.shape, (2, 2))

        # Positions/ids/strands wired through
        np.testing.assert_array_equal(out.positions, [[0, 9], [0, 6]])  # (start, stop) per ORF
        np.testing.assert_array_equal(out.sequence_ids, [0, 1])
        np.testing.assert_array_equal(out.strands, [1, 1])

        # Probabilities are well-formed
        probs = out.probabilities
        self.assertEqual(probs.shape, (2, 2))
        self.assertTrue(torch.allclose(probs.sum(dim=1), torch.ones(2), atol=1e-6))

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_dummy_load_model)
    @patch(f"{MODULE}.GenePredictionPipeline._extract_all_orfs")
    def test_predict_orf_valid_length_filters(self, m_extract, *_mocks):
        # Three ORFs, lengths (bases) 9, 6, 12
        m_extract.return_value = np.array(
            [
                [0, 0, 9, 1],
                [1, 0, 6, -1],
                [1, 0, 12, 1],
            ],
            dtype=np.int32,
        )
        self.cfg.orf_valid_length = (9, 9)  # only keep length == 9
        pipe = pipeline.GenePredictionPipeline(cfg=self.cfg)
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".fasta", delete=False) as tmp:
            fasta_path = tmp.name
        with open(fasta_path, "w") as f:
            f.write(">seq0\nATGAAATGA\n>seq1\nATGTTTTTTTTT\n")
        out = pipe.predict(fasta_path)

        # Only the 9-length survives
        self.assertEqual(len(out), 1)
        np.testing.assert_array_equal(out.positions, [[0, 9]])
        np.testing.assert_array_equal(out.sequence_ids, [0])
        np.testing.assert_array_equal(out.strands, [1])

    def test_config_unknown_field_raises(self):
        with self.assertRaises(ValueError):
            pipeline.GenePredictionPipeline(cfg=self.cfg, not_a_field=123)

    def test_config_invalid_gpu_memory_fraction_raises(self):
        """Passing gpu_memory_fraction > 1.0 via kwargs raises ValueError."""
        with self.assertRaises(ValueError) as ctx:
            pipeline.GenePredictionPipeline(cfg=self.cfg, gpu_memory_fraction=2.0)
        self.assertIn("gpu_memory_fraction", str(ctx.exception))

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_dummy_load_model)
    @patch(f"{MODULE}.GenePredictionPipeline._extract_all_orfs")
    def test_multi_sequence_inference(self, m_extract, *_mocks):
        """Test inference across multiple sequences with both strands."""
        long_seq1 = "ATGAAATGAACTCCTAAGGGCCCAAATTTGGGAAACCCGGGTTTATGCCCAAAGGGTTTATGAAACCCGGG"
        long_seq2 = "CCCATGGGGTTTAAAGGGCCCAAATTTGGGAAACCCGGGTTTATGCCCAAAGGGTTTATGAAACCCGGGAAA"
        long_seq3 = "AAATGAACTCCTAAGGGCCCAAATTTGGGAAACCCGGGTTTATGCCCAAAGGGTTTATGAAACCCGGGTAG"

        df = pd.DataFrame({"seq": [long_seq1, long_seq2, long_seq3]})

        mock_orf_data = np.array(
            [
                [0, 0, 66, 1],
                [0, 9, 45, -1],
                [1, 3, 63, 1],
                [2, 3, 60, 1],
                [2, 12, 48, -1],
            ],
            dtype=np.int32,
        )
        m_extract.return_value = mock_orf_data

        cfg = pipeline.InferenceConfig(device=torch.device("cpu"), wis_enabled=False, length_threshold_enabled=False)
        cfg.batch_size = 2
        cfg.orf_valid_length = None
        cfg.tqdm_bar = False
        cfg.genetic_code = 11

        pipe = pipeline.GenePredictionPipeline(cfg=cfg)
        output = pipe.predict(_df_to_fasta(df))

        self.assertEqual(len(output), 5)
        self.assertEqual(output.logits.shape, (5, 2))

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_dummy_load_model)
    @patch(f"{MODULE}.GenePredictionPipeline._extract_all_orfs")
    def test_inference_two_sequences(self, m_extract, *_mocks):
        """Test inference with one ORF per sequence."""
        df = pd.DataFrame({"seq": ["ATGAAATGAACTCCTAA", "ATGTTTCCCAAATGA"]})

        mock_orf_data = np.array(
            [[0, 0, 15, 1], [1, 0, 12, 1]],
            dtype=np.int32,
        )
        m_extract.return_value = mock_orf_data

        cfg = pipeline.InferenceConfig(device=torch.device("cpu"), wis_enabled=False, length_threshold_enabled=False)
        cfg.batch_size = 2
        cfg.orf_valid_length = None
        cfg.tqdm_bar = False

        pipe = pipeline.GenePredictionPipeline(cfg=cfg)
        output = pipe.predict(_df_to_fasta(df))

        self.assertEqual(len(output), 2)
        self.assertEqual(output.logits.shape, (2, 2))

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_dummy_load_model)
    @patch(f"{MODULE}.GenePredictionPipeline._extract_all_orfs")
    def test_inference_orf_inside_contig(self, m_extract, *_mocks):
        """Test inference on an ORF that does not start at the contig start."""
        df = pd.DataFrame({"seq": ["ATGAAATGAACTCCTAAGGGCCC"]})

        mock_orf_data = np.array([[0, 6, 21, 1]], dtype=np.int32)
        m_extract.return_value = mock_orf_data

        cfg = pipeline.InferenceConfig(device=torch.device("cpu"), wis_enabled=False, length_threshold_enabled=False)
        cfg.batch_size = 1
        cfg.orf_valid_length = None
        cfg.tqdm_bar = False

        pipe = pipeline.GenePredictionPipeline(cfg=cfg)
        output = pipe.predict(_df_to_fasta(df))

        self.assertEqual(len(output), 1)
        self.assertEqual(output.logits.shape, (1, 2))

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_dummy_load_model)
    @patch(f"{MODULE}.GenePredictionPipeline._extract_all_orfs")
    def test_inference_no_orfs_found(self, m_extract, *_mocks):
        """Test inference when no ORFs are found."""
        df = pd.DataFrame({"seq": ["AAAAAAAAAA", "CCCCCCCCCC"]})

        m_extract.return_value = np.empty((0, 4), dtype=np.int32)

        cfg = pipeline.InferenceConfig(device=torch.device("cpu"), wis_enabled=False, length_threshold_enabled=False)
        cfg.batch_size = 2
        cfg.tqdm_bar = False

        pipe = pipeline.GenePredictionPipeline(cfg=cfg)
        output = pipe.predict(_df_to_fasta(df))

        self.assertTrue(output.is_empty())
        self.assertEqual(len(output), 0)

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_dummy_load_model)
    @patch(f"{MODULE}.GenePredictionPipeline._extract_all_orfs")
    def test_inference_single_orf(self, m_extract, *_mocks):
        """Test inference with a single ORF."""
        df = pd.DataFrame({"seq": ["ATGAAATGAACTCCTAA"]})

        mock_orf_data = np.array([[0, 0, 15, 1]], dtype=np.int32)
        m_extract.return_value = mock_orf_data

        cfg = pipeline.InferenceConfig(device=torch.device("cpu"), wis_enabled=False, length_threshold_enabled=False)
        cfg.batch_size = 1
        cfg.orf_valid_length = None
        cfg.tqdm_bar = False

        pipe = pipeline.GenePredictionPipeline(cfg=cfg)
        output = pipe.predict(_df_to_fasta(df))

        self.assertEqual(len(output), 1)
        self.assertEqual(output.logits.shape, (1, 2))

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_dummy_load_model)
    @patch(f"{MODULE}.GenePredictionPipeline._extract_all_orfs")
    def test_inference_multiple_orfs(self, m_extract, *_mocks):
        """Test inference with multiple ORFs across sequences."""
        long_seqs = [
            "ATGAAATGAACTCCTAAGGGCCCAAATTTGGGAAACCCGGGTTTATGCCCAAAGGGTTTATGAAACCCGGG" * 300,
            "CCCATGGGGTTTAAAGGGCCCAAATTTGGGAAACCCGGGTTTATGCCCAAAGGGTTTATGAAACCCGGGAAA" * 300,
            "AAATGAACTCCTAAGGGCCCAAATTTGGGAAACCCGGGTTTATGCCCAAAGGGTTTATGAAACCCGGGTAG" * 30,
        ]
        df = pd.DataFrame({"seq": long_seqs})

        mock_orf_data = np.array(
            [
                [0, 0, 150, 1],
                [0, 30, 120, -1],
                [0, 60, 180, 1],
                [1, 15, 135, 1],
                [1, 45, 165, -1],
                [1, 75, 195, 1],
                [2, 9, 129, 1],
                [2, 39, 159, -1],
                [2, 69, 189, 1],
            ],
            dtype=np.int32,
        )
        m_extract.return_value = mock_orf_data

        cfg = pipeline.InferenceConfig(device=torch.device("cpu"), wis_enabled=False, length_threshold_enabled=False)
        cfg.batch_size = 3
        cfg.orf_valid_length = None
        cfg.tqdm_bar = False
        cfg.genetic_code = 11

        pipe = pipeline.GenePredictionPipeline(cfg=cfg)
        output = pipe.predict(_df_to_fasta(df))

        self.assertEqual(len(output), 9)

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_dummy_load_model)
    @patch(f"{MODULE}.GenePredictionPipeline._extract_all_orfs")
    def test_predict_with_length_threshold_and_wis(self, m_extract, *_mocks):
        """End-to-end: pipeline.predict() with both post-processing filters on.

        Six ORFs of identical length on one sequence, all overlapping by far
        more than the WIS budget. The fake scorer gives monotonically rising
        scores within the contig (logits[:, 1] = arange(n)), so WIS keeps the
        highest-scoring of the six and the length gate then passes it.
        """
        # All six positioned to overlap heavily; every length is 200 bp, which lands in the 150-240 bp bin of
        # DEFAULT_LENGTH_THRESHOLD_BINS (threshold 0.6938) once length-threshold is enabled.
        m_extract.return_value = np.array(
            [
                [0, 0, 200, 1],
                [0, 10, 210, 1],
                [0, 20, 220, 1],
                [0, 30, 230, 1],
                [0, 40, 240, 1],
                [0, 50, 250, 1],
            ],
            dtype=np.int32,
        )

        cfg = pipeline.InferenceConfig(device=torch.device("cpu"), wis_enabled=False, length_threshold_enabled=False)
        cfg.batch_size = 6
        cfg.orf_valid_length = None
        cfg.tqdm_bar = False
        # Isolate the length gate and WIS - no max-per-stop collapse.
        cfg.max_score_per_stop_frame = False
        # Enable both with default bins/budget.
        cfg.length_threshold_enabled = True
        cfg.wis_enabled = True

        pipe = pipeline.GenePredictionPipeline(cfg=cfg)
        import tempfile

        seq = "A" * 260  # long enough to host all six ORFs
        with tempfile.NamedTemporaryFile(suffix=".fasta", delete=False) as tmp:
            fasta_path = tmp.name
        with open(fasta_path, "w") as f:
            f.write(f">seq0\n{seq}\n")

        out = pipe.predict(fasta_path)

        # WIS keeps the highest-scoring of the six overlapping ORFs; the length gate (0.6938) then passes it.
        self.assertEqual(len(out), 1)

        # The surviving prediction's class-1 score must clear its bin
        # threshold (length 200 -> 150-240 bp bin -> 0.6938).
        kept_score = float(out.probabilities[0, 1])
        self.assertGreaterEqual(kept_score, 0.6938)

        # And its length sits in the expected bin.
        kept_length = int(abs(out.positions[0, 1] - out.positions[0, 0]))
        self.assertEqual(kept_length, 200)

    @patch(f"{MODULE}.GenePredictionPipeline._load_model", new=_dummy_load_model)
    @patch(f"{MODULE}.GenePredictionPipeline._extract_all_orfs")
    def test_predict_length_threshold_bypasses_scalar(self, m_extract, *_mocks):
        """When --length-threshold is on, the scalar threshold must be bypassed.

        Crafted so the scalar (default 0.5) would drop entries that the
        bin schedule keeps. If the bypass logic in pipeline.py regresses,
        the kept count drops below the bin-only expectation.
        """
        # Two long ORFs (length 400 -> last bin of the explicit bins below -> threshold 0.20). The fake
        # scorer assigns scores ~ 0.5 (k=0) and ~ 0.73 (k=1). Both clear 0.20
        # but only the second clears 0.5; if the scalar gate isn't bypassed
        # we'd get 1 entry instead of 2.
        m_extract.return_value = np.array(
            [
                [0, 0, 400, 1],
                [0, 1000, 1400, 1],  # disjoint from the first
            ],
            dtype=np.int32,
        )

        cfg = pipeline.InferenceConfig(device=torch.device("cpu"), wis_enabled=False, length_threshold_enabled=False)
        cfg.batch_size = 2
        cfg.orf_valid_length = None
        cfg.tqdm_bar = False
        cfg.max_score_per_stop_frame = False
        cfg.length_threshold_enabled = True
        cfg.length_threshold_bins = [(150, 0.80), (300, 0.60), (None, 0.20)]  # explicit: 400bp -> 0.20 gate
        cfg.wis_enabled = False  # no WIS - isolate to the gate behavior

        pipe = pipeline.GenePredictionPipeline(cfg=cfg)
        import tempfile

        seq = "A" * 1500
        with tempfile.NamedTemporaryFile(suffix=".fasta", delete=False) as tmp:
            fasta_path = tmp.name
        with open(fasta_path, "w") as f:
            f.write(f">seq0\n{seq}\n")

        out = pipe.predict(fasta_path)
        self.assertEqual(len(out), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
