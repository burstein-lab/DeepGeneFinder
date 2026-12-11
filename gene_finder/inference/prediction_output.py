"""Structured output container for gene prediction results."""

import dataclasses
import functools
import json
import numbers
import pickle
from dataclasses import dataclass, field
from dataclasses import fields as dc_fields
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch

from .inference_config import InferenceConfig


def _to_np_array(value, dtype, ndim=1, empty_shape=None):
    """Convert a list or array to a numpy array, handling empty cases."""
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, list):
        if not value:
            return np.empty(empty_shape or ((0,) if ndim == 1 else (0, 2)), dtype=dtype)
        return np.array(value, dtype=dtype)
    return np.asarray(value, dtype=dtype)


@dataclass
class PredictionOutput:
    logits: torch.Tensor = field(default_factory=lambda: torch.empty((0, 2)))
    positions: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=np.int64))
    sequence_ids: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    strands: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int8))
    frames: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int8))
    sequence_names: Optional[np.ndarray] = None
    config: Optional["InferenceConfig"] = None
    confidence_threshold: float = 0.5

    _CACHED_PROPS = frozenset({"probabilities", "predictions", "orf_lengths"})

    def __post_init__(self):
        self.logits = self.logits.float()
        # Convert lists to numpy arrays (the pipeline may construct these from lists)
        self.positions = _to_np_array(self.positions, np.int64, ndim=2, empty_shape=(0, 2))
        self.sequence_ids = _to_np_array(self.sequence_ids, np.int64)
        self.strands = _to_np_array(self.strands, np.int8)
        self.frames = _to_np_array(self.frames, np.int8)
        if self.sequence_names is not None and not isinstance(self.sequence_names, np.ndarray):
            self.sequence_names = np.array(self.sequence_names, dtype=object)

    def __setattr__(self, name: str, value: object) -> None:
        super().__setattr__(name, value)
        # Invalidate cached properties when their source data changes
        if name in ("logits", "confidence_threshold"):
            for prop in self._CACHED_PROPS:
                self.__dict__.pop(prop, None)

    # ==================== Core Properties ====================

    def __len__(self) -> int:
        """Number of predictions."""
        return len(self.logits)

    def __bool__(self) -> bool:
        """True if there are any predictions."""
        return len(self) > 0

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, Tuple[int, int]]]:
        """Iterate over (logit, position) pairs."""
        for i in range(len(self)):
            yield self.logits[i], (int(self.positions[i, 0]), int(self.positions[i, 1]))

    def __getitem__(self, index) -> "PredictionOutput":
        """Index or mask-filter this PredictionOutput.

        Supports:
        - torch.Tensor bool mask
        - np.ndarray bool mask
        - int index, Python or NumPy (returns single-element PredictionOutput)
        - slice
        """
        if isinstance(index, numbers.Integral) and not isinstance(index, (bool, np.bool_)):
            index = int(index)  # np.int64 & co. take the int path (they fell through to the fancy-index branch)
        if isinstance(index, torch.Tensor):
            np_idx = index.detach().cpu().numpy().astype(bool)
            new_logits = self.logits[index]
        elif isinstance(index, np.ndarray) and index.dtype == np.bool_:
            np_idx = index
            new_logits = self.logits[torch.from_numpy(index)]
        elif isinstance(index, (int, slice)):
            np_idx = index
            if isinstance(index, int):
                new_logits = self.logits[index].unsqueeze(0)
            else:
                new_logits = self.logits[index]
        else:
            np_idx = np.asarray(index)
            new_logits = self.logits[torch.from_numpy(np_idx)]

        new_positions = self.positions[np_idx]
        if isinstance(np_idx, int):
            new_positions = new_positions.reshape(1, -1)

        return PredictionOutput(
            logits=new_logits,
            positions=new_positions,
            sequence_ids=self.sequence_ids[np_idx],
            strands=self.strands[np_idx],
            frames=self.frames[np_idx],
            sequence_names=self.sequence_names[np_idx] if self.sequence_names is not None else None,
            config=self.config,
            confidence_threshold=self.confidence_threshold,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PredictionOutput):
            return NotImplemented
        for f in dc_fields(self):
            a = getattr(self, f.name)
            b = getattr(other, f.name)
            if torch.is_tensor(a) and torch.is_tensor(b):
                if not torch.equal(a, b):
                    return False
            elif isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
                if not np.array_equal(a, b):
                    return False
            else:
                if a != b:
                    return False
        return True

    @property
    def device(self) -> torch.device:
        """Device of logits tensor."""
        return self.logits.device

    @property
    def dtype(self) -> torch.dtype:
        """Data type of logits tensor."""
        return self.logits.dtype

    def is_empty(self) -> bool:
        """True if all data fields are empty."""
        for f in dc_fields(self):
            v = getattr(self, f.name)
            if torch.is_tensor(v) and v.numel() != 0:
                return False
            if isinstance(v, np.ndarray) and v.size != 0:
                return False
            if isinstance(v, list) and len(v) > 0:
                return False
        return True

    # ==================== Computed Properties ====================
    @functools.cached_property
    def probabilities(self) -> torch.Tensor:
        """Softmax probabilities (cached on first access)."""
        # logits are already float32 (coerced in __post_init__), so no .float() needed.
        return torch.softmax(self.logits, dim=-1)

    @functools.cached_property
    def predictions(self) -> torch.Tensor:
        """Binary predictions based on confidence threshold (cached on first access)."""
        return (self.probabilities[:, 1] >= self.confidence_threshold).long()

    @property
    def positive_predictions(self) -> "PredictionOutput":
        """Filter to only positive predictions."""
        mask = self.predictions == 1
        return self[mask]

    @property
    def num_positive(self) -> int:
        """Number of positive predictions."""
        return int(self.predictions.sum().item())

    @property
    def num_negative(self) -> int:
        """Number of negative predictions."""
        return len(self) - self.num_positive

    @property
    def positive_rate(self) -> float:
        """Fraction of positive predictions."""
        return self.num_positive / len(self) if len(self) > 0 else 0.0

    # ==================== Sequence-Level Properties ====================
    @property
    def unique_sequences(self) -> np.ndarray:
        """Sorted array of unique sequence indices."""
        return np.unique(self.sequence_ids)

    @property
    def num_sequences(self) -> int:
        """Number of unique sequences."""
        return len(self.unique_sequences)

    def predictions_per_sequence(self) -> Dict[int, int]:
        """Number of predictions per sequence."""
        if len(self.sequence_ids) == 0:
            return {}
        ids, counts = np.unique(self.sequence_ids, return_counts=True)
        return dict(zip(ids.tolist(), counts.tolist()))

    # ==================== Length Analysis ====================
    @functools.cached_property
    def orf_lengths(self) -> np.ndarray:
        """Length of each ORF (vectorized, cached)."""
        if len(self.positions) == 0:
            return np.empty(0, dtype=np.int64)
        return self.positions[:, 1] - self.positions[:, 0]

    @property
    def mean_orf_length(self) -> float:
        """Mean ORF length."""
        return float(self.orf_lengths.mean()) if len(self.orf_lengths) > 0 else 0.0

    def length_distribution(self, bins: int = 10) -> Dict[str, List]:
        """Distribution of ORF lengths."""
        lengths = self.orf_lengths
        if len(lengths) == 0:
            return {"bins": [], "counts": []}

        hist, bin_edges = np.histogram(lengths, bins=bins)
        return {
            "bins": bin_edges.tolist(),
            "counts": hist.tolist(),
            "bin_centers": ((bin_edges[:-1] + bin_edges[1:]) / 2).tolist(),
        }

    # ==================== Data Export ====================
    def to_dataframe(self) -> pd.DataFrame:
        """Convert to unified DataFrame matching C++ Parquet schema.

        Columns: sequence_id (utf8), start (int32), stop (int32),
                 strand ("+"/"-"), frame (int8), score (float32), length (int32).
        """
        n = len(self)
        if n == 0:
            return pd.DataFrame(
                {
                    "sequence_id": pd.array([], dtype="string"),
                    "start": np.empty(0, dtype=np.int32),
                    "stop": np.empty(0, dtype=np.int32),
                    "strand": pd.array([], dtype="string"),
                    "frame": np.empty(0, dtype=np.int8),
                    "score": np.empty(0, dtype=np.float32),
                    "length": np.empty(0, dtype=np.int32),
                }
            )

        # sequence_id: use FASTA record names (strings), fall back to int index
        if self.sequence_names is not None:
            seq_ids = self.sequence_names.astype(str)
        else:
            seq_ids = self.sequence_ids.astype(str)

        # strand: convert int8 (1/-1) -> "+"/"-"
        strand_strs = np.where(self.strands == 1, "+", "-")

        # score: class-1 probability as float32
        scores = self.probabilities[:, 1].cpu().numpy().astype(np.float32)

        return pd.DataFrame(
            {
                "sequence_id": pd.array(seq_ids, dtype="string"),
                "start": self.positions[:, 0].astype(np.int32),
                "stop": self.positions[:, 1].astype(np.int32),
                "strand": pd.array(strand_strs, dtype="string"),
                # frame within the strand (0-2), as the C++ engine writes it; the ORF finder's internal six-frame
                # index puts the minus strand at 3-5 (the strand column already carries that)
                "frame": (self.frames.astype(np.int64) % 3).astype(np.int8),
                "score": scores,
                "length": self.orf_lengths.astype(np.int32),
            }
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "logits": self.logits.cpu().numpy().tolist(),
            "positions": self.positions.tolist(),
            "sequence_ids": self.sequence_ids.tolist(),
            "strands": self.strands.tolist(),
            "frames": self.frames.tolist(),
            "confidence_threshold": self.confidence_threshold,
            "config": dataclasses.asdict(self.config) if dataclasses.is_dataclass(self.config) else self.config,
            "num_predictions": len(self),
            "num_positive": self.num_positive,
            "num_sequences": self.num_sequences,
        }

    def to_json(self, filepath: Optional[Union[str, Path]] = None) -> Optional[str]:
        """Export to JSON format."""
        data = self.to_dict()
        json_str = json.dumps(data, indent=2, default=str)  # torch.device, tuples-as-lists, ...

        if filepath:
            with open(filepath, "w") as f:
                f.write(json_str)
            return None
        return json_str

    # ==================== I/O Operations ====================
    def save(self, filepath: Union[str, Path], format: str = "pkl") -> None:
        """Save to file."""
        filepath = Path(filepath)

        if format.lower() in ["pkl", "pickle"]:
            with open(filepath, "wb") as f:
                pickle.dump(self, f)
        elif format.lower() in ["csv"]:
            self.to_dataframe().to_csv(filepath, index=False)
        elif format.lower() in ["json"]:
            self.to_json(filepath)
        else:
            raise ValueError(f"Unsupported format: {format}")

    @classmethod
    def load(cls, filepath: Union[str, Path], format: str = "pkl") -> "PredictionOutput":
        """Load from file.

        WARNING: pickle format can execute arbitrary code during deserialization.
        Only load files from trusted sources.
        """
        filepath = Path(filepath)

        if format.lower() in ["pkl", "pickle"]:
            with open(filepath, "rb") as f:
                return pickle.load(f)  # noqa: S301 - caller must ensure trusted source
        else:
            raise ValueError(f"Loading format {format} not implemented")

    # ==================== Filtering Methods ====================
    def filter_most_probable_by_stop(self, compact: bool = False) -> "PredictionOutput":
        """Keep the highest-scoring positive per (sequence, strand, frame, biological-stop) group.

        ``biological_stop`` is ``forward_stop`` for ``strand=+1`` and
        ``forward_start`` for ``strand=-1``: reverse-strand ORFs stored in
        forward coordinates place their biological stop codon at the low
        (``forward_start``) end, so grouping by raw ``forward_stop`` would fail
        to dedup competing starts on the reverse strand.

        By default non-winners have their class-1 logit set to -inf, so they predict as
        negative. The returned output has the same length as the original; use
        ``positive_predictions`` to get the structurally filtered subset.

        With ``compact=True`` the non-winners are **dropped** instead, so the result holds only
        the per-stop winners (what the pipeline uses before the re-ranker; see
        :meth:`GenePredictionPipeline._apply_reranker`).
        """

        class1_probs = self.probabilities[:, 1].cpu().numpy()
        bio_stop = np.where(self.strands == 1, self.positions[:, 1], self.positions[:, 0])

        df = pd.DataFrame(
            {
                "index": np.arange(len(self)),
                "sequence_id": self.sequence_ids,
                "strand": self.strands,
                "frame": self.frames if len(self.frames) > 0 else np.zeros(len(self), dtype=np.int8),
                "bio_stop": bio_stop,
                "pred": self.predictions.cpu().numpy(),
                "prob": class1_probs,
            }
        )

        df_positive = df[df["pred"] == 1]

        logits_copy = self.logits.clone()

        mask = torch.zeros(len(self), dtype=torch.bool, device=self.device)
        if not df_positive.empty:
            # ``idxmax`` returns the original-df row labels, which match
            # positions into self.logits since df was built unindexed.
            keep_indices = (
                df_positive.groupby(["sequence_id", "strand", "frame", "bio_stop"])["prob"].idxmax().to_numpy()
            )

            mask[keep_indices] = True
            logits_copy[~mask, 1] = float("-inf")

        if compact:
            return self[mask]

        return PredictionOutput(
            logits=logits_copy,
            positions=self.positions.copy(),
            sequence_ids=self.sequence_ids.copy(),
            strands=self.strands.copy(),
            frames=self.frames.copy(),
            sequence_names=self.sequence_names.copy() if self.sequence_names is not None else None,
            config=self.config,
            confidence_threshold=self.confidence_threshold,
        )

    def _post_process_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(class1_scores_np, positive_mask_np)`` once per call.

        Both post-processing filters need the class-1 probabilities and the
        binary positive mask; computing them in one place avoids two
        ``.cpu().numpy()`` round-trips when the filters are chained.
        """
        scores = self.probabilities[:, 1].cpu().numpy()
        positive = scores >= self.confidence_threshold
        return scores, positive

    def filter_by_length_conditional(
        self,
        bins: List[Tuple[Optional[int], float]],
        bins_gbm: Optional[List[Tuple[Optional[int], float]]] = None,
        gbm_rows: Optional[np.ndarray] = None,
    ) -> "PredictionOutput":
        """Drop predictions whose class-1 score is below the bin-specific threshold.

        Operates on positive predictions only - entries that already predict
        negative pass through untouched. The pipeline runs it after WIS (WIS -> length threshold). With ``bins_gbm`` and a per-row bool
        ``gbm_rows``, rows re-scored by the GBM re-ranker are gated with
        ``bins_gbm`` and the others with ``bins``.
        """
        from .post_processing import apply_length_conditional_threshold

        if len(self) == 0:
            return self[np.ones(0, dtype=bool)]

        scores, positive = self._post_process_arrays()
        lengths = self.orf_lengths.astype(np.int64)
        threshold_keep = apply_length_conditional_threshold(scores, lengths, bins)
        if bins_gbm and gbm_rows is not None and gbm_rows.any():
            gbm_keep = apply_length_conditional_threshold(scores, lengths, bins_gbm)
            threshold_keep = np.where(gbm_rows, gbm_keep, threshold_keep)
        keep = np.where(positive, threshold_keep, True)
        return self[keep]

    def positives(self) -> "PredictionOutput":
        """Only the rows scoring at or above ``confidence_threshold`` (the emitted calls)."""
        if len(self) == 0:
            return self[np.ones(0, dtype=bool)]
        _, positive = self._post_process_arrays()
        return self if positive.all() else self[positive]

    def filter_by_wis(
        self,
        overlap_budget: Optional[int] = None,
        weight_fn: str = "score_x_length",
        cross_strand: bool = True,
    ) -> "PredictionOutput":
        """Genome-wide weighted interval scheduling on positive predictions.

        Resolves overlapping ORFs by picking the maximum-weight non-overlapping
        subset per ``sequence_id``. Negative predictions pass through.
        ``overlap_budget=None`` uses the single-source default (wis.DEFAULT_WIS_OVERLAP_BUDGET).
        """
        from .post_processing.wis import DEFAULT_WIS_OVERLAP_BUDGET, apply_wis

        if overlap_budget is None:
            overlap_budget = DEFAULT_WIS_OVERLAP_BUDGET

        if len(self) == 0:
            return self[np.ones(0, dtype=bool)]

        scores, positive = self._post_process_arrays()
        if not positive.any():
            return self[np.ones(len(self), dtype=bool)]

        pos_idx = np.where(positive)[0]
        wis_keep = apply_wis(
            starts=self.positions[pos_idx, 0].astype(np.int64),
            stops=self.positions[pos_idx, 1].astype(np.int64),
            scores=scores[pos_idx],
            sequence_ids=self.sequence_ids[pos_idx],
            strands=None if cross_strand else self.strands[pos_idx],
            overlap_budget=overlap_budget,
            weight_fn=weight_fn,
            cross_strand=cross_strand,
        )

        keep = np.ones(len(self), dtype=bool)
        keep[pos_idx] = wis_keep
        return self[keep]

    def summary(self) -> Dict[str, Any]:
        """Generate summary statistics."""
        pps = self.predictions_per_sequence()
        pps_values = list(pps.values()) if pps else []
        return {
            "total_predictions": len(self),
            "positive_predictions": self.num_positive,
            "negative_predictions": self.num_negative,
            "positive_rate": self.positive_rate,
            "unique_sequences": self.num_sequences,
            "mean_orf_length": self.mean_orf_length,
            "predictions_per_sequence": {
                "mean": float(np.mean(pps_values)) if pps_values else 0,
                "std": float(np.std(pps_values)) if pps_values else 0,
            },
            "confidence_threshold": self.confidence_threshold,
        }

    def __repr__(self) -> str:
        """String representation."""
        return (
            f"PredictionOutput(n_predictions={len(self)}, "
            f"n_positive={self.num_positive}, "
            f"n_sequences={self.num_sequences}, "
            f"device={self.device})"
        )

    def __str__(self) -> str:
        """Human-readable string."""
        summary = self.summary()
        return (
            f"Prediction Output Summary:\n"
            f"  Total predictions: {summary['total_predictions']:,}\n"
            f"  Positive predictions: {summary['positive_predictions']:,} ({summary['positive_rate']:.1%})\n"
            f"  Unique sequences: {summary['unique_sequences']:,}\n"
            f"  Mean ORF length: {summary['mean_orf_length']:.1f}\n"
            f"  Device: {self.device}"
        )
