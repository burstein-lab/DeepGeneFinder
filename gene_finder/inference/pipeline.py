__all__ = ["GenePredictionPipeline"]

import contextlib
import copy
import errno
import logging
import os
import time
from typing import Callable, List, Optional

import numpy as np
import torch
from tqdm import tqdm

from gene_finder.codon_table import (
    classify_contigs,
    classify_from_set_b_orfs,
    classify_genome,
    start_set_for,
    stop_set_for,
    two_table_switch,
)
from gene_finder.inference.checkpoint_loader import load_checkpoint, load_model, model_params
from gene_finder.inference.export.fuse_bn import fuse_bn_recursively
from gene_finder.preprocess.candidate_windows import MINLEN
from gene_finder.preprocess.orf_api import ORFFinder

from ._orf_helpers import _HAS_CUPY, BACKEND_LABEL, apply_top_k_longest, cp, process_strand_orfs
from .fasta_io import load_sequences_from_fasta
from .inference_config import DETECT_GENETIC_CODE, InferenceConfig
from .prediction_output import PredictionOutput

logger = logging.getLogger(__name__)

# Max bases per bioenc tokenization call in the single-pass scorer (int64 tokens: 16 bytes/base for both strands).
_TOKENIZE_BATCH_BP = 1 << 25

# Default of the scorers' ``valid_len``: use ``cfg.orf_valid_length`` (None is a real value there: no length cap).
_CFG_VALID_LEN = object()


def _empty_scores():
    """``score_candidates``' result when nothing was scored."""
    z = np.empty(0, dtype=np.int64)
    return None, np.empty((0, 2), dtype=np.int64), z, np.empty(0, dtype=np.int8), np.empty(0, dtype=np.int8), 0


# Scalar score threshold when ``InferenceConfig.threshold`` is None (only gates calls when length-bin thresholds are off).
DEFAULT_SCORE_THRESHOLD = 0.5


class GenePredictionPipeline:
    """Gene-prediction inference pipeline (what ``gene-finder predict`` runs).

    Steps: genetic-code detection (``genetic_code="contig"``: NCBI table 11 / 4 / 15 / 25) -> ORF extraction ->
    single-pass neural scoring -> per-stop argmax (best start per stop) -> re-ranker (gradient-boosted, contigs >= ``auto_gbm_min_len`` by default; ``gbm_reranker_enabled``)
    -> weighted-interval scheduling (overlap resolution) -> length-bin thresholds -> optional partial genes at
    contig edges (``partial_genes``). Thresholds, re-ranker and partial-gene assets are loaded from the files next
    to the checkpoint (``<ckpt stem>.thresholds.json``, ``<ckpt stem>.reranker.bin``,
    ``<ckpt stem>.partial/``)."""

    def __init__(
        self,
        cfg: Optional[InferenceConfig] = None,
        model: Optional[torch.nn.Module] = None,
        **kwargs,
    ):
        # A private copy: the pipeline fills in sidecar bins and forces argmax flags when a re-ranker loads, which
        # must not leak into the caller's config (reused for another checkpoint, it kept the first one's bins).
        self.cfg = (
            copy.copy(cfg) if cfg is not None else InferenceConfig()
        )  # fields are reassigned, never mutated in place
        for key, value in kwargs.items():
            if hasattr(self.cfg, key):
                setattr(self.cfg, key, value)
            else:
                raise ValueError(f"Unknown InferenceConfig field: {key!r}")
        # Re-validate after kwargs mutations
        if kwargs:
            self.cfg.__post_init__()

        # Handle device configuration once
        if isinstance(self.cfg.device, str):
            self.device = torch.device(self.cfg.device)
        else:
            self.device = self.cfg.device

        # Store device ID for CUDA operations
        self.device_id = self.device.index if self.device.type == "cuda" and self.device.index is not None else 0

        # Scalar score threshold (cfg.threshold overrides it in _load_model / the in-memory path)
        self.threshold = DEFAULT_SCORE_THRESHOLD
        self.reranker = None  # optional coding-potential GBM re-ranker (checkpoint-load path only)

        # Load model from a checkpoint, or wire up a caller-provided in-memory model
        # (used by the genome-level benchmark and training-time eval). The in-memory
        # path skips BN fusion so scores stay bit-identical to the source model.
        if model is None:
            self._load_model()
            self._load_reranker()
            self._load_threshold_sidecar()
            self._check_gbm_tuning()
        else:
            self.model = model
            if self.cfg.threshold is not None:
                self.threshold = self.cfg.threshold
            self._finalize_model_setup(do_fuse_bn=False)

        # Partial genes: load + verify the bundle now so an incompatible setup fails before scoring (None: turns
        # partial genes off instead).
        self.partial_caller = None
        if getattr(self.cfg, "partial_genes", False) is None:
            from gene_finder.inference.post_processing.partial_genes.predict import OFF_WARNING, UNAVAILABLE

            try:
                self._load_partial_genes()
            except UNAVAILABLE as e:
                logger.warning(OFF_WARNING, e)
            self.cfg.partial_genes = self.partial_caller is not None
        elif getattr(self.cfg, "partial_genes", False):
            self._load_partial_genes()

        # Setup optimizations
        self._setup_optimizations()

    @property
    def resolved_genetic_code(self) -> int:
        """NCBI translation table actually used by the last ``predict()``/``score_candidates()``.

        Equals the classifier's pick in ``genetic_code="file"`` / ``"contig"`` mode and the pinned table
        otherwise (11 if auto-mode has not run yet). Mirrors the C++
        ``InferencePipeline::resolved_genetic_code()``; protein output needs it to translate TGA.
        """
        predicted = getattr(self, "predicted_genetic_code", None)
        if predicted is not None:
            return int(predicted)
        return 11 if self.cfg.genetic_code in DETECT_GENETIC_CODE else int(self.cfg.genetic_code)

    def contig_table(self, index: int) -> int:
        """The table contig ``index`` of the last run was scored under: ``resolved_genetic_code``, except for the
        contigs ``genetic_code="contig"`` gave a table of their own."""
        tables = getattr(self, "contig_genetic_codes", None)
        return self.resolved_genetic_code if tables is None else int(tables[index])

    def _load_threshold_sidecar(self):
        """Load the checkpoint's tuned length thresholds (``<ckpt stem>.thresholds.json``) when the caller left the
        bins at DEFAULT_LENGTH_THRESHOLD_BINS and set no scalar threshold. The one auto-load of the sidecar bins
        (``predict`` relies on it); with a re-ranker loaded, also the GBM-tuned bins for re-ranked contigs."""
        from gene_finder.inference.inference_config import DEFAULT_LENGTH_THRESHOLD_BINS

        cfg = self.cfg
        if not cfg.length_threshold_enabled or cfg.threshold is not None or cfg.length_threshold_bins_gbm:
            return
        if [tuple(b) for b in cfg.length_threshold_bins] != list(DEFAULT_LENGTH_THRESHOLD_BINS):
            return
        from gene_finder.inference.thresholds_sidecar import load_length_threshold_bins, thresholds_sidecar_path

        sidecar = thresholds_sidecar_path(cfg.ckpt_path)
        if not os.path.exists(sidecar):
            return
        cfg.length_threshold_bins = load_length_threshold_bins(sidecar)
        if self.reranker is not None:
            from gene_finder.inference.thresholds_sidecar import load_gbm_tuning_rule

            cfg.length_threshold_bins_gbm = load_length_threshold_bins(sidecar, gbm=True)
            cfg.gbm_tuning = load_gbm_tuning_rule(sidecar)
        logger.info(f"Loaded tuned length thresholds: {sidecar} (gbm={self.reranker is not None})")

    def _check_gbm_tuning(self):
        """Warn when the GBM length bins in use were tuned under a different re-ranking rule (which contigs
        are re-ranked: auto_gbm / auto_gbm_min_len) than this run applies - they would gate calls with bins
        tuned for other contigs. Silent when the rule is unknown (cfg.gbm_tuning is None)."""
        cfg = self.cfg
        if self.reranker is None or not cfg.length_threshold_bins_gbm or not cfg.gbm_tuning:
            return
        from gene_finder.inference.thresholds_sidecar import gbm_tuning_mismatch

        window = cfg.orf_valid_length
        msg = gbm_tuning_mismatch(
            cfg.gbm_tuning,
            cfg.auto_gbm,
            cfg.auto_gbm_min_len,
            orf_min=window[0] if window else MINLEN,
            orf_max=window[1] if window else None,
        )
        if msg:
            logger.warning(f"GBM tuning rule mismatch: {msg}. Re-tune (gene-finder tune-reranker) or match it.")

    def _load_reranker(self):
        """Auto-load the coding-potential GBM re-ranker sidecar (<ckpt stem>.reranker.bin) when enabled."""
        if not self.cfg.gbm_reranker_enabled:
            return
        from gene_finder.inference.reranker import Reranker, find_reranker_sidecar

        path = self.cfg.gbm_reranker_path
        if path and not os.path.exists(path):
            raise FileNotFoundError(errno.ENOENT, "re-ranker not found", path)
        if not path and self.cfg.ckpt_path:
            path = find_reranker_sidecar(self.cfg.ckpt_path)
        if path and os.path.exists(path):
            self.reranker = Reranker.load(path)
            # it needs one row per stop (see _apply_reranker): forced once a re-ranker is loaded, as in C++
            self.cfg.max_score_per_stop_frame = True
            self.cfg.keep_argmax_with_wis = True
            logger.info(f"Loaded coding-potential GBM re-ranker: {path}")

    @staticmethod
    def _assert_one_row_per_stop(pos, seqids, strands):
        """Guard the re-ranker's precondition: at most one candidate per biological stop (see
        :meth:`_apply_reranker`)."""
        bio_stop = np.where(strands == 1, pos[:, 1], pos[:, 0])
        keys = np.stack([seqids, strands, bio_stop], axis=1)
        if len(np.unique(keys, axis=0)) != len(keys):
            raise RuntimeError(
                "GBM re-ranker received competing starts for the same biological stop. It must run "
                "on per-stop argmax survivors - call filter_most_probable_by_stop(compact=True) "
                "first (max_score_per_stop_frame must be on). See gene_finder_cpp/src/pipeline_output.cpp "
                "(apply_reranker) for the C++ mirror of this contract."
            )

    def _load_partial_genes(self):
        """Load the partial-gene bundle (``cfg.partial_genes_bundle`` or ``<ckpt stem>.partial/v3_bundle.json``)
        and refuse configurations it was not fitted under (see ``post_processing.partial_genes.predict.check_config``).
        """
        from gene_finder.inference.post_processing.partial_genes.core import PartialGeneCaller
        from gene_finder.inference.post_processing.partial_genes.predict import (
            check_config,
            load_bundle,
            resolve_bundle_path,
        )

        path = resolve_bundle_path(self.cfg.partial_genes_bundle, self.cfg.ckpt_path)
        bundle = load_bundle(path)
        check_config(self.cfg, bundle)
        self.partial_caller = PartialGeneCaller(bundle)
        logger.info(f"Partial genes: bundle {path} (sha256 {bundle.sha256[:12]}, params {bundle.params})")

    def _score_open3(self, sequences, table):
        """Score the 3'-open candidates (start codon .. frame-aligned 3' edge, no stop) of ``sequences``.

        A separate scoring call, so the complete candidates' scores are exactly those of a run without partial
        genes; no ``orf_valid_length`` cap (the C++ engine scores every 3'-open candidate >= 90 bp).
        Returns ``(candidate rows (N, 4) [seq, start, edge, strand] in enumeration order, raw scores (N,), NaN if
        a row was not scored)``."""
        from gene_finder.inference.post_processing.partial_genes.candidates import open3_orf_data

        if np.ndim(table):  # one per contig: each table's contigs, back in contig order
            parts = []
            for t in np.unique(table).tolist():
                part = open3_orf_data([s if u == t else "" for s, u in zip(sequences, table)], t)
                parts.append(np.asarray(part).reshape(-1, 4))
            rows = np.concatenate(parts)
            rows = rows[np.argsort(rows[:, 0], kind="stable")]
        else:
            rows = open3_orf_data(sequences, table)
        scores = np.full(len(rows), np.nan)
        if not len(rows):
            return rows, scores
        res = self._score_single_pass(rows, sequences, lambda *_: None, valid_len=None)
        logits, positions = res[0], res[1]
        if logits is None or not len(positions):
            return rows, scores
        p = PredictionOutput(logits=logits, positions=positions, sequence_ids=res[2], strands=res[3], frames=res[4])
        prob = p.probabilities[:, 1].cpu().numpy().astype(np.float32)
        where = {(int(s), int(a), int(b), int(t)): k for k, (s, a, b, t) in enumerate(rows.tolist())}
        for (a, b), s, t, v in zip(p.positions.tolist(), p.sequence_ids.tolist(), p.strands.tolist(), prob.tolist()):
            k = where.get((int(s), int(a), int(b), int(t)))
            if k is not None:
                scores[k] = v
        return rows, scores

    @staticmethod
    def _row_snapshot(output) -> dict:
        """Flat copy (seq, start, stop, strand, float32 score) of a PredictionOutput's rows."""
        if len(output) == 0:
            z = np.zeros(0, np.int64)
            return dict(seq=z, start=z, stop=z, strand=z, score=np.zeros(0, np.float32))
        pos = np.asarray(output.positions)
        return dict(
            seq=np.asarray(output.sequence_ids, np.int64).copy(),
            start=pos[:, 0].astype(np.int64),
            stop=pos[:, 1].astype(np.int64),
            strand=np.asarray(output.strands, np.int64).copy(),
            score=output.probabilities[:, 1].detach().cpu().numpy().astype(np.float32).copy(),
        )

    def _reranked_contigs(self, sequences):
        """Per-sequence bool: does the GBM re-score this contig? (auto_gbm skips contigs < auto_gbm_min_len.)"""
        if self.reranker is None:
            return np.zeros(len(sequences), dtype=bool)
        if not self.cfg.auto_gbm:
            return np.ones(len(sequences), dtype=bool)
        return np.array([len(seq) >= self.cfg.auto_gbm_min_len for seq in sequences], dtype=bool)

    def _apply_reranker(self, output, sequences):
        """Re-score per-stop survivors with the GBM (argmax -> RE-RANK -> WIS -> length threshold). Overwrites
        each candidate's logits so downstream softmax(...)[:,1] equals the re-ranked P(gene).

        Every row it is handed is re-scored, so callers MUST pass an output the argmax has already
        compacted (``filter_most_probable_by_stop(compact=True)``) - one row per biological stop.
        Masked (not dropped) argmax losers would come back with fresh scores and compete in WIS, moving
        starts and emitting two calls for one gene."""
        pos = np.asarray(output.positions)
        if len(pos) == 0:
            return output
        seqids = np.asarray(output.sequence_ids, dtype=np.int64)
        strands = np.asarray(output.strands, dtype=np.int64)
        self._assert_one_row_per_stop(pos, seqids, strands)
        probs = output.probabilities
        nn_score = (probs[:, 1].detach().cpu().numpy() if torch.is_tensor(probs) else np.asarray(probs)[:, 1]).astype(
            np.float32
        )
        new = nn_score.copy()
        reranked = self._reranked_contigs(sequences)
        # Rows grouped by contig with one stable argsort: each group keeps its rows in input order, exactly the
        # rows (and order) a per-contig boolean mask would select.
        order = np.argsort(seqids, kind="stable")
        sids, starts = np.unique(seqids[order], return_index=True)
        for sid, m in zip(sids, np.split(order, starts[1:])):
            seq = sequences[int(sid)]
            # adaptive: skip the GBM on short/fragmented contigs (keep the network score there)
            if not reranked[int(sid)]:
                continue
            coords = np.column_stack([pos[m, 0], pos[m, 1], strands[m]]).astype(np.int64)
            # the coding table trains on the ORFs of the contig's own table (as the C++ re-ranker)
            new[m] = self.reranker.rescore(coords, nn_score[m], seq, self.device, table=self.contig_table(int(sid)))
        eps = 1e-6
        new = np.clip(new, eps, 1.0 - eps)
        logits = torch.zeros((len(new), 2), dtype=torch.float32, device=output.logits.device)
        logits[:, 1] = torch.from_numpy(np.log(new / (1.0 - new)).astype(np.float32)).to(logits.device)
        output.logits = logits  # __setattr__ invalidates cached probabilities/predictions
        return output

    def _load_model(self):
        """Load and configure model from checkpoint using the model registry."""
        logger.info(f"Loading checkpoint from {self.cfg.ckpt_path}")
        ckpt = load_checkpoint(self.cfg.ckpt_path)
        if not model_params(ckpt):
            raise ValueError("Checkpoint missing model config. Cannot instantiate model without parameters.")
        model_name = ckpt.get("config", {}).get("model", {}).get("name", self.cfg.model_name)
        logger.info(f"Loading {model_name} from checkpoint")
        self.model = load_model(self.cfg.ckpt_path, device="cpu", model_name=self.cfg.model_name, ckpt=ckpt)

        # Score gate: length-bin thresholds (default; logged when the sidecar loads) or a scalar threshold.
        self.threshold = DEFAULT_SCORE_THRESHOLD if self.cfg.threshold is None else self.cfg.threshold
        if self.cfg.threshold is not None:
            logger.info(f"Using scalar score threshold: {self.threshold:.4f}")
        elif not self.cfg.length_threshold_enabled:
            logger.info(f"Using default scalar score threshold: {self.threshold:.4f}")

        del ckpt  # Free memory

        self._finalize_model_setup(do_fuse_bn=True)

    def _finalize_model_setup(self, do_fuse_bn: bool = True):
        """Shared post-load model configuration, used by both the checkpoint loader and
        in-memory model injection: eval()/device move, optional BN fusion, and the AMP plan.
        """
        self.model.eval()
        self.model.to(self.device)

        if do_fuse_bn:
            self.model = fuse_bn_recursively(self.model)

        # Get device info
        first_param = next(self.model.parameters(), None)
        self.model_device = first_param.device if first_param is not None else self.device
        self.model_dtype = first_param.dtype if first_param is not None else torch.float32
        self.amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": None}[self.cfg.precision]
        self.amp_enabled = (
            self.amp_dtype is not None and self.model_dtype == torch.float32 and self.model_device.type == "cuda"
        )

    def _setup_optimizations(self):
        """Setup performance optimizations."""
        if self.model_device.type == "cuda":
            # CUDA settings
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False

            # Tensor cores
            # Set both ways: these flags are process-global, so a pipeline asking for true fp32 must
            # switch TF32 off again after an earlier pipeline in the same process turned it on.
            torch.backends.cuda.matmul.allow_tf32 = bool(self.cfg.use_tensor_cores)
            torch.backends.cudnn.allow_tf32 = bool(self.cfg.use_tensor_cores)
            torch.set_float32_matmul_precision("high" if self.cfg.use_tensor_cores else "highest")
            if self.cfg.use_tensor_cores:
                logger.info("Tensor cores enabled")

            # Memory setup
            self._setup_gpu()

    def _setup_gpu(self):
        """Configure GPU settings."""
        # PyTorch memory
        torch.cuda.set_per_process_memory_fraction(self.cfg.gpu_memory_fraction, self.device_id)

        # CuPy memory (only when cupy is available)
        if _HAS_CUPY:
            with cp.cuda.Device(self.device_id):
                mempool = cp.get_default_memory_pool()
                mempool.set_limit(size=int(cp.cuda.Device(self.device_id).mem_info[1] * self.cfg.gpu_memory_fraction))

    def _extract_all_orfs(self, sequences: List[str], table: Optional[int] = None) -> np.ndarray:
        """Extract all ORFs in a memory-efficient manner.

        ``table`` pins the NCBI table whose stop set drives ORFFinder; ``None`` uses the configured
        ``genetic_code``. When that is ``"file"`` or ``"contig"`` we drive ORFFinder with the *set-B* stop codons
        ``{TAA, TAG}`` (tables 4/25) - the classifier input; ``score_candidates`` then re-extracts
        under set A if it picks table 11.
        """
        all_orf_batches = []
        forward_strand_count = 0
        reverse_strand_count = 0

        # Resolve stop and start codons from the requested / configured genetic code.
        if table is None:
            detect = self.cfg.genetic_code in DETECT_GENETIC_CODE
            table = 4 if detect else int(self.cfg.genetic_code)  # 4: {TAA, TAG} == set B
        stop_codons = stop_set_for(int(table))
        start_codons = start_set_for(int(table))

        # Create ORFFinder instance once
        # Use min length from orf_valid_length config if available, otherwise the candidate floor (90)
        min_orf_len = self.cfg.orf_valid_length[0] if self.cfg.orf_valid_length else MINLEN
        orf_finder = ORFFinder(
            start_codons=start_codons,
            stop_codons=stop_codons,
            min_len=min_orf_len,
            max_n_fraction=self.cfg.max_n_fraction,
        )

        iterator = range(0, len(sequences), self.cfg.orf_extraction_batch_size)
        if self.cfg.tqdm_bar:
            iterator = tqdm(iterator, desc=f"Extracting ORFs ({BACKEND_LABEL})", mininterval=self.cfg.mininterval)

        for batch_start in iterator:
            batch_end = min(batch_start + self.cfg.orf_extraction_batch_size, len(sequences))
            batch_sequences = sequences[batch_start:batch_end]
            if not batch_sequences:
                continue

            # Match ORFFinder's backend (CUDA whenever orf_api picked it, regardless of the torch device), so
            # offsets/lengths must too. _HAS_CUPY is False when CuPy imports but no GPU is usable.
            xp = cp if _HAS_CUPY else np
            ctx = cp.cuda.Device(self.device_id) if xp is cp else contextlib.nullcontext()

            with ctx:
                lengths = xp.asarray([len(s) for s in batch_sequences], dtype=np.int64)
                offsets = xp.zeros(len(batch_sequences) + 1, dtype=np.int64)
                offsets[1:] = xp.cumsum(lengths)

                # Extract ORFs using ORFFinder
                concatenated_seq = "".join(batch_sequences)
                results = orf_finder.find(concatenated_seq)

                # The ORF length window (cfg.orf_valid_length) is applied later, by the scorer.
                f_starts, f_stops = results.forward.starts, results.forward.stops
                r_starts, r_stops = results.reverse.starts, results.reverse.stops

                # Process both strands with identical logic (coordinates already mapped)
                forward_strand_count += process_strand_orfs(
                    f_starts, f_stops, 1, offsets, lengths, batch_start, all_orf_batches
                )
                reverse_strand_count += process_strand_orfs(
                    r_starts, r_stops, -1, offsets, lengths, batch_start, all_orf_batches
                )

        if _HAS_CUPY:
            cp.get_default_memory_pool().free_all_blocks()

        if not all_orf_batches:
            logger.warning("No ORFs found on either strand")
            return np.empty((0, 4), dtype=np.int32)

        final_result = np.concatenate(all_orf_batches, axis=0)
        total_count = len(final_result)

        logger.info(
            f"ORF extraction: {forward_strand_count:,} forward + {reverse_strand_count:,} reverse = {total_count:,} ORFs"
        )

        if logger.isEnabledFor(logging.DEBUG):
            expected_total = forward_strand_count + reverse_strand_count
            if total_count != expected_total:
                logger.debug(f"ORF count mismatch: expected {expected_total}, got {total_count}")
            unique_strands, strand_counts = np.unique(final_result[:, 3], return_counts=True)
            strand_distribution = dict(zip(unique_strands, strand_counts))
            if 1 in strand_distribution and strand_distribution[1] != forward_strand_count:
                logger.debug(
                    f"Forward strand count: expected {forward_strand_count}, got {strand_distribution.get(1, 0)}"
                )
            if -1 in strand_distribution and strand_distribution[-1] != reverse_strand_count:
                logger.debug(
                    f"Reverse strand count: expected {reverse_strand_count}, got {strand_distribution.get(-1, 0)}"
                )

        return final_result

    @torch.inference_mode()
    def predict(
        self,
        fasta_path: str,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> PredictionOutput:
        """Run inference pipeline with comprehensive validation and timing.

        Args:
            fasta_path: Path to FASTA file.
            progress_callback: Optional ``(fraction, description)`` callback for
                progress tracking. ``fraction`` ranges from 0.0 to 1.0.

        Returns:
            A :class:`PredictionOutput` holding every scored candidate that survived post-processing:
            ``positions`` (N, 2) as 0-based half-open ``[start, stop)`` on the forward strand, ``strands``,
            ``frames``, ``sequence_ids`` / ``sequence_names``, and ``logits`` (``probabilities`` / ``predictions``
            apply ``confidence_threshold``). With ``partial_genes`` it is a ``PartialGenesOutput`` instead (complete
            + partial calls in output order: ``starts`` / ``stops`` / ``strands`` / ``frames`` / ``scores`` and a
            ``partial`` code per gene). Both have ``to_dataframe()``; the writers in ``inference.output_writers``
            produce files (the CLI writes 1-based closed coordinates by default).
        """
        _progress = progress_callback or (lambda *_: None)

        start_time = time.time()
        _progress(0.0, "Loading FASTA...")
        self.predicted_genetic_code = None  # an empty FASTA returns before scoring: drop the previous file's table
        self.contig_genetic_codes = None
        sequences, sequence_names = load_sequences_from_fasta(fasta_path)
        self.last_input_bp = sum(map(len, sequences))  # predict's summary (Mbp/s) and --run-summary
        self.last_input_contigs = len(sequences)

        if not sequences:
            if getattr(self, "partial_caller", None) is not None:  # same schema (partial column) as a non-empty run
                from gene_finder.inference.post_processing.partial_genes.predict import PartialGenesOutput

                return PartialGenesOutput([], [], [], [], [], [], [], [], [])
            return PredictionOutput()

        # ORF EXTRACTION + NEURAL SCORING - delegated to the shared scoring core.
        scored = self.score_candidates(sequences, progress_callback=_progress)
        final_logits, final_positions = scored[:2]

        if final_logits is None or len(final_positions) == 0:
            if getattr(self, "partial_caller", None) is not None:  # no complete candidate; partial genes still possible
                empty = PredictionOutput()
                return self._call_partial_genes(sequences, sequence_names, self._row_snapshot(empty), empty, _progress)
            return PredictionOutput()
        result_count = len(final_positions)

        # No torch.cuda.empty_cache() here: it would force re-allocation overhead
        # when the pipeline is reused across multiple files.
        total_time = time.time() - start_time
        if self.cfg.tqdm_bar:
            logger.info(f"Total pipeline time: {total_time:.2f}s ({result_count:,} results)")

        output, partial_rows = self._post_process(scored, sequences, sequence_names)
        if getattr(self, "partial_caller", None) is not None:
            output = self._call_partial_genes(sequences, sequence_names, partial_rows, output, _progress)
        _progress(1.0, "Done")
        return output

    def _score_two_tables(self, sequences, unclear, tables):
        """Two-table scoring: score the ``unclear`` contigs under tables 11 and 4 and set the ones that score better
        under table 4 in ``tables`` (complete genes only, also with ``partial_genes``)."""
        contigs = [sequences[i] for i in unclear]
        sums = {}
        for table in (4, 11):
            trial = copy.copy(self)  # shares the model; its own settings and per-run attributes
            trial.cfg = copy.copy(self.cfg)
            trial.cfg.genetic_code, trial.cfg.two_table_scoring, trial.cfg.tqdm_bar = table, False, False
            trial.partial_caller = None
            sums[table] = np.zeros(len(contigs))
            scored = trial.score_candidates(contigs)
            if scored[0] is None or len(scored[1]) == 0:
                continue
            genes, _ = trial._post_process(scored, contigs, [str(i) for i in unclear])
            if len(genes):
                pos = np.asarray(genes.positions, dtype=np.int64).reshape(-1, 2)
                weight = genes.probabilities[:, 1].double().cpu().numpy() * (pos[:, 1] - pos[:, 0])
                np.add.at(sums[table], np.asarray(genes.sequence_ids, dtype=np.int64), weight)
        for k, i in enumerate(unclear):
            if two_table_switch(sums[11][k], sums[4][k]):
                tables[i] = 4

    def _post_process(self, scored, sequences, sequence_names):
        """The scored candidates' gene calls: per-stop argmax, re-ranker, WIS, thresholds -> ``(output, the argmax
        survivors before the re-ranker, for partial genes)``."""
        final_logits, final_positions, final_sequence_ids, final_strands, final_frames, _ = scored
        # Map numeric sequence indices to actual FASTA record names
        seq_id_array = np.array(final_sequence_ids, dtype=np.int64)
        name_array = np.array(sequence_names)
        mapped_names = name_array[seq_id_array] if len(seq_id_array) > 0 else np.empty(0, dtype=object)

        # Score gate: the length bins by default (the scalar is bypassed, threshold 0, so long ORFs can clear
        # the more lenient long-length bins); the scalar threshold only with length bins off. The two never stack.
        effective_threshold = 0.0 if self.cfg.length_threshold_enabled else self.threshold
        output = PredictionOutput(
            logits=final_logits,
            positions=final_positions,
            sequence_ids=final_sequence_ids,
            strands=final_strands,
            frames=final_frames,
            sequence_names=mapped_names,
            config=self.cfg,
            confidence_threshold=effective_threshold,
        )
        if self.cfg.max_score_per_stop_frame:
            # compact=True drops the losers (masking is not enough: see _apply_reranker), as the C++ engine does
            output = output.filter_most_probable_by_stop(compact=True)
        # partial genes: snapshot the raw argmax survivors (the partial-gene step's C rows) before the re-ranker rewrites scores
        partial_rows = self._row_snapshot(output) if getattr(self, "partial_caller", None) is not None else None
        if self.reranker is not None:
            output = self._apply_reranker(output, sequences)
        # WIS before the length threshold: the order the thresholds are tuned in (tune_length_cond runs on WIS
        # survivors), so they apply as tuned (wiki/How-It-Works.md#post-processing).
        if self.cfg.wis_enabled:
            output = output.filter_by_wis(
                overlap_budget=self.cfg.wis_overlap_budget,
                weight_fn=self.cfg.wis_weight_fn,
                cross_strand=self.cfg.wis_cross_strand,
            )
        if self.cfg.length_threshold_enabled:
            # GBM-tuned bins only where the GBM re-scored; contigs it skipped keep the network score and its bins.
            gbm_rows = None
            if self.cfg.length_threshold_bins_gbm and self.reranker is not None and len(output):
                gbm_rows = self._reranked_contigs(sequences)[np.asarray(output.sequence_ids, dtype=np.int64)]
            output = output.filter_by_length_conditional(
                self.cfg.length_threshold_bins, bins_gbm=self.cfg.length_threshold_bins_gbm, gbm_rows=gbm_rows
            )
        # Emit calls only: rows re-scored below the scalar threshold (scalar mode) are not genes.
        return output.positives(), partial_rows

    def _call_partial_genes(self, sequences, sequence_names, partial_rows, engine_output, _progress):
        """Partial genes on top of the engine's calls -> :class:`PartialGenesOutput` (complete + partial calls)."""
        from gene_finder.inference.post_processing.partial_genes.predict import call_partial_genes

        _progress(0.95, "Partial genes...")
        t0 = time.time()
        table = self.resolved_genetic_code
        if getattr(self, "contig_genetic_codes", None) is not None:
            table = self.contig_genetic_codes
        o3_rows, o3_scores = self._score_open3(sequences, table)
        out = call_partial_genes(
            self.partial_caller,
            sequences,
            sequence_names,
            partial_rows,
            self._row_snapshot(engine_output),
            o3_rows,
            o3_scores,
            table,
            reranked=self._reranked_contigs(sequences),
        )
        logger.info(f"Partial genes: {out.summary()} ({len(o3_rows):,} 3'-open candidates, {time.time() - t0:.2f}s)")
        return out

    @torch.inference_mode()
    def score_candidates(self, sequences, orf_data=None, progress_callback=None):
        """Extract (when needed) and neural-score all candidate ORFs for ``sequences``.

        The shared scoring core used by :meth:`predict` and the genome-level benchmark
        (``evaluation.genome_eval``). Runs ORF extraction (+ codon-table auto-detection in
        ``auto`` mode), early length and top-K filtering, then amortized single-pass scoring. Returns the flat per-ORF
        tuple ``(logits, positions, sequence_ids, strands, frames, n_samples)`` - numpy arrays
        ``positions`` (N, 2) int64, ``sequence_ids`` int64, ``strands`` / ``frames`` int8 (no per-candidate
        Python objects; ``logits`` is None and the arrays empty when nothing was scored) - with **no**
        thresholding, post-processing (WIS / length / stop-NMS), name mapping, or file
        output - callers build a :class:`PredictionOutput` and apply gates themselves.

        Pass precomputed ``orf_data`` (N, 4) ``[seq_idx, start, stop, strand]`` to reuse an
        existing candidate set and skip extraction/classification.
        """
        _progress = progress_callback or (lambda *_: None)
        _empty = _empty_scores()
        self.predicted_genetic_code = None  # never report a previous call's table (early returns below)
        self.contig_genetic_codes = None  # per contig, only where they differ (genetic_code="contig")

        if orf_data is None:
            _progress(0.05, f"Extracting ORFs ({BACKEND_LABEL})...")
            orf_start = time.time()
            orf_data = self._extract_all_orfs(sequences)  # seq_idx, start, stop, strand
            orf_time = time.time() - orf_start
            detect = self.cfg.genetic_code in DETECT_GENETIC_CODE
            # No early return on an empty set-B scan when detecting: the classifier still picks a table, and a
            # table-11 contig can hold TGA-terminated ORFs only (the C++ engine scores those too).
            if len(orf_data) == 0 and not detect:
                return _empty

            # CODON-TABLE CLASSIFICATION STAGE
            # In file / contig mode _extract_all_orfs ran ORFFinder with the set-B stops {TAA, TAG}. Here we classify, then
            #   * table 11 (the typical bacterial case): re-extract under set A {TAA, TAG, TGA};
            #   * table 15 (TAG is sense): re-extract under {TAA, TGA};
            #   * tables 4 and 25 (TGA is sense): keep the set-B ORFs.
            # In contig mode that choice is made per contig.
            # A pinned table was extracted under its own stop set already.
            if detect:
                # The genome scan (identify-table; the C++ engine's classify_scan) counts statistics the set-B ORF
                # list misses: a TGA-closed set-A ORF inside a set-B ORF that runs off a contig end (no TAA/TAG
                # before the end, so ORFFinder lists no set-B ORF there), and the N-rich ORFs ORFFinder drops
                # (max_n_fraction). So scan whenever that can matter -- more than one contig (many contig ends) or
                # any N. A single N-free contig (a finished genome) keeps the faster ORF-list path: only its two
                # ends differ.
                scan = len(sequences) != 1 or (
                    self.cfg.max_n_fraction < 1.0 and any("N" in s or "n" in s for s in sequences)
                )
                tables = None
                if self.cfg.genetic_code == "contig":
                    unclear = [] if self.cfg.two_table_scoring else None
                    classify_result, tables = classify_contigs(sequences, None if scan else orf_data, unclear)
                    if unclear:
                        self._score_two_tables(sequences, unclear, tables)
                elif scan:
                    classify_result = classify_genome(("", s) for s in sequences)
                else:
                    classify_result, _ = classify_from_set_b_orfs(sequences, orf_data, return_set_a=False)
                self.predicted_genetic_code = classify_result.best_table
                if tables is not None and len(tables):
                    codes, counts = np.unique(tables, return_counts=True)
                    if len(codes) == 1:
                        self.predicted_genetic_code = int(codes[0])
                    else:
                        self.contig_genetic_codes = tables
                        logger.info(
                            "Contigs per NCBI table: %s", ", ".join(f"{c}: {n:,}" for c, n in zip(codes, counts))
                        )
                logger.info(
                    "Codon-table classifier: predicted NCBI table %d "
                    "(confidence=%.3f, long_ratio=%.3f, in-frame TGA rate=%.4f, decision=%s%s)",
                    classify_result.best_table,
                    classify_result.confidence,
                    classify_result.long_ratio,
                    classify_result.in_frame_tga_rate,
                    classify_result.method,
                    (
                        f": rule {classify_result.rule_table}, TGA read-through "
                        f"{classify_result.readthrough_continued}/{classify_result.readthrough_sites}"
                        if classify_result.method == "readthrough"
                        else ""
                    ),
                )
                # Tables 4 / 25 keep the set-B ORFs. Tables 11 and 15 have other stops: re-extract natively under those,
                # as the C++ engine does (it rebuilds its ORF finder for the classifier's table). Do NOT use the
                # classifier's set_a_orfs (set-B ORFs split at internal TGAs): a TGA-terminated ORF whose set-B ORF
                # would close at a TAA/TAG past the contig end is never found under set B, so the split silently
                # loses it.
                t_a = time.time()
                per_contig = self.contig_genetic_codes
                if per_contig is None:
                    if self.predicted_genetic_code in (11, 15):
                        orf_data = self._extract_all_orfs(sequences, table=self.predicted_genetic_code)
                else:  # each contig's ORFs under its own table
                    parts = [orf_data[~np.isin(per_contig[orf_data[:, 0]], (11, 15))]]
                    for table in (11, 15):
                        if (per_contig == table).any():
                            own = self._extract_all_orfs(sequences, table=table)
                            parts.append(own[per_contig[own[:, 0]] == table])
                    orf_data = np.concatenate(parts)
                    orf_data = orf_data[np.argsort(orf_data[:, 0], kind="stable")]
                orf_time += time.time() - t_a
            if len(orf_data) == 0:
                return _empty
        else:
            orf_data = np.asarray(orf_data)
            orf_time = 0.0

        # Early length filtering to avoid encoding ORFs that will be discarded
        if self.cfg.orf_valid_length:
            orf_lengths = orf_data[:, 2] - orf_data[:, 1]
            min_len, max_len = self.cfg.orf_valid_length
            length_mask = (orf_lengths >= min_len) & (orf_lengths <= max_len)
            filtered_count = len(orf_data) - length_mask.sum()
            if filtered_count > 0:
                orf_data = orf_data[length_mask]
                logger.debug(f"Early ORF length filter: removed {filtered_count:,} ORFs outside [{min_len}, {max_len}]")

        # Pre-scoring top-K-longest filter (opt-in; 0 = disabled).
        if self.cfg.top_k_per_stop_frame > 0:
            pre_k = len(orf_data)
            orf_data = apply_top_k_longest(orf_data, self.cfg.top_k_per_stop_frame)
            removed = pre_k - len(orf_data)
            if removed > 0:
                logger.debug(
                    f"Pre-scoring top-{self.cfg.top_k_per_stop_frame} filter: removed "
                    f"{removed:,} ORFs (kept {len(orf_data):,} of {pre_k:,})"
                )

        orf_count = len(orf_data)
        if self.cfg.tqdm_bar:
            logger.info(f"ORF extraction: {orf_count:,} ORFs in {orf_time:.2f}s")

        if logger.isEnabledFor(logging.DEBUG):
            if orf_data.shape[1] != 4:
                logger.debug(f"ORF data should have 4 columns, got {orf_data.shape[1]}")
            valid_strands = np.isin(orf_data[:, 3], [1, -1])
            if not valid_strands.all():
                logger.debug(f"Invalid strand values found: {np.unique(orf_data[~valid_strands, 3])}")

        # SCORING STAGE - amortized single-pass; returns flat per-ORF arrays.
        _progress(0.15, "Encoding sequences...")
        return self._score_single_pass(orf_data, sequences, _progress)

    def _score_single_pass(self, orf_data, sequences, _progress, valid_len=_CFG_VALID_LEN):
        """Amortized single-pass scoring: ``(logits, positions, sequence_ids, strands, frames, n_samples)``.

        Encodes each ``(sequence, strand)``'s upstream tower **once per budget-bounded segment** and slices
        per-ORF feature windows out of it, instead of re-encoding a window per ORF. Segmentation
        (``score_orfs_single_pass_streamed``) keeps peak memory ``O(segment * C)`` so arbitrarily long chromosomes
        don't OOM, while every position is still encoded ~once. The start tower runs per ORF. ``valid_len``: the
        ``(min, max)`` ORF length window (default ``cfg.orf_valid_length``; None = no cap).
        """
        import bioenc

        from gene_finder.inference.single_pass import score_orfs_single_pass_streamed

        model, dev = self.model, self.model_device
        if valid_len is _CFG_VALID_LEN:
            valid_len = self.cfg.orf_valid_length
        uses_feat = getattr(model, "uses_features", False)
        sub_batch = max(1, int(self.cfg.batch_size))
        map_budget = int(self.cfg.single_pass_map_budget_bytes)

        # Pre-encode both strands (k=1 tokens).
        # Tokenized in sequence batches of <= _TOKENIZE_BATCH_BP bases: bioenc returns int64 tokens, so one call over a
        # whole metagenome needs 16 bytes/base at once; per batch they are narrowed to uint8 right away.
        # Tokens are per-sequence, so the result is identical to a single call.
        fwd_enc, rev_enc = [], []
        i = 0
        while i < len(sequences):
            j, bp = i, 0
            while j < len(sequences) and (j == i or bp + len(sequences[j]) <= _TOKENIZE_BATCH_BP):
                bp += len(sequences[j])
                j += 1
            seq_bytes = [s.upper().encode() for s in sequences[i:j]]
            buf = np.frombuffer(b"".join(seq_bytes), dtype=np.uint8)
            lengths = np.array([len(s) for s in seq_bytes], dtype=np.int64)
            fwd_list, rev_list = bioenc.batch_tokenize_dna_both(buf, lengths, k=1, stride=1)
            fwd_enc += [np.asarray(e, dtype=np.uint8) for e in fwd_list]
            rev_enc += [np.asarray(e, dtype=np.uint8) for e in rev_list]
            del seq_bytes, buf, fwd_list, rev_list
            i = j
        seq_len = [len(s) for s in sequences]
        if uses_feat:
            from gene_finder.preprocess.codon_features import codon_gc_features_torch

        # Group ORF rows by (seq_idx, strand); orient coords into the reading-frame array so the streamed single-pass
        # scorer slices directly; rows outside orf_valid_length are dropped. Vectorized and kept as numpy (no
        # per-candidate Python objects: a metagenome can have millions of candidates); groups in first-appearance
        # order, rows within a group in input order (this order defines the output row order).
        od = np.asarray(orf_data)
        if len(od) == 0:
            return _empty_scores()
        o_si, o_a, o_b, o_st = (od[:, k].astype(np.int64) for k in range(4))
        olen = o_b - o_a
        keep = np.ones(len(od), dtype=bool)
        if valid_len:
            keep &= (olen >= valid_len[0]) & (olen <= valid_len[1])
        rows = np.flatnonzero(keep)
        if len(rows) == 0:
            return _empty_scores()
        gkey = o_si[rows] * 2 + (o_st[rows] == 1)
        _, first, inv = np.unique(gkey, return_index=True, return_inverse=True)
        rank = np.empty(len(first), dtype=np.int64)
        rank[np.argsort(first, kind="stable")] = np.arange(len(first))
        row_rank = rank[inv.reshape(-1)]
        rows = rows[np.argsort(row_rank, kind="stable")]  # scoring (= output) order
        bounds = np.flatnonzero(np.diff(np.sort(row_rank, kind="stable"))) + 1
        g_lo = np.concatenate(([0], bounds))
        g_hi = np.concatenate((bounds, [len(rows)]))
        del gkey, inv, row_rank, keep, olen

        seq_len_np = np.asarray(seq_len, dtype=np.int64)
        r_si, r_a, r_b, r_st = o_si[rows], o_a[rows], o_b[rows], o_st[rows]
        r_L = seq_len_np[r_si]
        fwd = r_st == 1
        r_os = np.where(fwd, r_a, r_L - r_b)  # reading-orientation coords
        r_oe = np.where(fwd, r_b, r_L - r_a)
        # Six-frame index, vectorized: forward start % 3; reverse 3 + (L - stop) % 3 (numpy % floors like Python's)
        frames = np.where(fwd, r_a % 3, 3 + (r_L - r_b) % 3).astype(np.int8)
        positions = np.stack([r_a, r_b], axis=1)
        sequence_ids, strands = r_si, r_st.astype(np.int8)
        del r_L, fwd

        logits_list = []

        def amp():
            return torch.amp.autocast(enabled=self.amp_enabled, device_type=dev.type, dtype=self.amp_dtype)

        n_groups = len(g_lo)
        with torch.inference_mode():
            for gi in range(n_groups):
                lo_i, hi_i = int(g_lo[gi]), int(g_hi[gi])
                si, st = int(r_si[lo_i]), int(r_st[lo_i])
                contig_np = fwd_enc[si] if st == 1 else rev_enc[si]
                contig = torch.from_numpy(contig_np.astype(np.int64)).to(dev)
                g_os, g_oe = r_os[lo_i:hi_i], r_oe[lo_i:hi_i]
                oriented = list(zip(g_os.tolist(), g_oe.tolist()))
                fv_t = None
                if uses_feat:
                    # Batched, on-device codon-GC over the reading-oriented spans (os, oe); contig is already the
                    # strand-oriented device token tensor.
                    lo = torch.from_numpy(np.ascontiguousarray(g_os)).to(dev)
                    hi = torch.from_numpy(np.ascontiguousarray(g_oe)).to(dev)
                    fv_t = codon_gc_features_torch(contig, lo, hi)
                with amp():
                    o = score_orfs_single_pass_streamed(
                        model, contig, oriented, fv=fv_t, map_budget_bytes=map_budget, sub_batch=sub_batch
                    )
                logits_list.append(o.float().to("cpu"))
                del contig, oriented
                _progress(0.2 + 0.7 * ((gi + 1) / n_groups), "Running inference (single-pass)...")
        # Once, after all (contig, strand) groups (not per group: a metagenome has many groups).
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return torch.cat(logits_list, dim=0), positions, sequence_ids, strands, frames, len(positions)
