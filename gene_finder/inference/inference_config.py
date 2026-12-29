"""Inference configuration dataclass with device, batching, and ORF parameters."""

import logging
import typing
from dataclasses import dataclass, field, fields
from numbers import Integral, Real

from gene_finder.inference.post_processing.constants import DEFAULT_WIS_OVERLAP_BUDGET
from gene_finder.utils.runtime import resolve_device

logger = logging.getLogger(__name__)

# genetic_code settings that read the table(s) from the sequence: one per contig, one per file.
DETECT_GENETIC_CODE = ("contig", "file")

# Fallback length-conditional score thresholds (no re-ranker, WIS overlap budget 60), used only when a
# checkpoint has no ``<ckpt stem>.thresholds.json`` sidecar; every shipped model has one, and its bins replace these.
# Ordered ``(max_length, threshold)`` pairs; the final entry's ``max_length`` is the catch-all sentinel. The
# canonical default used by both the inference config below and the benchmark suite; the C++
# ``PostProcessConfig`` mirrors it.
DEFAULT_LENGTH_THRESHOLD_BINS = [(150, 0.7415), (240, 0.6938), (360, 0.6223), (600, 0.5269), (None, 0.3362)]


# What a setting annotated with each type takes, and how an error names it.
_KINDS = {bool: (bool, "true or false"), int: (Integral, "a whole number"), float: (Real, "a number")}


# -------------------------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------------------------
@dataclass
class InferenceConfig:
    # Model selection and paths
    ckpt_path: str = ""
    model_name: str = "GeneModel"  # fallback when a checkpoint omits config.model.name
    device: str = field(default_factory=resolve_device)

    # Performance features (enable for faster inference)
    precision: str = "fp16"  # fp32 | fp16 | bf16 (the C++ engines are fp16)
    use_tensor_cores: bool = True  # Tensor core optimization for NVIDIA GPUs

    # Batching: ORFs per start-tower / head forward pass
    batch_size: int = 2048

    # Single-pass (halo model) memory budget: max bytes per non-coding feature-map segment.
    # ORFs are scored in start-sorted segments sized to this budget so multi-Mb chromosomes
    # never materialize a whole-contig map (mirrors the C++ default). 1 GiB ~ negligible
    # re-encode overhead; lower it to cut peak GPU memory at a small throughput cost.
    single_pass_map_budget_bytes: int = 1 << 30

    # ORF extraction. Matches the benchmarks (min 90) and the C++ engine (ORFFinderConfig max 100 kb);
    # 100 kb captures every bacterial gene, so it is effectively uncapped. None: extraction uses the 90 bp
    # candidate floor (MINLEN in pipeline._extract_all_orfs) and no upper length cap is applied.
    orf_valid_length: tuple[int, int] | None = (90, 100_000)
    orf_extraction_batch_size: int = 8192
    max_n_fraction: float = 0.1  # Max fraction of N bases in an ORF. 1.0 = disabled.

    # NCBI translation table. Controls the stop-codon set used by ORFFinder
    # and (when "file" / "contig") triggers the in-pipeline codon-table classifier
    # (gene_finder.codon_table). Accepted values:
    #   "contig" - (default) run ORFFinder with set B {TAA, TAG}, classify
    #            the file, then for table 11 re-extract under {TAA, TAG, TGA}
    #            (as the C++ engine does; not a split of the set-B ORFs at
    #            TGAs). A contig with strong evidence of its own gets its own
    #            table (codon_table.classify_contigs), also 15.
    #   "file" - the same with the file's table for every contig (called
    #            "auto" before 0.3.0; dgf_infer still takes that name).
    #   11     - bacterial / archaeal (TGA = stop). ORFFinder runs with
    #            {TAA, TAG, TGA}.
    #   15     - some phages (TAG = Gln). ORFFinder runs with {TAA, TGA}.
    #   4      - Mycoplasma / Spiroplasma (TGA = Trp).
    #   25     - Gracilibacteria / SR1 (TGA = Gly).
    genetic_code: str | int = "contig"
    # With "contig": score the contigs whose own evidence is unclear under tables 11 and 4 and keep the better one
    # (codon_table.classifier, TWO_TABLE_*).
    two_table_scoring: bool = False

    # Post-processing
    max_score_per_stop_frame: bool = True  # Keep max score per (sequence, strand, stop, frame)
    # Keep the per-stop argmax (above) active even when WIS is enabled, giving the
    # argmax -> [re-rank] -> WIS -> length-threshold path (the order the thresholds are tuned in). Default ON:
    # argmax picks the start by score, then WIS de-overlaps across genes. False: WIS over every start (ablation).
    keep_argmax_with_wis: bool = True

    # Re-ranker (gradient-boosted, optional post-process). When enabled and a re-ranker sidecar
    # (<ckpt stem>.reranker.bin) is present, the per-stop survivors of the argmax above are re-scored with a
    # gradient-boosted model over [network score, coding_adapt, gc1, gc2, gc3, loglen]; the order is
    # argmax -> re-rank -> WIS -> length threshold, and re-ranked contigs are gated with the GBM set of
    # length thresholds. Default ON (no-op when no sidecar exists); off = ``predict --no-gbm`` = C++
    # ``dgf_infer --no-gbm``. Requires the argmax above. See gene_finder.inference.reranker.
    gbm_reranker_enabled: bool = True
    gbm_reranker_path: str | None = None  # explicit .reranker.bin; else <ckpt stem>.reranker.bin

    # Adaptive GBM: apply the coding-potential re-ranker per contig by length. When True (default),
    # contigs shorter than auto_gbm_min_len skip the re-ranker (it hurts on fragmented input); longer
    # contigs get it. When False, the re-ranker applies to every contig.
    auto_gbm: bool = True
    auto_gbm_min_len: int = 100_000

    # Scalar score threshold. None means 0.5 (pipeline.DEFAULT_SCORE_THRESHOLD), which gates calls only
    # when length-bin thresholds are off. Set explicitly to override.
    # Mutually exclusive with `length_threshold_enabled` - pick one regime.
    threshold: float | None = None

    # Length-conditional score thresholds (raw scores). Applied after WIS. Bins are ordered
    # ``(max_length, threshold)`` pairs; the final entry's ``max_length`` is the catch-all
    # sentinel (``None`` or any very large int). Defaults to ``DEFAULT_LENGTH_THRESHOLD_BINS``, the fallback
    # bins for a checkpoint without a thresholds sidecar; a checkpoint's sidecar bins replace them.
    length_threshold_enabled: bool = True
    length_threshold_bins: list = field(default_factory=lambda: list(DEFAULT_LENGTH_THRESHOLD_BINS))
    # Bins tuned on the GBM-reranked score (``length_threshold_bins_gbm`` in the thresholds sidecar). Applied
    # only to contigs the re-ranker actually re-scored; contigs it skipped (auto_gbm, < auto_gbm_min_len) keep
    # the raw network score and are gated with ``length_threshold_bins``. None = one bin set for every contig.
    length_threshold_bins_gbm: list | None = None
    # The rule the GBM bins were tuned under (``gbm_tuning`` in the thresholds sidecar: auto_gbm_min_len, ...),
    # set by the sidecar loaders. The pipeline warns when the runtime auto_gbm / auto_gbm_min_len differs.
    # None = unknown (a thresholds file without the record, or bins passed by hand): no check.
    gbm_tuning: dict | None = None

    # Genome-wide weighted interval scheduling. Resolves cross-stop and (by default) cross-strand
    # overlaps. On by default, with the tuned length gate above, to reproduce the shipped
    # post-processing out of the box; disable for a raw per-candidate score grid.
    wis_enabled: bool = True
    wis_overlap_budget: int = DEFAULT_WIS_OVERLAP_BUDGET
    wis_weight_fn: str = "score_x_length"  # one of: score_x_length | score | length
    wis_cross_strand: bool = True

    # Pre-scoring filter: keep only the K longest ORFs per (seq, strand, frame,
    # biological_stop) group before neural scoring. 0 = disabled (default). K > 0
    # cuts neural work at the cost of some recall (a start outside the K longest can no longer win).
    top_k_per_stop_frame: int = 0

    # Partial genes: also call genes cut by a contig end (5'-open, 3'-open, both open) with
    # the model's partial-gene bundle (``gene-finder tune-partial``). Output gains a ``partial`` column / GFF3 ``partial=XY``.
    # Complete calls stay the engine's on contigs >= the bundle's lock_min_len (20 kb) and on re-ranked contigs.
    # None: on where the assets and these settings allow it, else off with a warning (what the ``predict`` command
    # uses unless told otherwise). Off by default here: ``GenePredictionPipeline.predict`` returns another type with it.
    partial_genes: bool | None = False
    partial_genes_bundle: str | None = None  # v3_bundle.json (or its dir); else <ckpt stem>.partial/v3_bundle.json

    # Memory management
    gpu_memory_fraction: float = 0.95

    # UI
    tqdm_bar: bool = True
    mininterval: float = 5.0

    def __post_init__(self) -> None:
        """Validate configuration after initialization (each check raises ``ValueError``)."""
        self._validate_types()
        self._resolve_argmax_with_wis()
        self._validate_runtime()
        self._validate_thresholds()
        self._validate_genetic_code()
        self._validate_orf_lengths()

    def _validate_types(self) -> None:
        """A ``-c`` JSON can hold anything: ``"false"`` in quotes would count as true, and a word where a number goes
        would fail later without the setting's name. A null keeps its meaning, unset."""
        for f in fields(self):
            value, kind = getattr(self, f.name), (typing.get_args(f.type) or (f.type,))[0]
            if value is None or kind not in _KINDS:
                continue
            types, what = _KINDS[kind]
            if not isinstance(value, types) or (kind is not bool and isinstance(value, bool)):
                raise ValueError(f"{f.name} must be {what}, got {value!r}")

    def _resolve_argmax_with_wis(self) -> None:
        # keep_argmax_with_wis=False with WIS on drops the per-stop argmax: WIS sees every start (ablation). The
        # default keeps both (argmax -> [re-rank] -> WIS -> length threshold). A loaded re-ranker forces both on
        # (the pipeline's _load_reranker), not this check: a config without a re-ranker sidecar keeps its choice.
        if self.wis_enabled and self.max_score_per_stop_frame and not self.keep_argmax_with_wis:
            logger.info(
                "wis_enabled=True overrides max_score_per_stop_frame: WIS already "
                "deduplicates per-stop overlaps via overlap_budget."
            )
            self.max_score_per_stop_frame = False

    def _validate_runtime(self) -> None:
        if self.precision not in ("fp32", "fp16", "bf16"):
            raise ValueError(f"precision must be one of ('fp32','fp16','bf16'), got {self.precision!r}")
        if not (0.0 < self.gpu_memory_fraction <= 1.0):
            raise ValueError(f"gpu_memory_fraction must be in (0, 1], got {self.gpu_memory_fraction}")
        if not (0.0 <= self.max_n_fraction <= 1.0):
            raise ValueError(f"max_n_fraction must be in [0, 1], got {self.max_n_fraction}")
        for key, least in (
            ("batch_size", 1),
            ("wis_overlap_budget", 0),
            ("top_k_per_stop_frame", 0),
            ("auto_gbm_min_len", 0),
        ):
            if getattr(self, key) < least:
                raise ValueError(f"{key} must be {least} or more, got {getattr(self, key)}")
        weights = ("score_x_length", "score", "length")
        if self.wis_weight_fn not in weights:
            raise ValueError(f"wis_weight_fn must be one of {weights}, got {self.wis_weight_fn!r}")

    def _validate_thresholds(self) -> None:
        if self.length_threshold_enabled and not self.length_threshold_bins:
            raise ValueError(
                "length_threshold_enabled=True but length_threshold_bins is empty; "
                "provide ordered (max_length, threshold) pairs with a None/sentinel catch-all."
            )
        if self.length_threshold_bins:
            from gene_finder.inference.post_processing.bins import validate_length_bins

            validate_length_bins(self.length_threshold_bins)
            if self.length_threshold_bins_gbm:
                validate_length_bins(self.length_threshold_bins_gbm)
        if self.length_threshold_enabled and self.threshold is not None:
            raise ValueError(
                "threshold and length_threshold_enabled are mutually exclusive - " "set one or the other, not both."
            )
        if self.threshold is not None and not (0.0 <= self.threshold <= 1.0):
            raise ValueError(f"threshold must be in [0, 1], got {self.threshold}")

    def _validate_genetic_code(self) -> None:
        message = f"genetic_code must be 'contig', 'file' or one of {{11, 4, 15, 25}}, got {self.genetic_code!r}"
        if self.genetic_code == "auto":  # an inference_config.json from before 0.3.0
            raise ValueError("genetic_code 'auto' was renamed in 0.3.0; use 'file' (one table for the whole file)")
        if isinstance(self.genetic_code, str) and self.genetic_code not in DETECT_GENETIC_CODE:
            try:
                self.genetic_code = int(self.genetic_code)
            except ValueError as exc:
                raise ValueError(message) from exc
        if isinstance(self.genetic_code, int) and self.genetic_code not in (11, 4, 15, 25):
            raise ValueError(message)
        if self.two_table_scoring and self.genetic_code != "contig":
            raise ValueError("two_table_scoring needs genetic_code 'contig'")

    def _validate_orf_lengths(self) -> None:
        if self.orf_valid_length is not None:
            min_len, max_len = self.orf_valid_length
            if min_len <= 0:
                raise ValueError(f"orf_valid_length min must be positive, got {min_len}")
            if max_len <= min_len:
                raise ValueError(f"orf_valid_length max ({max_len}) must be greater than min ({min_len})")
