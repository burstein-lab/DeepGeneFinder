#ifndef DGF_CONFIG_HPP
#define DGF_CONFIG_HPP

#include "dgf/defaults.hpp"
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "post_processing.hpp"

namespace dgf {

// PipelineConfig::genetic_code: an NCBI table for every contig, or detection.
constexpr int kGeneticCodeAuto = 0;    // one table per file
constexpr int kGeneticCodeContig = -1; // one table per contig
/// The tables that can be pinned.
constexpr bool is_genetic_table(int code) {
  return code == 4 || code == 11 || code == 25;
}
constexpr bool detects_genetic_code(int code) {
  return code == kGeneticCodeAuto || code == kGeneticCodeContig;
}

/**
 * Partial-gene calling method (edge-partial genes on contig ends). None = no
 * partial genes (every output byte-identical); On = the hexamer/GBM method of
 * partial_genes.hpp (recorded as "v3" in the sidecar's partial_genes block).
 */
enum class PartialGenesMethod { None = 0, On = 1 };

/**
 * What the command line set explicitly: PipelineConfig::merge_sidecar keeps
 * these over the sidecar's records.
 */
struct SidecarOverrides {
  bool threshold = false;        // -t / --threshold
  bool length_bins = false;      // --length-bins
  bool length_threshold = false; // --length-threshold / --no-length-threshold
  bool no_reranker = false;      // --no-gbm: re-ranker off on every contig
};

/**
 * Length-threshold bins from JSON, ``[[150, 0.80], [300, 0.60], [null,
 * 0.20]]`` (null max_length: the catch-all bin; ``[]``: none). The one bin
 * parser: the sidecar, `dgf_infer --length-bins` and the Python
 * make_length_bins. Throws std::invalid_argument saying what is wrong.
 */
std::vector<LengthBin> parse_length_bins(const std::string &json);

/**
 * Configuration for the inference pipeline.
 */
struct PipelineConfig {
  // Model path: the engine sidecar <stem>.singlepass.json
  std::string model_path;

  // ORF filtering
  int min_orf_len = defaults::kMinOrfLen; // Minimum ORF length (nt)
  int max_orf_len = defaults::kMaxOrfLen; // Maximum ORF length (nt)

  // N-fraction filtering: drop ORFs where the fraction of N bases exceeds
  // this threshold. 1.0 = disabled (no overhead). Default: 0.1 (10%).
  float max_n_fraction = 0.1f;

  // Score threshold for predictions
  float score_threshold = defaults::kScoreThreshold;

  // Device settings
  int device_id = 0; // CUDA device ID

  // Output settings
  // Keep candidates below the scalar score gate (-t); the per-stop argmax, WIS
  // and length thresholds still apply.
  bool save_all_orfs = false;

  // Parallelization settings
  int num_cpu_threads = 0; // 0 = auto (use OMP_NUM_THREADS or all cores)

  // NCBI translation table for ORF extraction. ``0`` selects auto-detect:
  // a GPU scan of the cleaned contigs (``dgf::classify_scan``; in
  // ``predict_streaming``, ``dgf::classify_fasta`` on the whole file) picks
  // 11 / 4 / 25 before the ORF finder runs. Pinning to 11, 4, or 25 skips
  // that scan. Default 0 (auto), as in Python (``InferenceConfig.genetic_code
  // = "auto"``).
  // Python's auto extracts under set B, classifies (``classify_genome``, or
  // ``classify_from_set_b_orfs`` for one N-free contig) and re-extracts under
  // set A for table 11; here the resolved table drives ORFFinder directly.
  // The auto-mode finder starts (and is warmed up) as table 11.
  // ``kGeneticCodeContig``: the same scan, then one table per contig
  // (``dgf::classify_contigs``): a contig with strong evidence of its own is
  // scored under its own table, the others under the file's.
  int genetic_code = kGeneticCodeAuto;
  // With kGeneticCodeContig: score the contigs whose own evidence is unclear
  // under tables 11 and 4 and keep the better one (codon_classifier.hpp,
  // kTwoTable*).
  bool two_table_scoring = false;

  // Post-processing: keep only the highest-scoring start per
  // (sequence, strand, frame, biological_stop) group. Biological stop =
  // forward-coordinate `stop` on the + strand and `start` on the - strand.
  bool max_score_per_stop_frame = true;

  // Keep the per-stop argmax (above) active when WIS is enabled, giving
  // argmax -> [re-rank] -> WIS -> length threshold - the order the shipped
  // thresholds were tuned in. Default on, as in the Python
  // InferenceConfig.keep_argmax_with_wis; false = WIS over every candidate.
  bool keep_argmax_with_wis = true;

  // Coding-potential GBM re-ranker: re-scores the per-stop argmax survivors
  // from [cl1 (network score), coding_adapt, gc1, gc2, gc3, loglen] before
  // WIS. Inert without gbm_reranker_path; with one it forces the per-stop
  // argmax on (max_score_per_stop_frame, keep_argmax_with_wis). Default true,
  // as Python InferenceConfig.gbm_reranker_enabled.
  bool gbm_reranker_enabled = true;
  std::string gbm_reranker_path; // path to the .reranker.bin sidecar (empty =>
                                 // disabled)

  // Adaptive GBM: when true (default), the GBM re-ranker is applied per contig
  // only to contigs >= auto_gbm_min_len bp (short/fragmented contigs keep the
  // network score (cl1)); no change for chromosome-scale contigs. When false,
  // the re-ranker applies to every contig. Mirrors Python auto_gbm.
  bool auto_gbm = true;
  int64_t auto_gbm_min_len = defaults::kAutoGbmMinLen;
  /// Whether the re-ranker (when loaded) re-scores a contig of `len` bp.
  bool reranked_contig(size_t len) const {
    return !auto_gbm || static_cast<int64_t>(len) >= auto_gbm_min_len;
  }

  // The rule the GBM-tuned length bins (length_threshold_bins_gbm) were tuned
  // under: contigs >= this many bp were re-ranked while tuning, 0 = every
  // contig. Read from the sidecar's `gbm_tuning.auto_gbm_min_len` (written by
  // `gene-finder tune-reranker` into <ckpt>.thresholds.json and copied by the
  // export); -1 = unknown (no gbm_tuning record): not checked.
  // The pipeline warns at construction when it differs from the runtime rule
  // (gbm_tuning_mismatch). Mirrors Python InferenceConfig.gbm_tuning.
  int64_t gbm_tuned_min_len = -1;

  // Empty when the runtime re-ranking rule (auto_gbm / auto_gbm_min_len)
  // matches the one the GBM bins were tuned under, or that rule is unknown;
  // else a description of the difference.
  std::string gbm_tuning_mismatch() const {
    if (gbm_tuned_min_len < 0)
      return std::string();
    const int64_t runtime =
        auto_gbm ? std::max<int64_t>(auto_gbm_min_len, 0) : 0;
    if (runtime == gbm_tuned_min_len)
      return std::string();
    auto desc = [](int64_t v) {
      return v <= 0 ? std::string("every contig")
                    : "contigs >= " + std::to_string(v) + " bp";
    };
    return "GBM length bins were tuned with " + desc(gbm_tuned_min_len) +
           " re-ranked, but inference re-ranks " + desc(runtime) +
           " (auto_gbm=" + (auto_gbm ? "true" : "false") +
           ", auto_gbm_min_len=" + std::to_string(auto_gbm_min_len) + ")";
  }

  // Batched re-ranker log-ratio location. false (default) = host (bit-identical
  // to the Python reference). true = compute the per-contig
  // log-ratio on-device (faster on many-contig inputs - skips the C*VOCAB D2H +
  // host loop + H2D), at the cost of a possible ~1 ulp difference from std::log
  // (device log()). Flip to true for speed; leave false for exact parity.
  bool reranker_device_logratio = false;

  // Pre-scoring: keep only the K longest ORFs per
  // (sequence, strand, frame, biological_stop) group before neural scoring.
  // 0 (default) = disabled, score every candidate. K > 0 cuts neural work
  // at the cost of some recall. Tiebreak within equal lengths: lower `start`
  // first (deterministic).
  int top_k_per_stop_frame = 0;

  // Partial-gene calls (`dgf_infer --partial-genes`, off by default). The
  // user-level switch: which method calls edge-partial genes on contig ends.
  // One method exists; set_partial_genes() keeps the pipeline flag below in
  // sync.
  PartialGenesMethod partial_genes = PartialGenesMethod::None;
  // Directory with the method's assets (v3_bundle.json + v3_hexamer.bin).
  // from_engine() fills it from the sidecar's `partial_genes` block (written by
  // `gene-finder deploy`), resolved relative to the sidecar; else empty.
  std::string partial_assets_dir;
  // sha256 of v3_bundle.json as recorded in the sidecar (empty if none); the
  // CLI refuses assets whose hash differs from the deployed ones.
  std::string partial_assets_sha256;
  // The directory that sha256 belongs to (the sidecar's dir, resolved); the
  // hash is checked only when partial_assets_dir is still that directory.
  std::string partial_assets_sidecar_dir;

  void set_partial_genes(PartialGenesMethod m) {
    partial_genes = m;
    partial_enabled = (m == PartialGenesMethod::On);
  }

  // Default partial-gene asset directory for an engine: the sidecar's
  // `partial_genes.dir` if present, else `<engine stem>.partial/` next to the
  // engine (stem = path without `.singlepass.json`) when it holds
  // a v3_bundle.json; empty when neither exists.
  static std::string default_partial_assets_dir(const PipelineConfig &loaded,
                                                const std::string &engine);

  // The sidecar's optional `tuned` block (per-GPU sizing written by
  // `gene-finder deploy`): the measured best pipeline count (0 = none) and the
  // peak VRAM per pipeline; `dgf_infer --pipelines auto` sizes with them.
  int tuned_pipelines = 0;
  double tuned_peak_vram_mb = 2048.0;

  // Pipeline-level flag of the partial-gene method (set via set_partial_genes).
  // When true the pipeline also enumerates 3'-open candidates (start codon, no
  // in-frame stop before the frame-aligned 3' contig edge, >= 90 bp), scores
  // them with the same network as the complete candidates, and appends the best
  // start per (strand, edge) to its raw output as GenePrediction::open3_row
  // rows; it also keeps the cleaned contigs for take_clean_sequences(). The
  // calls themselves are made by dgf::partial::apply_partial_genes
  // (partial_genes.hpp). false = complete genes only.
  bool partial_enabled = false;
  // 3'-open enumeration backend: -1 auto (= CUDA), 0 host CPU, 1 CUDA.
  // Identical candidates either way (--partial-param open3_backend=).
  int partial_open3_backend = -1;

  // Single-pass encoder: concurrent TRT execution contexts (each on its own
  // stream + host thread) for the many small contigs of packed units. Same
  // outputs for any value; each extra context costs the encoder's activation
  // memory. 0 = auto: $DGF_SP_ENC_STREAMS if set, else 4 (dgf_infer keeps it
  // with concurrent pipelines). A value > 0 is used as given (the env does not
  // override it). 1 = serial enqueue.
  int sp_encoder_streams = 0;

  // Sort the predictions predict() returns by (seq_id, strand, start) before
  // re-ranking. dgf_infer output is byte-reproducible without it (post-
  // processing fixes the order); true also turns off the streamed
  // post-processing paths.
  bool deterministic_output = false;

  // Post-processing: length-conditional thresholds + genome-wide WIS.
  // Defaults match Python (both on). When enabled, the CLI applies these
  // AFTER ``predict()`` returns - keeping the pipeline itself stateless and
  // allowing per-genome post-processing to overlap with GPU scoring of the
  // next genome (see ``PostProcessWorker``).
  PostProcessConfig post_process;

  // The scalar score gate actually applied when turning scores into
  // predictions.
  //
  // Mirrors Python's pipeline.py:
  //   effective_threshold = 0.0 if length_threshold_enabled else threshold
  // When the length-conditional gate is on it is the *only* score gate, so the
  // scalar is bypassed: a long ORF must be able to clear its lenient bin even
  // when it sits below the scalar. The two never stack.
  //
  // This matters beyond calibration: predictions are built BEFORE the per-stop
  // argmax and the coding-potential re-ranker, so a scalar gate here hides
  // candidates from the re-ranker entirely - it could then only demote an ORF,
  // never rescue one the base model under-scored.
  float effective_score_gate() const {
    return post_process.length_threshold_enabled ? 0.0f : score_threshold;
  }

  // Validate configuration
  /// Why the configuration is invalid ("" when it is valid).
  std::string validation_error() const;
  bool validate() const { return validation_error().empty(); }

  /**
   * Config for an engine sidecar (*.singlepass.json): the score threshold,
   * length-threshold bins, re-ranker, `tuned` and partial-gene records.
   *
   * @param engine_path the sidecar
   * @param json_loaded set to whether the sidecar was found and read
   * @throws std::invalid_argument when engine_path does not end in
   *         ".singlepass.json"; std::runtime_error for a malformed sidecar
   *         (naming the file and the error). A missing one gives
   *         json_loaded = false.
   */
  static PipelineConfig from_engine(const std::string &engine_path,
                                    bool *json_loaded = nullptr);

  /**
   * Merge a sidecar-loaded config (from_engine) into this command-line
   * config. The model path, `tuned` record and partial-gene records always
   * come from `loaded`; when `json_loaded`, the score threshold, the
   * length-threshold bins (+ GBM bins, tuning rule, gate) and the re-ranker
   * come from it too, except where `cli` says the command line set them
   * (explicit flag > sidecar > default).
   */
  void merge_sidecar(const PipelineConfig &loaded, bool json_loaded,
                     const SidecarOverrides &cli);
};

/**
 * Configuration for the ORF finder.
 */
struct ORFFinderConfig {
  int min_len = defaults::kMinOrfLen;
  int max_len = defaults::kMaxOrfLen;

  // Start codons (ATG, GTG, TTG by default)
  bool use_atg = true;
  bool use_gtg = true;
  bool use_ttg = true;

  // Stop codons. Defaults to NCBI table 11 ``{TAA, TAG, TGA}``. Setting
  // ``use_tga = false`` selects the set-B stop set ``{TAA, TAG}`` of tables 4
  // and 25.
  bool use_taa = true;
  bool use_tag = true;
  bool use_tga = true;

  // Row ceiling of one batch: a batch with more ORF candidates throws instead
  // of dropping any (at most INT32_MAX, the row index type).
  int64_t max_total_orfs = INT32_MAX;
};

} // namespace dgf

#endif // DGF_CONFIG_HPP
