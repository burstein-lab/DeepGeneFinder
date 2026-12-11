#ifndef DGF_POST_PROCESSING_HPP
#define DGF_POST_PROCESSING_HPP

#include "dgf/defaults.hpp"
#include <cstdint>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "types.hpp"

namespace dgf {

// ----------------------------------------------------------------------------
// Configuration
// ----------------------------------------------------------------------------

/**
 * One bin in the length-conditional threshold filter. A length L matches the
 * first bin where ``L < max_length``; the final bin's ``max_length`` should be
 * ``INT_MAX`` (or any sentinel larger than the longest expected ORF).
 */
struct LengthBin {
  int max_length;
  float threshold;
};

/// Index of the bin of a `len`-bp call: the first with len < max_length, the
/// last bin catching the rest. `bins` must not be empty.
inline size_t length_bin(const std::vector<LengthBin> &bins, int len) {
  size_t b = 0;
  for (; b + 1 < bins.size(); b++)
    if (len < bins[b].max_length)
      break;
  return b;
}

/**
 * Post-processing configuration.
 *
 * Mirrors the Python ``InferenceConfig`` fields ``wis_*`` and
 * ``length_threshold_*``. Defaults match the default single-pass recipe
 * (on: length-conditional gate + WIS budget-60); disable via CLI / config.
 */
struct PostProcessConfig {
  // Length-conditional thresholds (raw scores). Applied AFTER WIS. These
  // defaults are a fallback only: a deployed engine's sidecar carries the
  // bins tuned for its checkpoint (length_threshold_bins).
  bool length_threshold_enabled = true;
  std::vector<LengthBin> length_threshold_bins = {
      {150, 0.7415f},
      {240, 0.6938f},
      {360, 0.6223f},
      {600, 0.5269f},
      {std::numeric_limits<int>::max(), 0.3362f},
  };
  // Second bin set tuned on the GBM-reranked score; applied instead of the
  // base set above to the calls the coding re-ranker re-scored
  // (GenePrediction::reranked). Mirrors Python
  // InferenceConfig.length_threshold_bins_gbm.
  std::vector<LengthBin> length_threshold_bins_gbm;

  // Genome-wide weighted interval scheduling.
  bool wis_enabled = true;
  int wis_overlap_budget = defaults::kWisOverlapBudget;
  // One of: "score_x_length", "score", "length".
  std::string wis_weight_fn = "score_x_length";
  // True (default): cross-strand competition.
  bool wis_cross_strand = true;

  bool any_enabled() const { return length_threshold_enabled || wis_enabled; }
};

// ----------------------------------------------------------------------------
// Core algorithms (mirror gene_finder/inference/post_processing/*.py)
// ----------------------------------------------------------------------------

/**
 * Length-conditional score threshold filter. Returns a length-N keep-mask.
 *
 * @param scores  pointer to N float scores (class-1 probabilities).
 * @param lengths pointer to N int lengths in bp.
 * @param n       number of elements.
 * @param bins    ordered ``(max_length, threshold)`` pairs. The final entry's
 *                ``max_length`` is treated as the catch-all.
 */
std::vector<uint8_t>
apply_length_conditional_threshold(const float *scores, const int *lengths,
                                   int n, const std::vector<LengthBin> &bins);

/**
 * Genome-wide Weighted Interval Scheduling. Returns a length-N keep-mask.
 *
 * Direct port of the reference WIS resolver (Python: ``apply_wis``).
 *
 * @param starts        pointer to N int genomic-start coords (low end).
 * @param stops         pointer to N int genomic-stop coords (high end).
 * @param scores        pointer to N float scores.
 * @param sequence_ids  pointer to N int sequence ids; predictions only
 *                      compete within the same sequence.
 * @param strands       pointer to N int8 strands (+1 / -1); used only when
 *                      ``cross_strand=false``. May be nullptr otherwise.
 * @param n             number of elements.
 * @param overlap_budget  max permitted overlap (bp) before two intervals
 *                        conflict.
 * @param weight_fn     "score_x_length" | "score" | "length".
 * @param cross_strand  when true, all predictions on a sequence compete in
 *                      one DP. When false, each ``(seq, strand)`` pair runs
 *                      its own DP.
 */
std::vector<uint8_t> apply_wis(const int *starts, const int *stops,
                               const float *scores, const int *sequence_ids,
                               const int8_t *strands, int n, int overlap_budget,
                               const std::string &weight_fn, bool cross_strand);

/// Whether `fn` is a WIS weight apply_wis accepts ("score_x_length", "score",
/// "length").
bool wis_weight_fn_valid(const std::string &fn);

/**
 * Apply the configured post-processing chain (WIS then length-threshold) to a
 * vector of GenePrediction. Returns a filtered copy in the original order.
 *
 * Thread-safe: reads from ``preds`` and ``cfg`` only; allocates its own
 * output vector. Safe to call from a worker thread.
 */
std::vector<GenePrediction>
apply_post_processing(const std::vector<GenePrediction> &preds,
                      const PostProcessConfig &cfg);

/**
 * The keep-mask behind ``apply_post_processing`` (same order, same decisions):
 * ``keep[i]`` is 1 iff ``preds[i]`` survives WIS and the length threshold.
 * Rows flagged ``open3_row`` (partial-gene hand-off rows) are never kept and
 * never enter WIS. When ``wis_mask`` is given it receives the WIS-only mask
 * (all-ones when WIS is disabled). Used by apply_post_processing /
 * finish_post_processing; the partial-gene module does not call it: it
 * recomputes the same base decisions per contig (partial_genes.cpp,
 * ContigProcessor::feature_contig).
 */
std::vector<uint8_t>
post_processing_keep_mask(const std::vector<GenePrediction> &preds,
                          const PostProcessConfig &cfg,
                          std::vector<uint8_t> *wis_mask = nullptr);

/**
 * Finish a partly post-processed row set (InferencePipeline::set_pp_stream):
 * rows with ``raw[i] == 0`` were already post-processed per contig and are
 * kept as-is; rows with ``raw[i] == 1`` (whole contigs, e.g. the re-ranked
 * tail) go through ``apply_post_processing`` together. The order is kept, so
 * this equals ``apply_post_processing`` on the unstreamed rows whenever the
 * processed and raw rows never share a contig. An empty ``raw`` means every
 * row is already processed.
 */
std::vector<GenePrediction>
finish_post_processing(std::vector<GenePrediction> &&preds,
                       const std::vector<uint8_t> &raw,
                       const PostProcessConfig &cfg);

// ----------------------------------------------------------------------------
// Async worker - overlaps post-processing of genome N with GPU scoring of N+1
// ----------------------------------------------------------------------------

/**
 * Background worker that runs ``apply_post_processing`` on a dedicated thread.
 * Designed for the multi-genome streaming CLI: while the GPU is busy scoring
 * genome N+1, this worker post-processes genome N's predictions on the CPU.
 *
 * Tasks are processed in FIFO order. Each task carries a callback (``cb``)
 * that runs on the worker thread once post-processing finishes (typically:
 * write the filtered predictions to a per-genome output file).
 *
 * Failure semantics: a task that throws does not stop the later ones (they
 * still run, and their callbacks write their output); ``drain()`` waits for
 * every task and then re-throws the first captured exception. The caller
 * therefore learns about a failure only at ``drain()``, after the genomes
 * submitted after the failing one have been written.
 *
 * Usage:
 *   PostProcessWorker worker;
 *   worker.start();
 *   for (...) {
 *     auto preds = pipeline.predict(fasta);
 *     worker.submit(std::move(preds), cfg, [out_path](auto& filtered) {
 *       // write filtered to out_path
 *     });
 *   }
 *   worker.drain();   // blocks until all submitted tasks finish
 *   worker.stop();
 */
class HelperLanes;

class PostProcessWorker {
public:
  using Callback = std::function<void(std::vector<GenePrediction> &)>;
  /// Generic per-task post-processor (e.g. the partial-gene module).
  using Processor =
      std::function<std::vector<GenePrediction>(std::vector<GenePrediction> &)>;

  PostProcessWorker();
  ~PostProcessWorker();

  PostProcessWorker(const PostProcessWorker &) = delete;
  PostProcessWorker &operator=(const PostProcessWorker &) = delete;

  /// Start the worker thread. Idempotent.
  void start();

  /// Submit a post-processing task. Cheap: appends to a queue.
  /// ``preds`` is moved-from; ``cfg`` is copied; ``cb`` is invoked on the
  /// worker thread once post-processing completes.
  void submit(std::vector<GenePrediction> preds, PostProcessConfig cfg,
              Callback cb);

  /// Same, with an arbitrary post-processor in place of
  /// ``apply_post_processing(preds, cfg)``.
  void submit(std::vector<GenePrediction> preds, Processor proc, Callback cb);

  /// Block until all currently-submitted tasks have finished. Does not stop
  /// the worker. Re-throws the first task exception observed (if any).
  void drain();

  /// Finish the queued tasks and join the thread. Idempotent.
  void stop();

private:
  // One lane (HelperLanes(1)): FIFO, one persistent thread. A task's
  // exception travels through its future; drain() collects them in order.
  std::unique_ptr<HelperLanes> lane_;
  std::vector<std::future<void>> pending_; // submitted, not yet drained
};

} // namespace dgf

#endif // DGF_POST_PROCESSING_HPP
