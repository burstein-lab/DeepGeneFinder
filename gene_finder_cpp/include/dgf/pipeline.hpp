#ifndef DGF_PIPELINE_HPP
#define DGF_PIPELINE_HPP

#include "dgf/fasta_reader.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "codon_classifier.hpp"
#include "config.hpp"
#include "partial_genes.hpp"
#include "types.hpp"

namespace dgf {

/// Split a batch of contigs (lengths in order) into consecutive runs
/// [first, last) whose total length is at most `max_bases` each (greedy; one
/// run when the whole batch fits). Throws std::length_error when one contig
/// alone is longer than `max_bases`. InferencePipeline::process_batch uses it
/// to keep every run inside the candidate stage's int32 coordinate space.
std::vector<std::pair<size_t, size_t>>
split_batch_runs(const std::vector<size_t> &lengths, int64_t max_bases);

/**
 * Main inference pipeline for gene prediction.
 *
 * Orchestrates the complete workflow:
 * 1. FASTA reading (memory-mapped)
 * 2. DNA encoding (2-bit packed)
 * 3. ORF detection (CUDA kernel)
 * 4. Single-pass scoring (TensorRT encoder + fusion engines; contigs packed
 *    per scoring call)
 * 5. Post-processing (best start per stop, coding re-ranker, WIS, length
 *    thresholds), overlapped with the next batch's GPU scoring
 */
class InferencePipeline {
public:
  /**
   * Statistics from a prediction run.
   */
  struct Stats {
    size_t num_sequences;        // Input sequences processed
    size_t total_bases;          // Total nucleotides
    size_t num_orfs_found;       // ORFs detected
    size_t num_orfs_n_filtered;  // ORFs removed by N-content filter
    size_t num_orfs_prefiltered; // ORFs removed by top-K pre-scoring filter
    size_t num_orfs_scored;      // ORFs that passed model
    size_t num_predictions;      // Final predictions after threshold
    double fasta_read_time_ms;   // Time to read FASTA
    double orf_find_time_ms;     // Time for ORF detection
    double inference_time_ms;    // Time for model inference
    double total_time_ms;        // Total pipeline time
    double orfs_per_second;      // Throughput metric
    // --partial-genes only (zero otherwise)
    size_t num_open3_candidates;    // 3'-open candidates scored
    size_t num_open3_rows;          // best start per (strand, 3' edge)
    double partial_open3_enum_ms;   // 3'-open candidate enumeration (CPU)
    double partial_open3_argmax_ms; // 3'-open per-edge argmax + row build
    // partial-gene streaming (set_partial_stream): contigs whose partial-gene
    // work ran on the worker during scoring, worker busy time, exposed join
    // after scoring, and the re-ranked-contig tail (argmax + re-rank + partial
    // genes)
    size_t partial_stream_contigs;
    double partial_stream_cpu_ms;
    double partial_stream_join_ms;
    double partial_tail_ms;
    // streaming without --partial-genes (set_pp_stream): contigs whose per-stop
    // argmax + WIS + length threshold ran on the worker during scoring,
    // worker busy time, exposed join after scoring, and the re-ranked-contig
    // tail (re-rank + post-processing)
    size_t pp_stream_contigs;
    double pp_stream_cpu_ms;
    double pp_stream_join_ms;
    double pp_tail_ms;

    void print() const;
  };

  /**
   * Create inference pipeline with configuration.
   *
   * @param config Pipeline configuration
   */
  explicit InferencePipeline(const PipelineConfig &config);
  ~InferencePipeline();

  // Non-copyable
  InferencePipeline(const InferencePipeline &) = delete;
  InferencePipeline &operator=(const InferencePipeline &) = delete;

  /**
   * Contig sharding support (one FASTA split across
   * several pipelines). ``classify_table`` runs the genome-wide codon-table
   * classifier exactly as predict() does (config().genetic_code == 0) or
   * returns the configured table. ``predict_clean`` scores already-cleaned
   * contigs whose FASTA indices are ``fasta_index`` under ``table`` and returns
   * raw (pre-post-processing) predictions with global sequence ids - the same
   * per-contig computation predict() performs, so merged shards equal an
   * unsharded run.
   */
  int classify_table(const std::vector<std::string> &clean_seqs);
  std::vector<GenePrediction>
  predict_clean(const std::vector<std::string> &clean_seqs,
                const std::vector<int32_t> &fasta_index, int table);
  /// The same with a table per contig (genetic_code kGeneticCodeContig; any
  /// other setting gives one table). `tables.contig_tables` is parallel to
  /// `clean_seqs`, which is unchanged on return (contigs are moved into one
  /// batch per table and back).
  TableChoice classify_tables(const std::vector<std::string> &clean_seqs);
  std::vector<GenePrediction>
  predict_clean(std::vector<std::string> &clean_seqs,
                const std::vector<int32_t> &fasta_index,
                const TableChoice &tables);

  /**
   * Predict genes in a FASTA file.
   *
   * @param fasta_path Path to input FASTA file
   * @param apply_post_processing If true (default) and
   * PipelineConfig.post_process has any filter enabled, the configured
   * length-conditional thresholds and genome-wide WIS resolver are applied
   * inline before returning. Pass false to receive raw predictions (advanced
   * callers that want to overlap post-processing with the next genome's GPU
   * work via PostProcessWorker).
   * @return Vector of gene predictions
   */
  std::vector<GenePrediction> predict(const std::string &fasta_path,
                                      bool apply_post_processing = true);

  /// A FASTA read + whitespace-cleaned exactly as predict() does it, so it can
  /// be prepared on another thread (e.g. while the engines load) and handed
  /// to predict(FastaInput&&).
  struct FastaInput {
    std::string path;
    std::unique_ptr<FastaReader> reader; // owns the views in `sequences`
    std::vector<FastaReader::Sequence> sequences;
    std::vector<std::string> names, clean;
    std::vector<int32_t> indices;
    size_t num_records = 0; // sequences.size() as read
    int64_t total_bases = 0;
    double read_ms = 0.0, clean_ms = 0.0;
    // NCBI table picked by preclassify() (0 = not classified yet: predict()
    // classifies).
    int table = 0;
    // ... and its table per contig (empty: `table` for all).
    std::vector<std::uint8_t> contig_tables;
    /// Drop the raw records and the mapped file (the cleaned contigs, names
    /// and indices stay): unmapping a large assembly takes time, so a
    /// prefetching thread does it instead of the run.
    void release_raw() {
      std::vector<FastaReader::Sequence>().swap(sequences);
      reader.reset();
    }
  };
  /**
   * --genetic-code file: classify a prefetched input ahead of the run (same
   * classifier, same cleaned contigs -> the same table predict() would pick)
   * and record it in `input.table`; the ORF finder is rebuilt for it now.
   * No-op for a fixed table.
   */
  void preclassify(FastaInput &input);
  static FastaInput load_fasta_input(const std::string &fasta_path);
  std::vector<GenePrediction> predict(FastaInput &&input,
                                      bool apply_post_processing = true);

  /**
   * Predict genes with streaming output for very large files.
   *
   * Note: post-processing (WIS / length-conditional filters) is never applied
   * here - those resolvers operate per-genome and the per-batch callback would
   * see incomplete context. Callers needing post-processed output should use
   * ``predict()`` instead. With genetic_code 0 (file) the whole file is
   * classified first (one table per input, as predict()); partial genes are
   * not supported here (std::invalid_argument).
   *
   * @param fasta_path Path to input FASTA file
   * @param callback Function called with batches of predictions
   * @param sequences_per_batch Number of sequences per batch
   */
  void
  predict_streaming(const std::string &fasta_path,
                    std::function<void(std::vector<GenePrediction> &)> callback,
                    size_t sequences_per_batch = 100);

  /**
   * Get statistics from the last prediction run.
   */
  const Stats &stats() const;

  /**
   * Get sequence names from the last prediction run.
   * Indexed by the original FASTA sequence index (0-based).
   */
  const std::vector<std::string> &sequence_names() const;

  /**
   * --partial-genes (PipelineConfig::partial_enabled) or
   * set_keep_clean_sequences(true): hand over the cleaned contigs of the last
   * predict(), indexed by FASTA index (== sequence_id). The partial-gene module
   * needs them for its sequence features, the per-gene FASTA writers for the
   * CDS. Empty when neither is on or after a previous take.
   */
  std::vector<std::string> take_clean_sequences();
  /// Keep the cleaned contigs of each predict() for take_clean_sequences()
  /// without partial genes (dgf_infer's --faa / --ffn: no second FASTA read).
  void set_keep_clean_sequences(bool on);

  /**
   * Partial-gene streaming. When set, predict() runs the per-stop argmax + the
   * partial-gene per-contig work of contigs that are not re-ranked on a CPU
   * worker while the GPU scores later single-pass units; the re-ranked contigs
   * are a tail step after scoring. predict() then returns no rows:
   * take_partial_processor() hands over the processor, whose finish() gives the
   * partial-gene output (== apply_partial_genes on predict()'s rows). Pass
   * nullptr to turn it off.
   */
  void set_partial_stream(const partial::Bundle *bundle,
                          const partial::Params &prm,
                          const PostProcessConfig &cfg, int dump_level);
  /**
   * Single-pass encoder contexts for packed units (see
   * PipelineConfig::sp_encoder_streams); before the first predict().
   */
  void set_encoder_streams(int n);
  /** Device bytes the single-pass encoder workers hold, or will hold once
   *  the first packed unit creates them (0 before the engines load or when
   *  serial). */
  int64_t encoder_worker_bytes() const;
  std::unique_ptr<partial::ContigProcessor> take_partial_processor();

  /**
   * Streaming without --partial-genes. When on (with the per-stop argmax),
   * predict() runs the per-stop argmax, WIS and the
   * length-conditional threshold (apply_post_processing with `cfg`) of the
   * contigs that are not re-ranked on a CPU worker (`threads` OpenMP threads)
   * while the GPU scores later single-pass units; the re-ranked contigs are a
   * tail step after scoring. predict(.., false) then returns rows whose
   * non-re-ranked part is ALREADY post-processed, and take_pp_streamed()
   * returns true once with the per-row "still raw" mask (the re-ranked tail;
   * empty = none): finish_post_processing(rows, mask, cfg) ==
   * apply_post_processing on the unstreamed rows. Otherwise it returns false
   * and the caller post-processes all rows.
   */
  void set_pp_stream(bool on, const PostProcessConfig &cfg, int threads);
  bool take_pp_streamed(std::vector<uint8_t> &raw_mask);

  /**
   * Get configuration.
   */
  const PipelineConfig &config() const;

  /**
   * NCBI translation table that was actually used for ORF extraction in the
   * last ``predict()``. When ``config().genetic_code == 0`` this is the value
   * picked by the codon-table classifier; otherwise it equals
   * ``config().genetic_code``.
   */
  int resolved_genetic_code() const;

  /**
   * The table each contig of the last ``predict()`` was scored under, by FASTA
   * index (== sequence_id). Empty when it was ``resolved_genetic_code()`` for
   * all of them: always, unless ``config().genetic_code`` is
   * ``kGeneticCodeContig``.
   */
  const std::vector<std::uint8_t> &contig_genetic_codes() const;

  /**
   * Check if pipeline is ready.
   */
  bool is_ready() const;

  /**
   * Warm up the pipeline (load model, allocate buffers).
   */
  void warmup();

  /**
   * Pre-size the per-run buffers (2-bit / N-mask staging, ORF finder scratch,
   * N-filter + pinned ORF staging, single-pass unit / map buffers, re-ranker
   * scratch) for an input whose cleaned contigs are known before the
   * run (the prefetched FASTA), so the first predict() does not grow them in
   * its timed span. Count-dependent buffers use an ORF-density estimate;
   * anything it under-sizes still grows on demand. Buffers only
   * grow, so outputs are unchanged (the same state a larger earlier genome
   * of a --manifest run leaves behind).
   */
  void presize(const std::vector<std::string> &clean_seqs);

  /**
   * Whether set_pp_stream's streamed post-processing is used for an input:
   * >= DGF_PP_STREAM_MIN_CONTIGS contigs (default 512) or >=
   * DGF_PP_STREAM_MIN_BP bases (default 12 Mbp); DGF_PP_STREAM=1 = always.
   * Otherwise predict() returns raw rows and the caller post-processes them
   * (same output). The
   * --partial-genes stream (set_partial_stream) follows the same rule.
   */
  static bool pp_stream_wanted(const std::vector<std::string> &clean_seqs);
  // The input-shape part of pp_stream_wanted (no DGF_PP_STREAM override).
  static bool stream_shape(const std::vector<std::string> &clean_seqs);

private:
  // The pipeline's state and private steps (src/pipeline_internal.hpp).
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace dgf

#endif // DGF_PIPELINE_HPP
