// Private to the InferencePipeline translation units (src/pipeline*.cpp):
// the includes they share and their small file-local helpers.
#ifndef DGF_SRC_PIPELINE_INTERNAL_HPP
#define DGF_SRC_PIPELINE_INTERNAL_HPP

#include "dgf/env.hpp"
#include "dgf/pipeline.hpp"
#include "dgf/startup_trace.hpp"
#include "helper_lanes.hpp"
#include "log.hpp"
#include "n_filter_gpu.hpp"
#include "omp_budget.hpp"
#include "open3_gpu.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <future>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <utility>

#ifdef DGF_WITH_OPENMP
#include <omp.h>
#endif

#include "coding_reranker.hpp"
#include "dgf/codon_classifier.hpp"
#include "dgf/cuda_utils.hpp"
#include "dgf/device_buffer.hpp"
#include "dgf/fasta_reader.hpp"
#include "dgf/partial_genes.hpp"
#include "dgf/sequence_encoder.hpp"
#include "dgf/single_pass.hpp"
#include "orf_finder.cuh"
#include "profiling.hpp"

namespace dgf {
// InferencePipeline's state and steps (the public class forwards to it;
// src/pipeline.cpp). Defined here so every pipeline TU sees the members.
// Strand token arrays of a batch's contigs (see Impl::early_tok_).
struct EarlyTokens {
  std::vector<std::vector<int8_t>> fwd, rev; // per batch-local contig
};

class InferencePipeline::Impl {
public:
  explicit Impl(const PipelineConfig &config);
  ~Impl();
  Impl(const Impl &) = delete;
  Impl &operator=(const Impl &) = delete;

  // The public API's work (see pipeline.hpp).
  int classify_table(const std::vector<std::string> &clean_seqs);
  std::vector<GenePrediction>
  predict_clean(const std::vector<std::string> &clean_seqs,
                const std::vector<int32_t> &fasta_index, int table);
  // config_.genetic_code's table(s) for the cleaned contigs.
  TableChoice classify_tables(const std::vector<std::string> &clean_seqs,
                              const ClassifyStaging *staging);
  // Two-table scoring: `tables` with the `unclear` contigs that score better
  // under table 4 switched to it (complete genes only, also with
  // --partial-genes).
  TableChoice score_two_tables(const std::vector<std::string> &clean_seqs,
                               const std::vector<size_t> &unclear,
                               TableChoice tables);
  std::vector<GenePrediction>
  predict_clean(std::vector<std::string> &clean_seqs,
                const std::vector<int32_t> &fasta_index,
                const TableChoice &tables);
  // The two predict_clean()s around `score`: fresh stats, timed.
  std::vector<GenePrediction>
  score_clean(const std::vector<std::string> &clean_seqs,
              const std::function<std::vector<GenePrediction>()> &score);
  std::vector<GenePrediction> predict(const std::string &fasta_path,
                                      bool apply_post_processing);
  void preclassify(FastaInput &input);
  std::vector<GenePrediction> predict(FastaInput &&input,
                                      bool apply_post_processing);
  void
  predict_streaming(const std::string &fasta_path,
                    std::function<void(std::vector<GenePrediction> &)> callback,
                    size_t sequences_per_batch);
  bool is_ready() const;
  void warmup();
  void presize(const std::vector<std::string> &clean_seqs);

  std::vector<GenePrediction> predict_input(FastaInput *pre,
                                            const std::string &fasta_path,
                                            bool apply_post_processing);

  PipelineConfig config_;
  Stats stats_{}; // value-initialized: read by stats() before any run
  std::vector<std::string> sequence_names_;
  int resolved_genetic_code_ = 11;
  // The last run's table per FASTA index (empty: resolved_genetic_code_).
  std::vector<std::uint8_t> contig_genetic_codes_;
  // By FASTA index: 1 = scored in a later batch of this run, under another
  // table (process_by_table); the partial-gene stream leaves these contigs to
  // it. Empty otherwise.
  std::vector<std::uint8_t> later_contigs_;
  std::vector<std::string> last_clean_seqs_; // take_clean_sequences()
  // The last predict()'s cleaned contigs when not kept, freed on a helper
  // (joined by the next predict() and by the destructor: a std::async future)
  std::future<void> retired_clean_;
  bool keep_clean_seqs_ = false;                // set_keep_clean_sequences()
  const partial::Bundle *pgs_bundle_ = nullptr; // partial-gene streaming
  partial::Params pgs_prm_;
  PostProcessConfig pgs_cfg_;
  int pgs_dump_level_ = -1;
  std::unique_ptr<partial::ContigProcessor> partial_proc_;
  bool pps_on_ = false; // streaming without --partial-genes (set_pp_stream)
  PostProcessConfig pps_cfg_;
  int pps_threads_ = 4;
  bool pp_applied_ = false;
  std::vector<uint8_t> pp_raw_; // per returned row: 1 = not yet post-processed
  bool pps_allow_ = false;      // only inside predict()
  bool pgs_allow_ =
      true; // predict(): input shape allows the partial-gene stream

  // Components
  std::unique_ptr<SequenceEncoder> seq_encoder_;
  std::unique_ptr<ORFFinder> orf_finder_;
  std::unique_ptr<CodingReranker>
      reranker_; // optional coding-potential GBM re-ranker
  // The single-pass scorer (encoder + fusion engines of the sidecar).
  std::unique_ptr<SinglePassScorer> single_pass_scorer_;
  // single-pass unit prep (prep_lane_count() lanes)
  std::unique_ptr<HelperLanes> prep_lanes_;
  // Whole-genome batches: each contig's strand token arrays, built on a prep
  // lane while the ORF scan and the canonical sort run (they depend only on
  // the sequence); score_single_pass takes them for the unit preps.
  std::future<EarlyTokens> early_tok_;
  const std::vector<std::string> *early_tok_seqs_ = nullptr;
  void start_early_tokens(const std::vector<std::string> &sequences);
  // waits for (and drops) an early token build that was not taken
  void drop_early_tokens() noexcept;
  // The batch whose 2-bit sequence (+ N mask when masked) d_seq2bit_ holds,
  // uploaded by encode_and_upload (seq_h2d_ev_ recorded after the copies):
  // the single-pass units build their strand tokens from it on the GPU.
  const std::vector<std::string> *seq_dev_seqs_ = nullptr;
  bool seq_dev_masked_ = false;
  CudaEvent seq_h2d_ev_;
  SinglePassGeometry sp_geo_;

  // CUDA streams (the pipeline's work runs on streams_[0])
  CudaStream streams_[2];

  // --partial-genes GPU 3'-open enumeration (lazily created).
  std::unique_ptr<Open3Gpu> open3_gpu_;

  // GPU memory for sequence data
  DeviceBuffer<uint8_t> d_seq2bit_;
  DeviceBuffer<int64_t> d_seq_offsets_;
  DeviceBuffer<uint8_t> d_n_mask_;

  // Device N-fraction filter scratch (prefix sum + per-ORF keep mask; CUB
  // temp). Reused across batches.
  DeviceBuffer<int64_t> d_n_count_cs_dev_; // device prefix sum
  DeviceBuffer<uint8_t> d_orf_keep_;       // device per-ORF keep flags
  // Sparse N mask (few bytes outside ACGTU: the usual assembly): the
  // encoder's runs, uploaded instead of the byte-per-base mask and expanded
  // on the device; the N filter counts from the N runs (all on streams_[0])
  MaskRuns mask_runs_;
  DeviceBuffer<int64_t> d_run_start_, d_nrun_start_, d_nrun_cum_;
  DeviceBuffer<int32_t> d_run_len_, d_nrun_len_;
  DeviceBuffer<uint8_t> d_run_cls_;
  DeviceBuffer<char> cub_temp_;           // CUB DeviceScan temp storage
  std::vector<uint8_t> scratch_orf_keep_; // host copy of the keep mask
  // Grow the N-filter scratch (exact; a failed allocation fails softly and
  // the host scan runs instead). True if both buffers are large enough.
  bool reserve_n_filter(size_t cs_need, size_t n_orfs) noexcept;

  // Pinned host memory for sequence data (faster H2D transfers)
  PinnedBuffer<uint8_t> h_seq2bit_pinned_;
  PinnedBuffer<int64_t> h_seq_offsets_pinned_;
  PinnedBuffer<uint8_t> h_n_mask_pinned_; // the classifier's staging
  // The encoder's host N mask: pageable and never zero-filled, so a batch
  // touches only the chunks holding a masked byte (with the sparse mask the
  // device rebuilds the rest from the runs); an all-ACGT input never reads it.
  std::unique_ptr<uint8_t[]> h_n_mask_;
  size_t h_n_mask_cap_ = 0;

  // Reusable scratch buffers - sized on demand, cleared (not freed) per batch.
  // Avoids per-batch malloc/free in process_batch() hot path.
  std::vector<int64_t> scratch_offsets_;
  std::vector<std::string_view> scratch_seq_views_;
  std::vector<int64_t> scratch_n_count_cs_;
  std::vector<float> scratch_all_scores_;

  // Canonical-sort arena, persistent across batches so the sort's
  // ~45 B/candidate is allocated (and page-faulted) once, not per batch:
  //  - pinned D2H staging of the raw GPU ORF arrays (starts|stops|seq_ids as
  //    int32 x cap, strands|frames as int8 x cap);
  //  - the 16 B/row sort keys;
  //  - the bucket counters of the (seq, strand, 4 kb stop bin) counting sort;
  //  - the sorted output arrays (swapped into the batch's ORFBatch and back).
  PinnedBuffer<int32_t> h_orf_stage_i32_; // 3 x h_orf_stage_cap_
  PinnedBuffer<int8_t> h_orf_stage_i8_;   // 2 x h_orf_stage_cap_
  size_t h_orf_stage_cap_ = 0;            // rows
  // GPU canonical sort: one event per staged array's D2H (canon_take_sorted
  // copies each array into the arena as soon as it has arrived)
  CudaEvent canon_d2h_ev_[5];
  // Size the pinned ORF staging for n rows (+25 %; grow-only).
  void reserve_orf_stage(size_t n);
  struct FreeDeleter {
    void operator()(void *p) const { std::free(p); }
  };
  std::unique_ptr<void, FreeDeleter> canon_keys_; // std::malloc'd
  size_t canon_keys_cap_ = 0;                     // rows
  std::vector<uint32_t> canon_bucket_;
  std::vector<int64_t> canon_seq_base_;
  ORFBatch canon_orfs_;

  // Initialize components
  void init_components();

  // Build the single-pass scorer from the *.singlepass.json sidecar.
  void init_single_pass();

  // (Re)build orf_finder_ for a specific NCBI translation table. Driven by
  // ``config_.genetic_code`` at init and by the auto-classifier at
  // predict-time.
  void rebuild_orf_finder_for_table(int table);
  // Rebuild for `table` unless it is already the resolved one; true if it
  // rebuilt.
  bool ensure_table(int table);
  // total_time_ms since t0 and orfs_per_second (predict / predict_streaming).
  void finish_stats(std::chrono::high_resolution_clock::time_point t0);
  // omp_set_num_threads(num_cpu_threads) on the calling thread when set.
  void adopt_cpu_threads() const;

  // Grow the N-mask buffers (device + pinned host) to >= n bytes.
  void reserve_n_mask(size_t n);
  // The encoder's host mask (>= n bytes, contents undefined) / the device
  // mask alone (a batch with a masked byte).
  void reserve_host_mask(size_t n);
  void reserve_dev_mask(size_t n);
  // --genetic-code auto: the classifier on cleaned contigs, staged through the
  // N-mask buffers (predict() and preclassify()); returns the NCBI table(s).
  TableChoice classify_staged(const std::vector<std::string> &clean_seqs,
                              int64_t total_bases);
  // Grow the 2-bit sequence + offsets staging (device + pinned host).
  void reserve_seq_staging(size_t packed_bytes, size_t offsets_bytes);

  // Constructor body after validation (streams, components, buffers) / the
  // destructor's (and a throwing constructor's) first step: drain the
  // streams; the members then free themselves. Safe on a partly built
  // pipeline.
  void init_resources();
  void release() noexcept;

  // Allocate GPU buffers
  void allocate_buffers();

  // Process a batch of sequences. The candidate stage keeps ORF coordinates
  // in one int32 global space over the batch, so a batch longer than
  // INT32_MAX bases (DGF_MAX_BATCH_BP lowers it) is split into contig runs that
  // each fit, scored one after another (no streamed post-processing / partial
  // stream on a split batch: the caller's plain tail handles the rows). A
  // single contig longer than that throws.
  std::vector<GenePrediction>
  process_batch(const std::vector<std::string> &sequences,
                const std::vector<int32_t> &seq_indices);
  // process_batch per genetic code: one batch for the contigs of each table
  // (one in all when they share it), the rows merged in contig order. Ends
  // with resolved_genetic_code_ == tables.table and contig_genetic_codes_ set.
  std::vector<GenePrediction>
  process_by_table(std::vector<std::string> &sequences,
                   const std::vector<int32_t> &seq_indices,
                   const TableChoice &tables);
  // One run of process_batch (total length <= INT32_MAX).
  std::vector<GenePrediction>
  process_batch_one(const std::vector<std::string> &sequences,
                    const std::vector<int32_t> &seq_indices);
  // process_batch_one's stages, in order, on its shared state (defined in
  // pipeline_candidates.cpp): the 3'-open helper, the 2-bit encode + H2D, the
  // GPU ORF scan (canonical-arena sizing, device N-filter, rows D2H), the
  // N-filter on host rows, the canonical sort, the 3'-open append and the
  // scoring dispatch.
  struct BatchCtx;
  void start_open3_enum(BatchCtx &b);
  void complete_host_mask(BatchCtx &b);
  void encode_and_upload(BatchCtx &b);
  void scan_orfs(BatchCtx &b);
  void start_canon_sizing(BatchCtx &b, int n_orfs_gpu);
  void run_device_n_filter(BatchCtx &b, int n_orfs_gpu);
  void stage_orf_rows(BatchCtx &b, int n_orfs_gpu);
  void apply_n_filter(BatchCtx &b);
  void canonicalize(BatchCtx &b);
  void append_open3(BatchCtx &b);
  std::vector<GenePrediction>
  dispatch_scoring(BatchCtx &b, const std::vector<int32_t> &seq_indices,
                   size_t num_complete);

  // Convert scores to predictions (converts global coords to per-sequence
  // local). `sequences` (batch-local, indexed by ORFBatch seq_ids) is needed
  // only when the coding-potential re-ranker is active.
  // ORFs [0, num_complete) are complete candidates; [num_complete, num_orfs)
  // are 3'-open candidates (appended by append_open3_candidates).
  std::vector<GenePrediction> scores_to_predictions(
      const ORFBatch &orfs, const float *scores, size_t num_orfs,
      const std::vector<int32_t> &seq_indices,
      const std::vector<int64_t> &offsets,
      const std::vector<std::string> &sequences, size_t num_complete);

  // Canonical sort of the n rows staged in h_orf_stage_* (rows with
  // keep[i] == 0 dropped when keep != nullptr) into `orfs` (the canon_orfs_
  // arena, swapped in; capacity >= kept + extra). Counting sort by
  // (seq, strand, 4 kb stop bin), then each bucket sorted by
  // (seq, strand, stop, start).
  // `sized` (if valid) is the helper pre-sizing canon_orfs_; joined before the
  // decode. Returns false (orfs untouched) if a row has an out-of-range seq id.
  bool canon_sort_staged(const std::vector<int64_t> &offsets,
                         const uint8_t *keep, size_t n, size_t extra,
                         ORFBatch &orfs, std::future<void> &sized);
  // The m rows staged already in canonical order (canon_sort_gpu) into the
  // arena, swapped into `orfs` (capacity >= m + extra).
  void canon_take_sorted(size_t m, size_t extra, ORFBatch &orfs,
                         std::future<void> &sized);

  // --partial-genes: append the 3'-open candidates of every batch contig to
  // `orfs` (global coordinates), grouped per (contig, strand, frame).
  void append_open3_candidates(
      const std::vector<std::vector<partial::Open3Candidate>> &per_contig,
      const std::vector<int64_t> &offsets, ORFBatch &orfs);

  // Re-score the per-stop argmax survivors with the coding-potential GBM (in
  // place, per contig). The long ORFs that self-train each contig's coding
  // table are taken from the complete candidates [cand_lo, num_complete); a
  // caller re-scoring only some contigs (contig-sorted candidates) may pass
  // just their range.
  void apply_reranker(std::vector<GenePrediction> &predictions,
                      const ORFBatch &orfs,
                      const std::vector<int32_t> &seq_indices,
                      const std::vector<int64_t> &offsets,
                      const std::vector<std::string> &sequences,
                      size_t num_complete, size_t cand_lo = 0);
  // apply_reranker, then the scalar score gate re-applied to the re-ranked
  // scores (see effective_score_gate).
  void rerank_and_gate(std::vector<GenePrediction> &predictions,
                       const ORFBatch &orfs,
                       const std::vector<int32_t> &seq_indices,
                       const std::vector<int64_t> &offsets,
                       const std::vector<std::string> &sequences,
                       size_t num_complete, size_t cand_lo = 0);

  // Single-pass scoring: group ORFs by (sequence, strand), encode each contig's
  // non-coding maps once via SinglePassScorer, and fill all_scores by ORF
  // index.
  // on_unit (optional): called after each scoring unit with the number of
  // leading batch-local contigs whose candidates are all scored.
  void score_single_pass(const std::vector<std::string> &sequences,
                         const std::vector<int64_t> &offsets,
                         const ORFBatch &orfs, std::vector<float> &all_scores,
                         const std::function<void(size_t)> *on_unit = nullptr);

  // partial-gene streaming: score + per-contig argmax + partial genes (see
  // set_partial_stream). Returns false (nothing done) when the batch does not
  // qualify; the caller then takes the normal path.
  bool score_and_stream_partial(const std::vector<std::string> &sequences,
                                const std::vector<int32_t> &seq_indices,
                                const std::vector<int64_t> &offsets,
                                const ORFBatch &orfs, size_t num_complete);

  // The streamed paths' scoring loop: score_single_pass while a worker thread
  // runs setup(), then step(lo, hi) on each newly scored range of batch
  // contigs, in order. Joins the worker (rethrowing its error, or the scoring
  // error after stopping it) and returns the time scoring ended (now_ms).
  double run_prefix_stream(const std::vector<std::string> &sequences,
                           const std::vector<int64_t> &offsets,
                           const ORFBatch &orfs, std::function<void()> setup,
                           std::function<void(size_t, size_t)> step);

  // The streamed paths' re-ranker sizing: scratch + pinned staging for the
  // re-ranked (`tail`) contigs, candidates [cb[l], cb[l + 1]) per contig.
  void prepare_stream_reranker(const std::vector<std::string> &sequences,
                               const std::vector<uint8_t> &tail,
                               const std::vector<size_t> &cb,
                               const ORFBatch &orfs);
  // streaming without --partial-genes: score + per-contig argmax +
  // post-processing (see set_pp_stream). Returns false (nothing done) when the
  // batch does not qualify; otherwise `out` holds the post-processed rows.
  bool score_and_stream_pp(const std::vector<std::string> &sequences,
                           const std::vector<int32_t> &seq_indices,
                           const std::vector<int64_t> &offsets,
                           const ORFBatch &orfs,
                           std::vector<GenePrediction> &out);
};

// opt-in stage timers (DGF_STAGE_PROFILE=1).
inline void wr_stage(const char *name, double t0) {
  static const bool on = dgf::env_on("DGF_STAGE_PROFILE");
  if (on)
    detail::prof_line("stage+", name, now_ms() - t0);
}

// Single-pass packing: consecutive (contig, strand) groups go into one
// scoring unit up to this many bases (DGF_PACK_BP, default 4 Mbp; 0 = one
// unit per group). 0 when the scorer cannot pack. Read by the scorer and by
// presize(), which must build the same units.
inline long pack_bp_limit(const SinglePassScorer &sp) {
  const long pack_bp =
      static_cast<long>(env_int64("DGF_PACK_BP", 4000000, 0, INT64_MAX));
  return sp.packing_supported() ? pack_bp : 0;
}

// The packing rule itself (score_single_pass's pack_units and presize):
// feed the groups' lengths in order; a group starts a new unit when it is the
// first, packing is off (pack_bp <= 0) or the unit would exceed pack_bp.
class UnitPacker {
public:
  explicit UnitPacker(long pack_bp) : pack_bp_(pack_bp) {}
  // Add a group of len bases; true if it starts a new unit.
  bool starts_unit(long len) {
    const bool start = !any_ || pack_bp_ <= 0 || acc_ + len > pack_bp_;
    if (start) {
      any_ = true;
      acc_ = 0;
    }
    acc_ += len;
    return start;
  }

private:
  long pack_bp_;
  long acc_ = 0;
  bool any_ = false;
};

} // namespace dgf

#endif // DGF_SRC_PIPELINE_INTERNAL_HPP
