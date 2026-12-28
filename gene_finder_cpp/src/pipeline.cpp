#include "codon_index.cuh"
#include "log.hpp"
#include "pipeline_internal.hpp"
#include "sidecar.hpp"

#include <fstream>

namespace dgf {

// ============================================================================
// Stats Implementation
// ============================================================================

void InferencePipeline::Stats::print() const {
  std::cout << "=== Pipeline Statistics ===" << std::endl;
  std::cout << "Sequences processed: " << num_sequences << std::endl;
  std::cout << "Total bases: " << total_bases << std::endl;
  std::cout << "ORFs found: " << num_orfs_found << std::endl;
  if (num_orfs_n_filtered > 0)
    std::cout << "ORFs N-filtered: " << num_orfs_n_filtered << std::endl;
  if (num_orfs_prefiltered > 0)
    std::cout << "ORFs pre-filtered (top-K): " << num_orfs_prefiltered
              << std::endl;
  std::cout << "ORFs scored: " << num_orfs_scored << std::endl;
  std::cout << "Predictions: " << num_predictions << std::endl;
  std::cout << std::endl;
  std::cout << "Timing breakdown:" << std::endl;
  std::cout << "  FASTA reading: " << fasta_read_time_ms << " ms" << std::endl;
  std::cout << "  ORF detection: " << orf_find_time_ms << " ms" << std::endl;
  std::cout << "  Model inference: " << inference_time_ms << " ms" << std::endl;
  std::cout << "  Total time: " << total_time_ms << " ms" << std::endl;
  std::cout << std::endl;
  std::cout << "Throughput: " << orfs_per_second << " ORFs/sec" << std::endl;
  if (num_open3_candidates > 0) {
    std::cout << "3'-open candidates: " << num_open3_candidates << " ("
              << num_open3_rows << " rows), enumeration "
              << partial_open3_enum_ms << " ms, argmax "
              << partial_open3_argmax_ms << " ms" << std::endl;
  }
}

// ============================================================================
// InferencePipeline: the public API, forwarding to Impl
// ============================================================================

InferencePipeline::InferencePipeline(const PipelineConfig &config)
    : impl_(std::make_unique<Impl>(config)) {}
InferencePipeline::~InferencePipeline() = default;

int InferencePipeline::classify_table(
    const std::vector<std::string> &clean_seqs) {
  return impl_->classify_table(clean_seqs);
}
TableChoice
InferencePipeline::classify_tables(const std::vector<std::string> &clean_seqs) {
  return impl_->classify_tables(clean_seqs, nullptr);
}
std::vector<GenePrediction>
InferencePipeline::predict_clean(std::vector<std::string> &clean_seqs,
                                 const std::vector<int32_t> &fasta_index,
                                 const TableChoice &tables) {
  return impl_->predict_clean(clean_seqs, fasta_index, tables);
}
std::vector<GenePrediction>
InferencePipeline::predict_clean(const std::vector<std::string> &clean_seqs,
                                 const std::vector<int32_t> &fasta_index,
                                 int table) {
  return impl_->predict_clean(clean_seqs, fasta_index, table);
}
std::vector<GenePrediction>
InferencePipeline::predict(const std::string &fasta_path,
                           bool apply_post_processing) {
  return impl_->predict(fasta_path, apply_post_processing);
}
void InferencePipeline::preclassify(FastaInput &input) {
  impl_->preclassify(input);
}
std::vector<GenePrediction>
InferencePipeline::predict(FastaInput &&input, bool apply_post_processing) {
  return impl_->predict(std::move(input), apply_post_processing);
}
void InferencePipeline::predict_streaming(
    const std::string &fasta_path,
    std::function<void(std::vector<GenePrediction> &)> callback,
    size_t sequences_per_batch) {
  impl_->predict_streaming(fasta_path, std::move(callback),
                           sequences_per_batch);
}
const InferencePipeline::Stats &InferencePipeline::stats() const {
  return impl_->stats_;
}
const std::vector<std::string> &InferencePipeline::sequence_names() const {
  return impl_->sequence_names_;
}
std::vector<std::string> InferencePipeline::take_clean_sequences() {
  return std::move(impl_->last_clean_seqs_);
}
void InferencePipeline::set_keep_clean_sequences(bool on) {
  impl_->keep_clean_seqs_ = on;
}
void InferencePipeline::set_partial_stream(const partial::Bundle *bundle,
                                           const partial::Params &prm,
                                           const PostProcessConfig &cfg,
                                           int dump_level) {
  Impl &p = *impl_;
  p.pgs_bundle_ = bundle;
  p.pgs_prm_ = prm;
  p.pgs_prm_.gbm_device = p.config_.device_id; // GBMs on this pipeline's GPU
  p.pgs_cfg_ = cfg;
  p.pgs_dump_level_ = dump_level;
}
void InferencePipeline::set_encoder_streams(int n) {
  impl_->config_.sp_encoder_streams = n;
  if (impl_->single_pass_scorer_)
    impl_->single_pass_scorer_->set_encoder_streams(n);
}
int64_t InferencePipeline::encoder_worker_bytes() const {
  return impl_->single_pass_scorer_
             ? impl_->single_pass_scorer_->encoder_worker_bytes_estimate()
             : 0;
}
std::unique_ptr<partial::ContigProcessor>
InferencePipeline::take_partial_processor() {
  return std::move(impl_->partial_proc_);
}
void InferencePipeline::set_pp_stream(bool on, const PostProcessConfig &cfg,
                                      int threads) {
  impl_->pps_on_ = on;
  impl_->pps_cfg_ = cfg;
  impl_->pps_threads_ = threads;
}
bool InferencePipeline::take_pp_streamed(std::vector<uint8_t> &raw_mask) {
  const bool r = impl_->pp_applied_;
  impl_->pp_applied_ = false;
  raw_mask = std::move(impl_->pp_raw_);
  impl_->pp_raw_.clear();
  return r;
}
const PipelineConfig &InferencePipeline::config() const {
  return impl_->config_;
}
int InferencePipeline::resolved_genetic_code() const {
  return impl_->resolved_genetic_code_;
}
const std::vector<std::uint8_t> &
InferencePipeline::contig_genetic_codes() const {
  return impl_->contig_genetic_codes_;
}
bool InferencePipeline::is_ready() const { return impl_->is_ready(); }
void InferencePipeline::warmup() { impl_->warmup(); }
void InferencePipeline::presize(const std::vector<std::string> &clean_seqs) {
  impl_->presize(clean_seqs);
}

// ============================================================================
// InferencePipeline Implementation
// ============================================================================

InferencePipeline::Impl::Impl(const PipelineConfig &config) : config_(config) {
  if (const std::string why = config_.validation_error(); !why.empty())
    throw std::runtime_error("Invalid pipeline configuration: " + why);
  // keep_argmax_with_wis=false with WIS on drops the per-stop argmax: WIS sees
  // every start (ablation). The default keeps both (argmax -> [re-rank] ->
  // WIS -> length threshold). An enabled re-ranker with a sidecar path forces
  // both on (the block below, before the load is tried; a failed load keeps
  // them on): a config without a re-ranker path keeps its choice.
  if (config_.gbm_reranker_enabled && !config_.gbm_reranker_path.empty()) {
    // the re-ranker rewrites every row it gets: it needs one row per stop
    config_.keep_argmax_with_wis = true;
    config_.max_score_per_stop_frame = true;
  }
  if (config_.post_process.wis_enabled && config_.max_score_per_stop_frame &&
      !config_.keep_argmax_with_wis) {
    config_.max_score_per_stop_frame = false;
  }
  if (config_.gbm_reranker_enabled && !config_.gbm_reranker_path.empty()) {
    try {
      trace_mark("reranker_load_begin");
      reranker_ = std::make_unique<CodingReranker>(config_.gbm_reranker_path);
      std::cerr << "[DGF] Loaded coding-potential GBM re-ranker: "
                << config_.gbm_reranker_path << std::endl;
      // The GBM bins only fit the contigs they were tuned on: warn when this
      // run re-ranks a different set (sidecar gbm_tuning vs auto_gbm*). Once
      // per process (every pipeline would print the same).
      if (!config_.post_process.length_threshold_bins_gbm.empty()) {
        const std::string mm = config_.gbm_tuning_mismatch();
        static std::atomic<bool> warned{false};
        if (!mm.empty() && !warned.exchange(true))
          detail::log_warn(
              "GBM tuning rule mismatch: ", mm,
              ". Re-tune (gene-finder tune-reranker) or match it.");
      }
      // The GBM-tuned length thresholds are applied per call, to the calls the
      // re-ranker re-scored (GenePrediction::reranked; see
      // apply_post_processing).
    } catch (const std::exception &e) {
      detail::log_warn("failed to load re-ranker (", e.what(), "); disabling.");
      reranker_.reset();
    }
  }

  // Clear any sticky CUDA errors from previous operations
  // This helps identify where actual errors occur rather than having them
  // appear at the first subsequent CUDA call
  cudaError_t prev_err = cudaGetLastError();
  if (prev_err != cudaSuccess) {
    detail::log_warn("Cleared sticky CUDA error from previous operation: ",
                     cudaGetErrorString(prev_err));
  }

  // A throw below (bad engine, OOM) releases the streams, events and buffers
  // already created (callers that retry a bad sidecar must not leak them).
  try {
    init_resources();
  } catch (...) {
    release();
    throw;
  }
}

void InferencePipeline::Impl::init_resources() {
  // Set CUDA device
  trace_mark("pipe_cuda_begin");
  CHECK_CUDA(cudaSetDevice(config_.device_id));
  trace_mark("pipe_cuda_set_device");

  // Create the CUDA streams
  for (int i = 0; i < 2; i++)
    streams_[i].create();

  trace_mark("pipe_streams_created");
  init_components();
  trace_mark("pipe_components");
  allocate_buffers();
  trace_mark("pipe_buffers");
}

InferencePipeline::Impl::~Impl() { release(); }

void InferencePipeline::Impl::release() noexcept {
  // Synchronize all streams before cleanup to detect any pending errors
  // This prevents sticky CUDA errors from propagating to future operations.
  // The buffers, streams and events are then freed by their owners.
  for (int i = 0; i < 2; i++)
    if (streams_[i])
      cudaStreamSynchronize(streams_[i]);
}

void InferencePipeline::Impl::adopt_cpu_threads() const {
  // num_cpu_threads > 0: the OpenMP team of the calling thread (the ICV is
  // per thread, so it is set by the constructor and again by every predict
  // entry point, whichever thread calls it).
  if (config_.num_cpu_threads > 0)
    omp_adopt(config_.num_cpu_threads);
}

void InferencePipeline::Impl::init_components() {
  adopt_cpu_threads();

  // Create sequence encoder
  seq_encoder_ = std::make_unique<SequenceEncoder>();

  // Create ORF finder. When detecting, build it for table 11 (set-A stops), the
  // classifier's pick for almost every genome, so warmup() primes the finder
  // the scan will use and the first genome does not rebuild it inside its
  // timed run; a T4 / T25 genome rebuilds it on demand (set-B stops).
  rebuild_orf_finder_for_table(
      detects_genetic_code(config_.genetic_code) ? 11 : config_.genetic_code);

  init_single_pass();
}

void InferencePipeline::Impl::init_single_pass() {
  // The *.singlepass.json sidecar (sidecar.hpp: one parser with
  // from_engine): geometry + the engine files (resolved relative to the
  // sidecar's directory).
  const auto info = read_sidecar(config_.model_path);
  if (!info)
    throw std::runtime_error("Cannot open single-pass sidecar: " +
                             config_.model_path);
  if (!info->has_engine)
    throw std::runtime_error("single-pass sidecar has no geometry: " +
                             config_.model_path);
  sp_geo_ = info->geo;
  // 0 (no features) or the 4 codon-GC features (gc1, gc2, gc3, log-length)
  // the host / device feature code writes; anything else would overrun them.
  if (sp_geo_.n_features != 0 && sp_geo_.n_features != 4)
    throw std::invalid_argument(
        "single-pass sidecar: n_features must be 0 or 4, got " +
        std::to_string(sp_geo_.n_features) + " (" + config_.model_path + ")");

  const std::string &enc = info->encoder_engine;
  const std::string &fus = info->fusion_engine;

  // Engines a fused kernel of the sidecar replaces are not loaded (start-up
  // time); finish_init() below loads any the init_fused_* calls leave on.
  DeferEngines defer;
  defer.encoder = !info->fused_encoder_weights.empty();
  defer.fusion = !info->fused_head_weights.empty();
  single_pass_scorer_ = std::make_unique<SinglePassScorer>(
      enc, fus, sp_geo_, config_.device_id, kSinglePassMapBudgetBytes, defer);
  single_pass_scorer_->set_encoder_streams(config_.sp_encoder_streams);

  // Fused upstream attention-pool path: load the pool constants sidecar
  // (little-endian int32 header [magic, H, C, up_w], then float32 W_attn[H*C],
  // b_attn[H], pos_enc[up_w*C]) and hand them to the scorer. The fused fusion
  // engine (up_preproj input) pairs with this.
  if (sp_geo_.fused_up_pool) {
    const std::string &cf = info->pool_const;
    std::ifstream pf(cf, std::ios::binary);
    if (!pf.is_open())
      throw std::runtime_error("Cannot open fused pool constants: " + cf);
    int32_t hdr[4];
    pf.read(reinterpret_cast<char *>(hdr), sizeof(hdr));
    const int H = hdr[1], Cc = hdr[2], upw = hdr[3];
    if (hdr[0] != 0x46555001 || H != sp_geo_.pool_heads ||
        Cc != sp_geo_.tower_dim || upw != sp_geo_.upstream_bp)
      throw std::runtime_error("fused pool constants header mismatch: " + cf);
    std::vector<float> W((size_t)H * Cc), b(H), pe((size_t)upw * Cc);
    pf.read(reinterpret_cast<char *>(W.data()), W.size() * sizeof(float));
    pf.read(reinterpret_cast<char *>(b.data()), b.size() * sizeof(float));
    pf.read(reinterpret_cast<char *>(pe.data()), pe.size() * sizeof(float));
    if (!pf)
      throw std::runtime_error("fused pool constants truncated: " + cf);
    single_pass_scorer_->init_fused_pool(W.data(), b.data(), pe.data());
  }
  // Optional segment-masked encoder (sidecar capability "encoder_masked",
  // written by the exporter only after a bit-exactness check against the plain
  // encoder): packs many small contig windows of a packed unit into one
  // encoder enqueue. Sidecars without it keep the per-window path.
  if (info->has_masked_encoder)
    single_pass_scorer_->init_masked_encoder(
        info->masked_engine, info->masked_sentinel, info->masked_gap,
        info->masked_max_window);
  // Optional fused narrow encoder (sidecar capability "encoder_fused"): one
  // kernel instead of the encoder engines for every window.
  if (!info->fused_encoder_weights.empty())
    single_pass_scorer_->init_fused_encoder(
        info->fused_encoder_weights, info->fused_sentinel, info->fused_gap);
  // Optional fused fusion network (sidecar capability "head_fused").
  if (!info->fused_head_weights.empty())
    single_pass_scorer_->init_fused_head(info->fused_head_weights);
  single_pass_scorer_->finish_init();
}

void InferencePipeline::Impl::allocate_buffers() {
  // Initial sequence buffer size (grows on demand to max(need, 2 x current) in
  // process_batch). 1 MB of 2-bit packed bases = 4 Mbp, so a small input does
  // not pay for a large up-front device + pinned allocation.
  d_seq2bit_.allocate(1024 * 1024);
  d_seq_offsets_.allocate(10000);

  // Pinned host memory for sequence data (faster async transfers)
  h_seq2bit_pinned_.allocate(d_seq2bit_.capacity());
  h_seq_offsets_pinned_.allocate(d_seq_offsets_.capacity());
}

bool InferencePipeline::Impl::ensure_table(int table) {
  if (table == resolved_genetic_code_)
    return false;
  rebuild_orf_finder_for_table(table);
  return true;
}

void InferencePipeline::Impl::finish_stats(
    std::chrono::high_resolution_clock::time_point t0) {
  stats_.total_time_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::high_resolution_clock::now() - t0)
                             .count();
  if (stats_.total_time_ms > 0)
    stats_.orfs_per_second =
        stats_.num_orfs_scored * 1000.0 / stats_.total_time_ms;
}

void InferencePipeline::Impl::rebuild_orf_finder_for_table(int table) {
  // Mirrors gene_finder.codon_table.{stop_set_for, start_set_for}: starts are
  // identical across the tables ({ATG, GTG, TTG}); only the stop set differs
  // (detail::codon_masks): set-A {TAA, TAG, TGA} for table 11, set-B {TAA,
  // TAG} for tables 4 and 25, {TAA, TGA} for table 15. Auto-detect mode passes
  // 11 here so the initial (warmed-up) finder is set-A; the classifier then
  // either keeps it (T11) or rebuilds with set-B (T4/T25).
  ORFFinderConfig orf_config;
  orf_config.min_len = config_.min_orf_len;
  orf_config.max_len = config_.max_orf_len;
  orf_config.use_atg = true;
  orf_config.use_gtg = true;
  orf_config.use_ttg = true;
  const uint64_t stops = detail::codon_masks(table).stop;
  orf_config.use_taa = stops >> detail::kTAA & 1;
  orf_config.use_tag = stops >> detail::kTAG & 1;
  orf_config.use_tga = stops >> detail::kTGA & 1;

  // A table switch only re-uploads the 64-byte codon table: the result rows
  // and scan scratch are kept (no second finder, no device-wide cudaFree).
  if (orf_finder_)
    orf_finder_->set_stop_codons(orf_config.use_taa, orf_config.use_tag,
                                 orf_config.use_tga, streams_[0]);
  else
    orf_finder_ = std::make_unique<ORFFinder>(orf_config);
  resolved_genetic_code_ = table;
}

bool InferencePipeline::Impl::is_ready() const {
  return single_pass_scorer_ != nullptr && orf_finder_ != nullptr;
}

void InferencePipeline::Impl::warmup() {
  // Without a warm-up the first genome of every process pays CUDA lazy module
  // loading + TensorRT first-enqueue setup inside its timed predict(). Run one
  // synthetic contig through the full scoring path (ORF finder, encoder tiles
  // incl. a full tile, full + partial fusion batches, re-ranker, prediction
  // build) and discard the result.
  if (single_pass_scorer_) {
    // One full encoder tile + a partial one: enough to load every module and
    // run every TRT context once (a genome-sized warm-up contig would also
    // pre-size the per-contig buffers, but costs far more load time than the
    // buffer growth it saves). DGF_WARMUP_BP overrides the length; 0 skips the
    // warm-up.
    constexpr int64_t kMaxWarmupBp = int64_t{64} << 20;
    const size_t L = static_cast<size_t>(env_int64(
        "DGF_WARMUP_BP", (int64_t)sp_geo_.tile + 4096, 0, kMaxWarmupBp));
    if (L == 0)
      return;
    std::string seq(L, 'A');
    uint64_t x = 0x9E3779B97F4A7C15ull; // deterministic xorshift
    const char *acgt = "ACGT";
    for (size_t i = 0; i < L; ++i) {
      x ^= x << 13;
      x ^= x >> 7;
      x ^= x << 17;
      seq[i] = acgt[x & 3];
    }
    std::vector<std::string> seqs{seq};
    std::vector<int32_t> idx{0};
    trace_mark("warmup_seq_built");
    if (detects_genetic_code(config_.genetic_code))
      (void)dgf::classify_scan(seqs, dgf::ClassifyBackend::GPU);
    (void)process_batch(seqs, idx);
    CHECK_CUDA(cudaDeviceSynchronize());
    stats_ = Stats{};
  }
}

void InferencePipeline::Impl::reserve_seq_staging(size_t packed_data_size,
                                                  size_t offsets_size) {
  seq_dev_seqs_ = nullptr; // d_seq2bit_ may move: re-armed by the upload
  const size_t n_off = (offsets_size + sizeof(int64_t) - 1) / sizeof(int64_t);
  if (packed_data_size > d_seq2bit_.capacity() ||
      n_off > d_seq_offsets_.capacity() ||
      packed_data_size > h_seq2bit_pinned_.capacity() ||
      n_off > h_seq_offsets_pinned_.capacity())
    CHECK_CUDA(cudaStreamSynchronize(streams_[0]));
  // Sequence bytes: max(need + 256, 2 x current) (+256 B slack: an exact-size
  // buffer never ends at a kernel's last word); offsets: 2 x need. A failed
  // growth (OOM on a huge job) leaves an empty buffer of capacity 0, so the
  // next job reallocates (--serve, the bindings). The pinned host buffers are
  // sized before the encoder writes directly into them.
  const auto seq_growth = [](size_t n, size_t cap) {
    return std::max(n + 256, 2 * cap);
  };
  const auto twice = [](size_t n, size_t) { return 2 * n; };
  d_seq2bit_.grow(packed_data_size, seq_growth);
  d_seq_offsets_.grow(n_off, twice);
  h_seq2bit_pinned_.grow(packed_data_size, seq_growth);
  h_seq_offsets_pinned_.grow(n_off, twice);
}

bool InferencePipeline::pp_stream_wanted(
    const std::vector<std::string> &clean_seqs) {
  if (dgf::env_on("DGF_PP_STREAM")) // forces the stream (0 / off: dgf_infer)
    return true;
  return stream_shape(clean_seqs);
}

bool InferencePipeline::stream_shape(
    const std::vector<std::string> &clean_seqs) {
  // strict parse: a negative or malformed value is an error
  const size_t min_contigs = static_cast<size_t>(
      env_int64("DGF_PP_STREAM_MIN_CONTIGS", 512, 0, INT64_MAX));
  const size_t min_bp = static_cast<size_t>(
      env_int64("DGF_PP_STREAM_MIN_BP", 12000000, 0, INT64_MAX));
  size_t total = 0;
  for (const auto &c : clean_seqs)
    total += c.size();
  return clean_seqs.size() >= min_contigs || total >= min_bp;
}

void InferencePipeline::Impl::presize(
    const std::vector<std::string> &clean_seqs) {
  if (clean_seqs.empty())
    return;
  CHECK_CUDA(cudaSetDevice(config_.device_id));
  size_t total = 0;
  for (const auto &c : clean_seqs)
    total += c.size();
  if (total == 0)
    return;
  const size_t n = clean_seqs.size();
  // Large / many-contig inputs (the streamed-post-processing shape): growth
  // in the run is a small share there, and the count-estimated reservations
  // (pinned ORF staging etc.) cost more in setup than they save, so they keep
  // the in-run sizing.
  if (stream_shape(clean_seqs))
    return;
  // ORF candidates per base (both strands): ~0.03 on bacterial genomes; 0.04
  // over-sizes the count-dependent buffers a little rather than regrowing.
  auto est_orfs = [](size_t bp) { return bp / 25 + 1024; };

  // 2-bit + offsets staging, the encoder's host N mask and the device mask
  // (used when the genome has a masked byte).
  reserve_seq_staging(SequenceEncoder::packed_size(total),
                      (n + 1) * sizeof(int64_t));
  reserve_host_mask(total);
  reserve_dev_mask(total);

  // ORF finder: the result rows (the next-stop scratch grows per chunk).
  if (orf_finder_)
    orf_finder_->presize(static_cast<int64_t>(total), streams_[0]);

  // Device N-filter prefix sum + keep flags, pinned ORF staging
  // (count-dependent: estimated). The canonical arena is left to the run: it
  // is sized there on a helper thread, under the N-filter and the D2H.
  const size_t orfs_est = est_orfs(total);
  if (config_.max_n_fraction < 1.0f &&
      total <= static_cast<size_t>(INT32_MAX)) {
    (void)reserve_n_filter(total + 1, orfs_est);
    cudaGetLastError(); // a failed reservation regrows in the run instead
  }
  reserve_orf_stage(orfs_est); // as the run grows it

  // Single-pass scorer: the units score_single_pass would build (consecutive
  // (contig, strand) groups packed up to DGF_PACK_BP bases), largest unit.
  if (single_pass_scorer_) {
    UnitPacker packer(pack_bp_limit(*single_pass_scorer_));
    size_t n_units = 0, max_tok = 0, max_groups = 0;
    size_t tok = 0, groups = 0;
    for (const auto &c : clean_seqs) {
      const long len = static_cast<long>(c.size());
      if (len < config_.min_orf_len)
        continue; // no ORF -> no group
      for (int strand = 0; strand < 2; ++strand) {
        if (packer.starts_unit(len)) {
          ++n_units;
          tok = 0;
          groups = 0;
        }
        tok += static_cast<size_t>(len);
        ++groups;
        max_tok = std::max(max_tok, tok);
        max_groups = std::max(max_groups, groups);
      }
    }
    if (max_tok > 0)
      single_pass_scorer_->reserve_units(max_tok, est_orfs(max_tok) / 2,
                                         n_units > 2, max_groups > 1);
  }

  // Re-ranker (plain batched path, default 64 MB chunks): contigs it
  // re-scores, their bytes, long ORFs and survivors (estimated). (Streamed
  // inputs returned above: they size it with CodingReranker::prepare.)
  if (reranker_ && reranker_->loaded()) {
    size_t rr_bytes = 0, rr_n = 0;
    for (const auto &c : clean_seqs)
      if (config_.reranked_contig(c.size())) {
        rr_bytes += c.size();
        ++rr_n;
      }
    if (rr_n > 0)
      reranker_->reserve(rr_bytes, rr_n, rr_bytes / 1500 + 64,
                         rr_bytes / 80 + 64);
  }
  CHECK_CUDA(cudaStreamSynchronize(streams_[0]));
}

void InferencePipeline::Impl::reserve_n_mask(size_t n) {
  seq_dev_seqs_ = nullptr; // d_n_mask_ may move: re-armed by the upload
  // Grow to max(n, 2 x current): geometric across batches, but the first real
  // genome after the small warm-up gets an exact-size buffer (pinned
  // allocation time grows with its size).
  if (n > d_n_mask_.capacity() || n > h_n_mask_pinned_.capacity())
    CHECK_CUDA(cudaStreamSynchronize(streams_[0]));
  d_n_mask_.grow(n, growth::doubling);
  h_n_mask_pinned_.grow(n, growth::doubling);
}

void InferencePipeline::Impl::reserve_host_mask(size_t n) {
  if (n <= h_n_mask_cap_)
    return;
  h_n_mask_.reset(new uint8_t[n]); // uninitialized: pages touched on write
  h_n_mask_cap_ = n;
}

void InferencePipeline::Impl::reserve_dev_mask(size_t n) {
  if (n <= d_n_mask_.capacity())
    return;
  seq_dev_seqs_ = nullptr; // d_n_mask_ moves: re-armed by the upload
  CHECK_CUDA(cudaStreamSynchronize(streams_[0]));
  d_n_mask_.grow(n, growth::doubling);
}

bool InferencePipeline::Impl::reserve_n_filter(size_t cs_need,
                                               size_t n_orfs) noexcept {
  const bool cs = d_n_count_cs_dev_.try_grow(cs_need, growth::exact);
  const bool keep = d_orf_keep_.try_grow(n_orfs, growth::exact);
  return cs && keep;
}

void InferencePipeline::Impl::reserve_orf_stage(size_t n) {
  if (n <= h_orf_stage_cap_)
    return;
  h_orf_stage_cap_ = 0; // set again once both allocations succeeded
  h_orf_stage_i32_.reset();
  h_orf_stage_i8_.reset();
  const size_t cap = growth::request_plus_quarter(n, 0);
  h_orf_stage_i32_.allocate(3 * cap);
  h_orf_stage_i8_.allocate(2 * cap);
  h_orf_stage_cap_ = cap;
}

} // namespace dgf
