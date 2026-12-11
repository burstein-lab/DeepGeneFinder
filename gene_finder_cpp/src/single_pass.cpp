#include "dgf/env.hpp"
#include "dgf/startup_trace.hpp"
#include "fused_head.hpp"
#include "fused_head_wide.hpp"
#include "single_pass_internal.hpp"
#include "single_pass_kernels.hpp"

#include "dgf/trt_loader.hpp"
#include <NvInfer.h>
#include <cuda_runtime.h>

#include <algorithm>
#ifdef DGF_WITH_OPENMP
#include <parallel/algorithm>
#endif
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "dgf/cuda_utils.hpp"
#include "log.hpp"
#include "logits_to_scores.hpp"
#include "profiling.hpp"
#include "trt_util.hpp"

namespace dgf {

namespace {

TrtLogger g_sp_logger("[TensorRT/sp] ");

// Pinned input staging layout of one unit (see enqueue_impl).
size_t unit_stage_bytes(size_t L, size_t n, bool packed, size_t fv_floats) {
  auto al = [](size_t b) { return (b + 255) & ~size_t(255); };
  return al(L) + 3 * al(n * 4) + (packed ? 2 * al(n * 4) : 0) +
         fv_floats * sizeof(float);
}

} // namespace

std::vector<int>
SinglePassScorer::sort_by_start(const std::vector<int32_t> &starts) {
  // Indices sorted by (start, index): ties, if any, resolve by index
  // (deterministic). Up to 4M rows a stable LSD radix sort on the start
  // (11-bit digits over the key range, input in index order) gives that order
  // (cheaper than a comparison sort; the GPU waits on unit 0's prep).
  // Larger: the packed-key parallel sort.
  const size_t n = starts.size();
  std::vector<int> order(n);
  if (n == 0)
    return order;
  if (n <= (size_t(1) << 22)) {
    int32_t mn = starts[0], mx = starts[0];
    for (size_t i = 1; i < n; ++i) {
      mn = std::min(mn, starts[i]);
      mx = std::max(mx, starts[i]);
    }
    const uint32_t range = static_cast<uint32_t>(static_cast<int64_t>(mx) - mn);
    constexpr int kBits = 11;
    constexpr uint32_t kMask = (1u << kBits) - 1;
    int passes = 0;
    for (uint32_t r = range; r; r >>= kBits)
      ++passes;
    std::vector<uint32_t> key(n);
    for (size_t i = 0; i < n; ++i)
      key[i] = static_cast<uint32_t>(static_cast<int64_t>(starts[i]) - mn);
    for (size_t i = 0; i < n; ++i)
      order[i] = static_cast<int>(i);
    std::vector<int> tmp(passes > 0 ? n : 0);
    std::vector<uint32_t> cnt(size_t(1) << kBits);
    for (int ps = 0; ps < passes; ++ps) {
      const int sh = ps * kBits;
      std::fill(cnt.begin(), cnt.end(), 0u);
      for (size_t i = 0; i < n; ++i)
        ++cnt[(key[i] >> sh) & kMask];
      uint32_t acc = 0;
      for (uint32_t &c : cnt) {
        const uint32_t v = c;
        c = acc;
        acc += v;
      }
      for (size_t i = 0; i < n; ++i) {
        const int o = order[i];
        tmp[cnt[(key[o] >> sh) & kMask]++] = o;
      }
      order.swap(tmp);
    }
    return order;
  }
  std::vector<std::pair<int32_t, int32_t>> k(n);
  for (size_t i = 0; i < n; ++i)
    k[i] = {starts[i], static_cast<int32_t>(i)};
#ifdef DGF_WITH_OPENMP
  __gnu_parallel::sort(k.begin(), k.end());
#else
  std::sort(k.begin(), k.end());
#endif
  for (size_t i = 0; i < n; ++i)
    order[i] = k[i].second;
  return order;
}

void validate_geometry(const SinglePassGeometry &g) {
  auto bad = [](const std::string &what) {
    throw std::invalid_argument("single-pass geometry: " + what);
  };
  auto num = [](long v) { return std::to_string(v); };
  if (g.tile <= 0)
    bad("tile must be > 0, got " + num(g.tile));
  if (g.halo < 0)
    bad("halo must be >= 0, got " + num(g.halo));
  if (g.step <= 0 || g.step != g.tile - 2 * g.halo)
    bad("step must equal tile - 2 * halo > 0 (tile " + num(g.tile) + ", halo " +
        num(g.halo) + "), got " + num(g.step));
  if (g.fusion_batch <= 0)
    bad("fusion_batch must be > 0, got " + num(g.fusion_batch));
  if (g.tower_dim <= 0)
    bad("tower_dim must be > 0, got " + num(g.tower_dim));
  const std::pair<const char *, int> windows[] = {
      {"upstream_bp", g.upstream_bp},
      {"downstream_bp", g.downstream_bp},
      {"orf_head_bp", g.orf_head_bp},
      {"orf_tail_bp", g.orf_tail_bp}};
  for (const auto &w : windows)
    if (w.second < 0)
      bad(std::string(w.first) + " must be >= 0, got " + num(w.second));
  if (g.n_features != 0 && g.n_features != 4)
    bad("n_features must be 0 or 4, got " + num(g.n_features));
  const std::pair<const char *, int> flags[] = {
      {"use_up", g.use_up},
      {"use_start", g.use_start},
      {"use_end", g.use_end},
      {"use_downstream", g.use_downstream},
      {"fused_up_pool", g.fused_up_pool},
      {"amortized_pool", g.amortized_pool},
      {"fp16_map", g.fp16_map},
      {"gpu_features", g.gpu_features}};
  for (const auto &f : flags)
    if (f.second != 0 && f.second != 1)
      bad(std::string(f.first) + " must be 0 or 1, got " + num(f.second));
  if (g.fused_up_pool && g.pool_heads != 1 && g.pool_heads != 4 &&
      g.pool_heads != 8)
    bad("pool_heads must be 1, 4 or 8 for a fused upstream pool, got " +
        num(g.pool_heads));
}

// ---- SinglePassScorer: the public API, forwarding to Impl ----------------

SinglePassScorer::SinglePassScorer(const std::string &encoder_engine_path,
                                   const std::string &fusion_engine_path,
                                   const SinglePassGeometry &geo, int device_id,
                                   size_t map_budget_bytes, DeferEngines defer)
    : impl_(std::make_unique<Impl>(encoder_engine_path, fusion_engine_path, geo,
                                   device_id, map_budget_bytes, defer)) {}
SinglePassScorer::~SinglePassScorer() = default;

const SinglePassGeometry &SinglePassScorer::geometry() const {
  return impl_->geo_;
}
void SinglePassScorer::set_encoder_streams(int n) {
  impl_->enc_streams_req_ = n;
}
bool SinglePassScorer::init_fused_encoder(const std::string &weights_path,
                                          int sentinel, int gap) {
  return impl_->init_fused_encoder(weights_path, sentinel, gap);
}

bool SinglePassScorer::init_fused_head(const std::string &weights_path) {
  return impl_->init_fused_head(weights_path);
}
void SinglePassScorer::finish_init() { impl_->finish_init(); }

void SinglePassScorer::Impl::finish_init() {
  const bool enc = defer_.encoder && !fe_on_;
  const bool fus = defer_.fusion && !fh_on_;
  defer_ = {};
  if (!enc && !fus)
    return; // the fused kernels replace every deferred engine
  const bool out16 = enc_out_fp16_, in32 = enc_in_i32_;
  load_engines(enc ? enc_path_ : std::string(),
               fus ? fus_path_ : std::string());
  // init_fused_pool / init_masked_encoder ran with the assumed I/O
  if (enc && (enc_out_fp16_ != out16 || enc_in_i32_ != in32))
    throw std::runtime_error(
        "single-pass encoder engine I/O differs from the fused encoder's "
        "(int32 tokens, fp16 map): " +
        enc_path_);
}

bool SinglePassScorer::Impl::init_fused_head(const std::string &path) {
  const int C = geo_.tower_dim, H = geo_.pool_heads, hb = geo_.orf_head_bp;
  if (env_off("DGF_SP_FUSED_HEAD"))
    return false;
  // the file names its kernel: DGFH = one thread per candidate (C <= 16),
  // DGFW = the wide three-kernel path (C = 32 ... 128)
  std::ifstream f(path, std::ios::binary);
  char magic[4] = {};
  int hdr[11] = {};
  f.read(magic, 4);
  f.read(reinterpret_cast<char *>(hdr), sizeof hdr);
  const bool wide = f && std::memcmp(magic, "DGFW", 4) == 0;
  const bool geo_ok =
      geo_.fused_up_pool != 0 && geo_.use_up != 0 && geo_.use_start != 0 &&
      geo_.use_end == 0 && geo_.use_downstream == 0 && geo_.n_features == 4 &&
      (wide ? fusedheadw::supported(C, H, hb) : fusedhead::supported(C, H, hb));
  if (!geo_ok) {
    detail::log_warn(
        "sidecar head_fused (", path,
        ") ignored: unsupported geometry; using the fusion engine");
    return false;
  }
  if (!(wide ? fusedheadw::device_fits(C, H, hb)
             : fusedhead::device_fits(C, H, hb))) {
    detail::log_warn("sidecar head_fused (", path,
                     ") ignored: the kernel's shared memory does not fit this "
                     "GPU; using the fusion engine");
    return false;
  }
  const int S = (hb + 2) / 3;
  if (!f || (!wide && std::memcmp(magic, "DGFH", 4) != 0) || hdr[0] != 1 ||
      hdr[1] != C || hdr[2] != H || hdr[3] != hb || hdr[4] != S ||
      hdr[5] != 4 || hdr[6] != 32 || hdr[7] != 2 * C + 32 || hdr[8] != 96 ||
      hdr[9] != 48)
    throw std::runtime_error("fused head weights: bad header or geometry: " +
                             path);
  std::vector<float> w(wide ? fusedheadw::f32_count(C, H, hb)
                            : fusedhead::weight_count(C, H, hb));
  f.read(reinterpret_cast<char *>(w.data()), w.size() * sizeof(float));
  std::vector<__half> w16(wide ? fusedheadw::f16_count(C, H) : 0);
  f.read(reinterpret_cast<char *>(w16.data()), w16.size() * sizeof(__half));
  if (!f)
    throw std::runtime_error("fused head weights truncated: " + path);
  d_fh_w_.allocate(w.size());
  CHECK_CUDA(cudaMemcpy(d_fh_w_.data(), w.data(), w.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
  // Without the fusion engine the batch is free (per-candidate kernels: the
  // scores do not depend on it), so it is raised to fill the GPU: narrow
  // head (one thread per candidate) 64 K per launch; wide head (its tail runs
  // 32 candidates per block) 16 K.
  const int want_batch = wide ? kWideHeadBatch : kNarrowHeadBatch;
  if (geo_.fusion_batch < want_batch) {
    geo_.fusion_batch = want_batch;
    allocate_fusion_buffers();
    d_up_preproj_.allocate((size_t)want_batch * H * C);
    d_vlo_.reset();
    d_vhi_.reset();
  }
  if (wide) {
    const size_t B = geo_.fusion_batch;
    d_fh_w16_.allocate(w16.size());
    CHECK_CUDA(cudaMemcpy(d_fh_w16_.data(), w16.data(),
                          w16.size() * sizeof(__half), cudaMemcpyHostToDevice));
    d_fh_sp_.allocate(B * H * C);
    d_fh_z_.allocate(fusedheadw::z_rows(static_cast<int>(B)) * 2 * C);
  }
  fh_wide_ = wide;
  fh_on_ = true;
  return true;
}

bool SinglePassScorer::init_masked_encoder(const std::string &engine_path,
                                           int sentinel, int gap,
                                           int max_window) {
  return impl_->init_masked_encoder(engine_path, sentinel, gap, max_window);
}
void SinglePassScorer::init_fused_pool(const float *W_attn, const float *b_attn,
                                       const float *pos_enc) {
  impl_->init_fused_pool(W_attn, b_attn, pos_enc);
}
std::vector<float> SinglePassScorer::score_contig(
    const std::vector<int8_t> &tokens, const std::vector<int32_t> &starts,
    const std::vector<int32_t> &stops, const std::vector<float> &fv) {
  return impl_->score_contig(tokens, starts, stops, fv, nullptr);
}
std::vector<float> SinglePassScorer::score_contig(
    const std::vector<int8_t> &tokens, const std::vector<int32_t> &starts,
    const std::vector<int32_t> &stops, const std::vector<float> &fv,
    const std::vector<int> *presorted_order) {
  return impl_->score_contig(tokens, starts, stops, fv, presorted_order);
}
std::vector<float> SinglePassScorer::score_packed(
    const std::vector<int8_t> &tokens, const std::vector<int> &contig_offsets,
    const std::vector<int32_t> &starts, const std::vector<int32_t> &stops,
    const std::vector<int32_t> &orf_clo, const std::vector<int32_t> &orf_chi,
    const std::vector<float> &fv, const std::vector<int> *presorted_order) {
  return impl_->score_packed(tokens, contig_offsets, starts, stops, orf_clo,
                             orf_chi, fv, presorted_order);
}
void SinglePassScorer::enqueue(
    const std::vector<int8_t> &tokens, const std::vector<int32_t> &starts,
    const std::vector<int32_t> &stops, const std::vector<float> &fv,
    const std::vector<int> *presorted_order,
    const std::vector<int> *contig_offsets, const std::vector<int32_t> *orf_clo,
    const std::vector<int32_t> *orf_chi, const DeviceTokens *device_tokens) {
  impl_->enqueue(tokens, starts, stops, fv, presorted_order, contig_offsets,
                 orf_clo, orf_chi, device_tokens);
}
std::vector<float> SinglePassScorer::collect() { return impl_->collect(); }
bool SinglePassScorer::pre_encode(const int8_t *tokens, int L, int min_start,
                                  int max_stop) {
  return impl_->pre_encode(tokens, L, min_start, max_stop);
}
void SinglePassScorer::clear_pre_encode() noexcept {
  impl_->clear_pre_encode();
}
void SinglePassScorer::discard_inflight() noexcept {
  impl_->discard_inflight();
}
void SinglePassScorer::reserve_units(size_t max_tokens, size_t max_orfs,
                                     bool pinned, bool packed) {
  impl_->reserve_units(max_tokens, max_orfs, pinned, packed);
}
bool SinglePassScorer::packing_supported() const {
  return impl_->packing_supported();
}
int64_t SinglePassScorer::encoder_worker_bytes() const {
  return impl_->encoder_worker_bytes();
}
int64_t SinglePassScorer::encoder_worker_bytes_estimate() const {
  return impl_->encoder_worker_bytes_estimate();
}

SinglePassScorer::Impl::Impl(const std::string &encoder_engine_path,
                             const std::string &fusion_engine_path,
                             const SinglePassGeometry &geo, int device_id,
                             size_t map_budget_bytes, DeferEngines defer)
    : geo_(geo), map_budget_bytes_(map_budget_bytes) {
  validate_geometry(geo_); // before any CUDA work
  // A throw (missing engine, OOM) releases what was already created: callers
  // that retry a bad sidecar (bindings) must not leak it.
  try {
    trace_mark("sp_cuda_init_begin");
    CHECK_CUDA(cudaSetDevice(device_id));
    stream_.create();
    trace_mark("sp_cuda_init_end");
    // Deferred only where a fused kernel can stand in: the fused encoder needs
    // the fp16 up-only map, the fused head the fused up pool.
    defer_.encoder = defer.encoder && geo_.use_up && !geo_.use_downstream &&
                     geo_.fused_up_pool && geo_.fp16_map;
    defer_.fusion = defer.fusion && geo_.fused_up_pool;
    enc_path_ = encoder_engine_path;
    fus_path_ = fusion_engine_path;
    if (defer_.encoder) { // checked in finish_init if the engine is loaded
      enc_out_fp16_ = true;
      enc_in_i32_ = true;
    }
    load_engines(defer_.encoder ? std::string() : encoder_engine_path,
                 defer_.fusion ? std::string() : fusion_engine_path);
    trace_mark("sp_engines_loaded");
    // Encoder output scratch: one tile worth, both maps (tiles run
    // one-per-enqueue).
    d_enc_up_.allocate((size_t)geo_.tile * geo_.tower_dim);
    if (geo_.use_downstream)
      d_enc_down_.allocate((size_t)geo_.tile * geo_.tower_dim);
    allocate_fusion_buffers();
  } catch (...) {
    release();
    throw;
  }
}

SinglePassScorer::Impl::~Impl() { release(); }

void SinglePassScorer::Impl::release() noexcept {
  // Drain this scorer's streams before anything their work may still use is
  // released (cudaFree would wait for the device anyway, but only
  // implicitly).
  if (stream_)
    cudaStreamSynchronize(stream_);
  for (auto &w : enc_workers_)
    if (w.stream)
      cudaStreamSynchronize(w.stream);
  enc_workers_.clear(); // each worker's context before its memory
  if (mk_ctx_ && DGF_ENV_ON_CACHED("DGF_SP_PROFILE"))
    std::cerr << "[sp-profile] masked encoder: " << mk_windows_
              << " windows in " << mk_batches_ << " enqueues\n";
  mk_ctx_.reset();
  mk_engine_.reset();
  enc_ctx_.reset();
  enc_engine_.reset();
  fus_ctx_.reset();
  fus_engine_.reset();
  runtime_.reset();
}

// An empty path leaves that engine unloaded (DeferEngines).
void SinglePassScorer::Impl::load_engines(const std::string &enc_path,
                                          const std::string &fus_path) {
  if (enc_path.empty() && fus_path.empty())
    return;
  if (!runtime_) {
    runtime_.reset(trt_create_runtime(g_sp_logger));
    if (!runtime_)
      throw std::runtime_error("Failed to create TensorRT runtime");
    trace_mark("sp_runtime_created");
  }
  if (!enc_path.empty()) {
    enc_engine_.reset(deserialize(runtime_.get(), enc_path));
    trace_mark("sp_enc_deserialized");
    enc_ctx_.reset(enc_engine_->createExecutionContext());
    trace_mark("sp_enc_ctx");
    if (!enc_ctx_)
      throw std::runtime_error("Failed to create the encoder context");
  }
  if (!fus_path.empty()) {
    fus_engine_.reset(deserialize(runtime_.get(), fus_path));
    trace_mark("sp_fus_deserialized");
    fus_ctx_.reset(fus_engine_->createExecutionContext());
    fus_shape_nb_ = -1;
    if (!fus_ctx_)
      throw std::runtime_error("Failed to create the fusion context");
  }

  // Auto-detect the non-coding input precision from the fusion engine: fp16 I/O
  // (opt-in, faster) vs fp32 (default, exact). The gather + buffers follow
  // suit. Skip when the fused engine is loaded - it has no "fu" input (upstream
  // is pre-pooled).
  const char *nc_name =
      geo_.fused_up_pool
          ? nullptr
          : (geo_.use_up ? "fu" : (geo_.use_downstream ? "fd" : nullptr));
  if (!fus_path.empty())
    fu_fp16_ = nc_name && fus_engine_->getTensorDataType(nc_name) ==
                              nvinfer1::DataType::kHALF;
  if (enc_path.empty())
    return;
  // encoder I/O dtypes (fp16 feat_up, int32 x_tokens).
  enc_out_fp16_ = geo_.use_up && enc_engine_->getTensorDataType("feat_up") ==
                                     nvinfer1::DataType::kHALF;
  enc_in_i32_ =
      enc_engine_->getTensorDataType("x_tokens") == nvinfer1::DataType::kINT32;
  if (enc_out_fp16_ && (geo_.use_downstream || !geo_.fp16_map))
    throw std::runtime_error(
        "fp16-output encoder needs the fp16 map path (up-only, fused pool)");
}

void SinglePassScorer::Impl::allocate_fusion_buffers() {
  int B = geo_.fusion_batch, C = geo_.tower_dim;
  // Non-coding buffers sized to the engine's dtype: 2 bytes (fp16) or 4 (fp32).
  const size_t nc = fu_fp16_ ? 2u : sizeof(float);
  // allocate the materialized non-coding windows only for
  // the paths that read them (upstream: unfused only; downstream: if present).
  // The fused upstream pool skips the [fusion_batch, upstream_bp, tower_dim]
  // upstream windows (+ mask); a model without a downstream tower skips the
  // downstream ones.
  const bool need_fu = geo_.use_up && !geo_.fused_up_pool;
  const bool need_fd = geo_.use_downstream != 0;
  if (need_fu) {
    d_fu_.allocate((size_t)B * geo_.upstream_bp * C * nc);
    d_mu_.allocate((size_t)B * geo_.upstream_bp * nc);
  }
  if (need_fd) {
    d_fd_.allocate((size_t)B * geo_.downstream_bp * C * nc);
    d_md_.allocate((size_t)B * geo_.downstream_bp * nc);
  }
  d_xs_.allocate((size_t)B * geo_.orf_head_bp);
  d_xe_.allocate((size_t)B * geo_.orf_tail_bp);
  d_fv_.allocate((size_t)B * geo_.n_features);
  d_logits_.allocate((size_t)B * 2);
  d_winlo_.allocate((size_t)B);
  d_winlo_dn_.allocate((size_t)B); // downstream
}

void SinglePassScorer::Impl::init_fused_pool(const float *W_attn,
                                             const float *b_attn,
                                             const float *pos_enc) {
  const int H = geo_.pool_heads, C = geo_.tower_dim, up = geo_.upstream_bp,
            B = geo_.fusion_batch;
  // a second call replaces the first one's buffers
  d_W_attn_.allocate((size_t)H * C);
  d_b_attn_.allocate((size_t)H);
  d_pos_enc_.allocate((size_t)up * C);
  d_up_preproj_.allocate((size_t)B * H * C);
  CHECK_CUDA(cudaMemcpy(d_W_attn_.data(), W_attn, (size_t)H * C * sizeof(float),
                        cudaMemcpyHostToDevice));
  h_W_attn_.assign(W_attn, W_attn + (size_t)H * C);
  CHECK_CUDA(cudaMemcpy(d_b_attn_.data(), b_attn, (size_t)H * sizeof(float),
                        cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_pos_enc_.data(), pos_enc,
                        (size_t)up * C * sizeof(float),
                        cudaMemcpyHostToDevice));
  // Amortized pool: Bpos[j,h] = pos_enc[j]*W[h] + b[h] is constant (computed
  // once below); A rows grow with the map in encode_range.
  // The fused upstream pool runs on the fp16 map with the amortized
  // projection (cast_project_f16 builds map + A rows, pool_amortized_reg
  // pools) - what the exporter writes.
  if (!geo_.fp16_map || !geo_.amortized_pool)
    throw std::runtime_error("fused_up_pool engines require fp16_map and "
                             "amortized_pool (re-export the engine)");
  if (H != 1 && H != 4 && H != 8)
    throw std::runtime_error("fused_up_pool supports pool_heads 1, 4 or 8");
  fuse_cast_project_ = geo_.use_up != 0;
  // Direct writes point the TRT output at arbitrary map rows (tile and packed-
  // contig offsets); keep every address 256 B-aligned by requiring a row to be
  // a multiple of 256 B (C=128 fp16). Narrower towers use scratch +
  // cast_project_f16.
  direct_map_ = fuse_cast_project_ && enc_out_fp16_ && !geo_.use_downstream &&
                ((size_t)geo_.tower_dim * sizeof(__half)) % 256 == 0;
  if (direct_map_)
    d_enc_up_.reset(); // encoder writes into the map; scratch unused
  d_halo_save_.reset();
  if (direct_map_)
    d_halo_save_.allocate((size_t)geo_.halo * geo_.tower_dim);
  d_Bpos_.allocate((size_t)up * H);
  project_pos_attn(d_pos_enc_.data(), up, C, H, d_W_attn_.data(),
                   d_b_attn_.data(), d_Bpos_.data(), stream_);
}

std::vector<float> SinglePassScorer::Impl::score_contig(
    const std::vector<int8_t> &tokens, const std::vector<int32_t> &starts,
    const std::vector<int32_t> &stops, const std::vector<float> &fv,
    const std::vector<int> *presorted_order) {
  // collect() returns the oldest queued unit: with units of enqueue() still in
  // flight it would hand back theirs
  if (!inflight_.empty())
    throw std::logic_error(
        "SinglePassScorer::score_contig: units of enqueue() still in flight "
        "(collect() them first)");
  enqueue_impl(tokens, starts, stops, fv, presorted_order, nullptr, nullptr,
               nullptr);
  return collect();
}

std::vector<float> SinglePassScorer::Impl::score_packed(
    const std::vector<int8_t> &tokens, const std::vector<int> &contig_offsets,
    const std::vector<int32_t> &starts, const std::vector<int32_t> &stops,
    const std::vector<int32_t> &orf_clo, const std::vector<int32_t> &orf_chi,
    const std::vector<float> &fv, const std::vector<int> *presorted_order) {
  if (!packing_supported())
    throw std::runtime_error("score_packed: unsupported geometry");
  if (!inflight_.empty())
    throw std::logic_error(
        "SinglePassScorer::score_packed: units of enqueue() still in flight "
        "(collect() them first)");
  enqueue_impl(tokens, starts, stops, fv, presorted_order, &contig_offsets,
               &orf_clo, &orf_chi);
  return collect();
}

void SinglePassScorer::Impl::enqueue(
    const std::vector<int8_t> &tokens, const std::vector<int32_t> &starts,
    const std::vector<int32_t> &stops, const std::vector<float> &fv,
    const std::vector<int> *presorted_order,
    const std::vector<int> *contig_offsets, const std::vector<int32_t> *orf_clo,
    const std::vector<int32_t> *orf_chi, const DeviceTokens *device_tokens) {
  if (contig_offsets && !packing_supported())
    throw std::runtime_error("score_packed: unsupported geometry");
  if (device_tokens) {
    const DeviceTokens &d = *device_tokens;
    if (!tokens.empty() || !d.seq2bit || d.base.empty() ||
        d.len.size() != d.base.size() || d.fwd.size() != d.base.size())
      throw std::invalid_argument("enqueue: bad device_tokens");
  }
  struct Reset {
    const DeviceTokens *&p;
    ~Reset() { p = nullptr; }
  } reset{cur_dtok_};
  cur_dtok_ = device_tokens;
  enqueue_impl(tokens, starts, stops, fv, presorted_order, contig_offsets,
               orf_clo, orf_chi);
}

void SinglePassScorer::Impl::reserve_units(size_t max_tokens, size_t max_orfs,
                                           bool pinned, bool packed) {
  if (!inflight_.empty())
    throw std::logic_error("reserve_units: units in flight");
  pinned_stage_ = pinned;
  const bool dev_feat = geo_.n_features > 0 && geo_.gpu_features != 0;
  const size_t fv =
      (geo_.n_features > 0 && !dev_feat) ? max_orfs * geo_.n_features : 0;
  const size_t in_bytes = unit_stage_bytes(max_tokens, max_orfs, true, fv);
  for (UnitSlot &sl : slots_) {
    if (pinned)
      sl.h_in.grow(in_bytes, growth::exact);
    sl.h_scores.grow(max_orfs, growth::exact);
  }
  if (max_orfs == 0 || max_tokens == 0)
    return;
  // Device buffers for the largest unit (enqueue_impl grows the same ones,
  // to the same sizes, on demand).
  grow_tokens(max_tokens);
  grow_ncand(max_orfs);
  if (dev_feat)
    grow_gc_scratch(gc_prefix_scratch_bytes(static_cast<int>(max_tokens)));
  grow_scores_all(max_orfs);
  if (packed)
    grow_orf_bounds(max_orfs);
  grow_map(std::min<size_t>(max_tokens, (size_t)segment_max_pos()));
}

void SinglePassScorer::Impl::grow_map(size_t map_len) {
  const int C = geo_.tower_dim, halo = geo_.halo;
  if (map_len * C <= d_map_cap_)
    return;
  clear_pre_encode(); // its map is about to go
  const bool use_up = geo_.use_up != 0;
  const bool use_dn = geo_.use_downstream != 0;
  sync_inflight();
  // capacity 0 until every buffer below is allocated: a failed (throwing)
  // allocation must not leave a stale capacity next to a null pointer (the
  // next --serve job / Python call would write through it)
  d_map_cap_ = 0;
  d_map_up_base_.reset();
  d_map_up_ = nullptr;
  d_map_down_.reset();
  if (use_up) {
    // direct_map_: halo-row pads on both sides absorb the edge tiles' halo
    // outputs (the encoder writes its whole window into the map).
    const size_t pad = direct_map_ ? (size_t)halo : 0;
    const size_t es = geo_.fp16_map ? sizeof(__half) : sizeof(float);
    d_map_up_base_.allocate((map_len + 2 * pad) * C * es);
    d_map_up_ = d_map_up_base_.data() + pad * C * es;
  }
  if (use_dn)
    d_map_down_.allocate(map_len * C);
  // Grow the amortized-pool A scratch (A[q,h], q over the map)
  // alongside the map.
  if (geo_.amortized_pool && use_up)
    d_A_scratch_.allocate(map_len * geo_.pool_heads);
  d_map_cap_ = map_len * C;
}

void SinglePassScorer::Impl::grow_tokens(size_t L) {
  if (L <= d_tokens_cap_)
    return;
  clear_pre_encode(); // its tokens are about to go
  sync_inflight();
  d_tokens_cap_ = 0; // set again once every allocation below succeeded
  d_tokens_.reset();
  d_tokens_i8_.reset();
  d_tokens_i32_.reset();
  if (fe_on_) {
    // the fused encoder reads the int8 tokens: no wide copy
  } else if (enc_in_i32_)
    d_tokens_i32_.allocate(L);
  else
    d_tokens_.allocate(L);
  d_tokens_i8_.allocate(L);
  d_tokens_cap_ = L;
}

void SinglePassScorer::Impl::grow_ncand(size_t n) {
  if (n <= d_ncand_cap_)
    return;
  sync_inflight();
  d_ncand_cap_ = 0;
  d_starts_.reset();
  d_stops_.reset();
  d_order_.reset();
  d_fv_full_.reset();
  d_starts_.allocate(n);
  d_stops_.allocate(n);
  d_order_.allocate(n);
  if (geo_.n_features > 0)
    d_fv_full_.allocate(n * geo_.n_features);
  d_ncand_cap_ = n;
}

void SinglePassScorer::Impl::grow_gc_scratch(size_t bytes) {
  if (bytes <= d_gc_scratch_.capacity())
    return;
  sync_inflight();
  d_gc_scratch_.grow(bytes, growth::exact);
}

void SinglePassScorer::Impl::grow_scores_all(size_t n) {
  if (n <= d_scores_all_.capacity())
    return;
  sync_inflight();
  d_scores_all_.grow(n, growth::exact);
}

void SinglePassScorer::Impl::grow_orf_bounds(size_t n) {
  if (n <= min_capacity(d_orf_clo_, d_orf_chi_))
    return;
  sync_inflight();
  d_orf_clo_.reset();
  d_orf_chi_.reset();
  d_orf_clo_.allocate(n);
  d_orf_chi_.allocate(n);
}

long SinglePassScorer::Impl::segment_max_pos() const {
  // Default segmentation: map_budget_bytes_ over a nominal 2 fp32
  // maps/position, so the per-pipeline map stays ~256 MB and several
  // pipelines fit in VRAM. DGF_SP_MAP_BUDGET_MB sets a
  // real-byte budget instead (bigger segments).
  const int C = geo_.tower_dim;
  const bool use_up = geo_.use_up != 0;
  const bool use_dn = geo_.use_downstream != 0;
  const int up = use_up ? geo_.upstream_bp : 0;
  const int dn = use_dn ? geo_.downstream_bp : 0;
  // the real bytes per map position (fp16/fp32 up map, fp32 down map,
  // amortized-pool A row), used only with DGF_SP_MAP_BUDGET_MB
  size_t bytes_per_pos = 0;
  if (use_up)
    bytes_per_pos +=
        (size_t)C * (geo_.fp16_map ? sizeof(__half) : sizeof(float));
  if (use_dn)
    bytes_per_pos += (size_t)C * sizeof(float);
  if (geo_.amortized_pool && use_up)
    bytes_per_pos += (size_t)geo_.pool_heads * sizeof(float);
  if (bytes_per_pos == 0)
    bytes_per_pos = 1;
  long max_pos = static_cast<long>(map_budget_bytes_ /
                                   (2ull * geo_.tower_dim * sizeof(float)));
  if (const int64_t mb = env_int64("DGF_SP_MAP_BUDGET_MB", -1, 0, 1 << 30);
      mb >= 0)
    max_pos = static_cast<long>(((size_t)mb << 20) / bytes_per_pos);
  if (max_pos < up + dn + 1)
    max_pos = up + dn + 1;
  return max_pos;
}

void SinglePassScorer::Impl::sync_inflight() {
  if (!inflight_.empty())
    CHECK_CUDA(cudaStreamSynchronize(stream_));
}

std::vector<float> SinglePassScorer::Impl::collect() {
  DGF_NVTX_RANGE("sp_collect");
  if (inflight_.empty())
    throw std::logic_error("SinglePassScorer::collect: nothing queued");
  UnitSlot &sl = slots_[inflight_.front()];
  // leave the queue only after a successful sync: on an error the unit stays
  // in flight, so the destructor / the next regrow still drains stream_
  if (sl.n > 0)
    CHECK_CUDA(cudaEventSynchronize(sl.done));
  inflight_.pop_front();
  std::vector<float> scores(sl.n, 0.0f);
  if (sl.n == 0)
    return scores;
  const std::vector<int> &order = *sl.order;
  for (int i = 0; i < sl.n; ++i)
    scores[order[i]] = sl.h_scores.data()[i];
  sl.order = nullptr;
  return scores;
}

void SinglePassScorer::Impl::drain_streams() noexcept {
  for (auto &ew : enc_workers_)
    if (ew.stream)
      cudaStreamSynchronize(ew.stream);
  if (stream_)
    cudaStreamSynchronize(stream_);
}

bool SinglePassScorer::Impl::pre_encode(const int8_t *tokens, int L,
                                        int min_start, int max_stop) {
  clear_pre_encode();
  if (!inflight_.empty() || !tokens || L <= 0 || min_start > max_stop)
    return false;
  const UnitGeo g = unit_geo();
  // one segment only (next_segment over all candidates gives this range)
  if (static_cast<long>(max_stop + g.dn) - (min_start - g.up) >
      segment_max_pos())
    return false;
  const int lo = std::max(0, min_start - g.up);
  const int hi = std::min(L, max_stop + g.dn);
  if (lo >= hi)
    return false;
  try {
    // the same uploads and encode as enqueue_unit's for this unit
    grow_tokens((size_t)L);
    CHECK_CUDA(cudaMemcpyAsync(d_tokens_i8_.data(), tokens,
                               (size_t)L * sizeof(signed char),
                               cudaMemcpyHostToDevice, stream_));
    if (fe_on_) {
      // (the fused encoder reads the int8 tokens)
    } else if (enc_in_i32_)
      expand_tokens_i8_to_i32(d_tokens_i8_.data(), d_tokens_i32_.data(), L,
                              stream_);
    else
      expand_tokens_i8_to_i64(d_tokens_i8_.data(), d_tokens_.data(), L,
                              stream_);
    const void *d_enc_tokens =
        enc_in_i32_ ? static_cast<const void *>(d_tokens_i32_.data())
                    : static_cast<const void *>(d_tokens_.data());
    encode_range(d_enc_tokens, L, lo, hi, nullptr);
  } catch (...) {
    drain_streams();
    throw;
  }
  pre_ = {tokens, L, lo, hi};
  return true;
}

void SinglePassScorer::Impl::clear_pre_encode() noexcept {
  if (pre_.L < 0)
    return;
  pre_ = {};
  // its work may still read the caller's buffers / write the map
  drain_streams();
}

void SinglePassScorer::Impl::discard_inflight() noexcept {
  clear_pre_encode();
  drain_streams();
  for (int id : inflight_)
    slots_[id].order = nullptr;
  inflight_.clear();
}

void SinglePassScorer::Impl::enqueue_impl(
    const std::vector<int8_t> &tokens, const std::vector<int32_t> &starts,
    const std::vector<int32_t> &stops, const std::vector<float> &fv,
    const std::vector<int> *presorted_order, const std::vector<int> *coffs,
    const std::vector<int32_t> *orf_clo, const std::vector<int32_t> *orf_chi) {
  if (inflight_.size() >= 2)
    throw std::logic_error("SinglePassScorer: two units already in flight");
  try {
    enqueue_unit(tokens, starts, stops, fv, presorted_order, coffs, orf_clo,
                 orf_chi);
  } catch (...) {
    drain_streams();
    throw;
  }
}

void SinglePassScorer::Impl::bind_fusion_inputs(int nb) {
  nvinfer1::IExecutionContext *ctx = fus_ctx_.get();
  const bool use_up = geo_.use_up != 0, use_dn = geo_.use_downstream != 0;
  const bool use_start = geo_.use_start != 0, use_end = geo_.use_end != 0;
  const bool use_feat = geo_.n_features > 0;
  // fused upstream pool: up_preproj replaces fu + m_up
  const bool fused = geo_.fused_up_pool != 0 && use_up;
  const int C = geo_.tower_dim, up = geo_.upstream_bp, dn = geo_.downstream_bp,
            nf = geo_.n_features;
  if (nb != fus_shape_nb_) {
    fus_shape_nb_ = -1; // stays unset if a call below throws
    if (fused)
      set_shape(ctx, "up_preproj", {nb, geo_.pool_heads * C}, "fusion");
    else if (use_up) {
      set_shape(ctx, "fu", {nb, up, C}, "fusion");
      set_shape(ctx, "m_up", {nb, up}, "fusion");
    }
    if (use_start)
      set_shape(ctx, "x_start", {nb, geo_.orf_head_bp}, "fusion");
    if (use_end)
      set_shape(ctx, "x_end", {nb, geo_.orf_tail_bp}, "fusion");
    if (use_feat)
      set_shape(ctx, "fv", {nb, nf}, "fusion");
    if (use_dn) {
      set_shape(ctx, "fd", {nb, dn, C}, "fusion");
      set_shape(ctx, "m_down", {nb, dn}, "fusion");
    }
    fus_shape_nb_ = nb;
  }
  if (fused)
    set_input_addr(ctx, "up_preproj", d_up_preproj_.data());
  else if (use_up) {
    set_input_addr(ctx, "fu", d_fu_.data());
    set_input_addr(ctx, "m_up", d_mu_.data());
  }
  if (use_start)
    set_input_addr(ctx, "x_start", d_xs_.data());
  if (use_end)
    set_input_addr(ctx, "x_end", d_xe_.data());
  if (use_feat)
    set_input_addr(ctx, "fv", d_fv_.data());
  if (use_dn) {
    set_input_addr(ctx, "fd", d_fd_.data());
    set_input_addr(ctx, "m_down", d_md_.data());
  }
  set_addr(ctx, "logits", d_logits_.data());
}

SinglePassScorer::Impl::UnitGeo SinglePassScorer::Impl::unit_geo() const {
  UnitGeo g;
  g.use_up = geo_.use_up != 0; // each tower is independently optional
  g.use_dn = geo_.use_downstream != 0;
  const bool use_start = geo_.use_start != 0;
  const bool use_end = geo_.use_end != 0;
  const bool use_feat =
      geo_.n_features > 0; // fv input present iff features exist
  // Device-side fv: compute the codon-GC features on the GPU. When on, the
  // host `fv` argument is unused (may be empty) and d_fv_full_.data() is filled
  // by codon_gc_features_prefix().
  g.dev_feat = use_feat && geo_.gpu_features != 0;
  g.fused =
      geo_.fused_up_pool != 0 && g.use_up; // fused upstream gather+attn-pool
  g.C = geo_.tower_dim;
  g.dn = geo_.downstream_bp;
  // up/head/tail collapse to 0 when their tower is absent, so the window-build
  // loops below become no-ops and the fusion engine binds only the inputs the
  // active towers produce.
  g.up = g.use_up ? geo_.upstream_bp : 0;
  g.head = use_start ? geo_.orf_head_bp : 0;
  g.tail = use_end ? geo_.orf_tail_bp : 0;
  g.nf = geo_.n_features;
  return g;
}

// Pinned staging of this unit's uploads (the slot's previous unit has been
// collected, so its staging is free): the H2D copies are then truly async
// and never wait for the previous unit's kernels on the host. Without it
// (reserve_units(..., pinned = false): batches of 1-2 units, e.g. a whole
// genome, where there is little to overlap and the pinning costs more) the
// copies read the caller's vectors (pageable: staged by the driver before
// cudaMemcpyAsync returns).
SinglePassScorer::Impl::UnitSrc SinglePassScorer::Impl::stage_inputs(
    UnitSlot &slot, const UnitGeo &g, const std::vector<int8_t> &tokens,
    const std::vector<int32_t> &starts, const std::vector<int32_t> &stops,
    const std::vector<float> &fv, const std::vector<int> &order,
    const std::vector<int> *coffs, const std::vector<int32_t> *orf_clo,
    const std::vector<int32_t> *orf_chi) {
  const int L = static_cast<int>(tokens.size());
  const int n = static_cast<int>(starts.size());
  const int nf = g.nf;
  auto al = [](size_t b) { return (b + 255) & ~size_t(255); };
  const bool up_fv = nf > 0 && !g.dev_feat;
  const size_t o_tok = 0, o_st = al(L), o_sp = o_st + al((size_t)n * 4),
               o_or = o_sp + al((size_t)n * 4), o_lo = o_or + al((size_t)n * 4),
               o_hi = o_lo + (coffs ? al((size_t)n * 4) : 0),
               o_fv = o_hi + (coffs ? al((size_t)n * 4) : 0),
               in_bytes = o_fv + (up_fv ? (size_t)n * nf * sizeof(float) : 0);
  UnitSrc src{tokens.data(),
              starts.data(),
              stops.data(),
              order.data(),
              fv.data(),
              coffs ? orf_clo->data() : nullptr,
              coffs ? orf_chi->data() : nullptr};
  if (pinned_stage_) {
    slot.h_in.grow(in_bytes, growth::by_half);
    auto stage = [&](const void *&from, size_t off, size_t bytes) {
      std::memcpy(slot.h_in.data() + off, from, bytes);
      from = slot.h_in.data() + off;
    };
    stage(src.tok, o_tok, (size_t)L);
    stage(src.st, o_st, (size_t)n * 4);
    stage(src.sp, o_sp, (size_t)n * 4);
    stage(src.ord, o_or, (size_t)n * 4);
    if (up_fv)
      stage(src.fv, o_fv, (size_t)n * nf * sizeof(float));
    if (coffs) {
      stage(src.lo, o_lo, (size_t)n * 4);
      stage(src.hi, o_hi, (size_t)n * 4);
    }
  }
  return src;
}

const void *SinglePassScorer::Impl::upload_unit(UnitSlot &slot,
                                                const UnitGeo &g,
                                                const UnitSrc &src, int L,
                                                int n, bool packed,
                                                bool tokens_on_device) {
  const int nf = g.nf;
  const bool dev_feat = g.dev_feat;
  // Upload contig tokens once (already there after a matching pre_encode).
  if (!tokens_on_device) {
    grow_tokens((size_t)L);
    if (cur_dtok_) {
      // built on the GPU from the 2-bit sequence (DeviceTokens): only the
      // contig table goes up (pageable: staged before the call returns)
      const DeviceTokens &dt = *cur_dtok_;
      const size_t G = dt.base.size();
      h_dtok_tab_.resize(3 * G);
      int64_t start = 0;
      for (size_t k = 0; k < G; ++k) {
        h_dtok_tab_[k] = dt.base[k];
        h_dtok_tab_[G + k] = start;
        h_dtok_tab_[2 * G + k] =
            static_cast<int64_t>(dt.len[k]) * 2 + (dt.fwd[k] ? 1 : 0);
        start += dt.len[k];
      }
      if (h_dtok_tab_.size() > d_dtok_tab_.capacity()) {
        sync_inflight();
        d_dtok_tab_.grow(h_dtok_tab_.size(), growth::exact);
      }
      CHECK_CUDA(cudaMemcpyAsync(d_dtok_tab_.data(), h_dtok_tab_.data(),
                                 h_dtok_tab_.size() * sizeof(int64_t),
                                 cudaMemcpyHostToDevice, stream_));
      build_unit_tokens(dt.seq2bit, dt.n_mask, d_dtok_tab_.data(),
                        static_cast<int>(G), L, d_tokens_i8_.data(), stream_);
    } else {
      // Upload 1 byte/base; widened below to the encoder engine's x_tokens
      // dtype (int32 or int64), or read as int8 by the fused encoder.
      CHECK_CUDA(cudaMemcpyAsync(d_tokens_i8_.data(), src.tok,
                                 (size_t)L * sizeof(signed char),
                                 cudaMemcpyHostToDevice, stream_));
    }
    if (fe_on_) {
      // (the fused encoder reads the int8 tokens)
    } else if (enc_in_i32_)
      expand_tokens_i8_to_i32(d_tokens_i8_.data(), d_tokens_i32_.data(), L,
                              stream_);
    else
      expand_tokens_i8_to_i64(d_tokens_i8_.data(), d_tokens_.data(), L,
                              stream_);
  }
  const void *d_enc_tokens =
      enc_in_i32_ ? static_cast<const void *>(d_tokens_i32_.data())
                  : static_cast<const void *>(d_tokens_.data());

  // Upload the sorted order + starts/stops/features once so the per-batch
  // window/token/feature inputs are built on the device (no host loop, no
  // per-batch H2D of xs/xe/fv/winlo).
  grow_ncand((size_t)n);
  CHECK_CUDA(cudaMemcpyAsync(d_starts_.data(), src.st, (size_t)n * sizeof(int),
                             cudaMemcpyHostToDevice, stream_));
  CHECK_CUDA(cudaMemcpyAsync(d_stops_.data(), src.sp, (size_t)n * sizeof(int),
                             cudaMemcpyHostToDevice, stream_));
  CHECK_CUDA(cudaMemcpyAsync(d_order_.data(), src.ord, (size_t)n * sizeof(int),
                             cudaMemcpyHostToDevice, stream_));
  if (nf > 0) {
    if (dev_feat) {
      // Full per-candidate fv on-device from the strand tokens (uploaded
      // above) + coords, O(1)/ORF from a per-residue GC prefix count. Same
      // stream, so it runs after the token / starts / stops copies.
      const size_t need = gc_prefix_scratch_bytes(L);
      grow_gc_scratch(need);
      codon_gc_features_prefix(d_starts_.data(), d_stops_.data(),
                               d_tokens_i8_.data(), n, nf, L, d_fv_full_.data(),
                               d_gc_scratch_.data(), need, stream_);
    } else
      CHECK_CUDA(cudaMemcpyAsync(d_fv_full_.data(), src.fv,
                                 (size_t)n * nf * sizeof(float),
                                 cudaMemcpyHostToDevice, stream_));
  }

  grow_scores_all((size_t)n);
  slot.h_scores.grow((size_t)n, growth::exact);

  if (packed) { // packed: per-ORF contig bounds + per-batch local scratch
    grow_orf_bounds((size_t)n);
    if (!d_vlo_ || !d_vhi_) {
      d_vlo_.reset();
      d_vhi_.reset();
      d_vlo_.allocate((size_t)geo_.fusion_batch);
      d_vhi_.allocate((size_t)geo_.fusion_batch);
    }
    CHECK_CUDA(cudaMemcpyAsync(d_orf_clo_.data(), src.lo,
                               (size_t)n * sizeof(int), cudaMemcpyHostToDevice,
                               stream_));
    CHECK_CUDA(cudaMemcpyAsync(d_orf_chi_.data(), src.hi,
                               (size_t)n * sizeof(int), cudaMemcpyHostToDevice,
                               stream_));
  }
  return d_enc_tokens;
}

int SinglePassScorer::Impl::next_segment(const std::vector<int32_t> &starts,
                                         const std::vector<int32_t> &stops,
                                         const std::vector<int> &order, int si,
                                         int n, int up, int dn, long max_pos,
                                         int L, int &map_lo, int &map_hi) {
  // Grow a start-sorted segment until its footprint would exceed the budget.
  int min_start = starts[order[si]];
  int max_stop = stops[order[si]];
  int sj = si + 1;
  for (; sj < n; ++sj) {
    int ns = std::min(min_start, starts[order[sj]]);
    int ne = std::max(max_stop, stops[order[sj]]);
    if (static_cast<long>(ne + dn) - (ns - up) > max_pos)
      break;
    min_start = ns;
    max_stop = ne;
  }
  map_lo = std::max(0, min_start - up);
  map_hi = std::min(L, max_stop + dn);
  return sj;
}

void SinglePassScorer::Impl::score_fusion_batch(const UnitGeo &g, int base,
                                                int nb, int map_lo, int map_len,
                                                int L, bool packed) {
  const int C = g.C, dn = g.dn, up = g.up, head = g.head, tail = g.tail,
            nf = g.nf;
  // Build this batch's window offsets / token windows / gathered features
  // on the device in one kernel (exact, no host loop + no H2D of
  // xs/xe/fv/winlo).
  build_batch_inputs_i8(
      d_starts_.data(), d_stops_.data(), d_order_.data(), d_tokens_i8_.data(),
      d_fv_full_.data(), base, nb, map_lo, up, head, tail, nf, L,
      d_winlo_.data(), d_winlo_dn_.data(), d_xs_.data(), d_xe_.data(),
      d_fv_.data(), stream_, packed ? d_orf_clo_.data() : nullptr,
      packed ? d_orf_chi_.data() : nullptr, d_vlo_.data(), d_vhi_.data());

  if (g.use_up) {
    if (g.fused) {
      // Fused gather + pos + attention + softmax + weighted sum over
      // the fp16 map -> up_preproj (pool_heads validated at init).
      if (!pool_amortized_reg(static_cast<const __half *>(d_map_up_), map_len,
                              C, up, geo_.pool_heads, d_winlo_.data(), nb,
                              d_A_scratch_.data(), d_pos_enc_.data(),
                              d_Bpos_.data(),
                              static_cast<__half *>(d_up_preproj_.data()),
                              stream_, packed ? d_vlo_.data() : nullptr,
                              packed ? d_vhi_.data() : nullptr))
        throw std::runtime_error("fused pool: unsupported pool_heads " +
                                 std::to_string(geo_.pool_heads));
    } else {
      // Non-fused up path: fp16_map requires fused, so the map is fp32
      // here.
      slice_pad_gather(static_cast<const float *>(d_map_up_), map_len, C,
                       d_winlo_.data(), nb, up, d_fu_.data(), d_mu_.data(),
                       fu_fp16_, stream_);
    }
  }
  if (g.use_dn)
    slice_pad_gather(d_map_down_.data(), map_len, C, d_winlo_dn_.data(), nb, dn,
                     d_fd_.data(), d_md_.data(), fu_fp16_, stream_);

  if (fh_on_) { // fused fusion network: kernels instead of the engine
    const auto *up16 = static_cast<const __half *>(d_up_preproj_.data());
    const bool ok =
        fh_wide_
            ? fusedheadw::launch(C, geo_.pool_heads, head, up16, d_xs_.data(),
                                 d_fv_.data(), nb, d_fh_w_.data(),
                                 d_fh_w16_.data(), d_fh_sp_.data(),
                                 d_fh_z_.data(), d_logits_.data(), stream_)
            : fusedhead::launch(C, geo_.pool_heads, head, up16, d_xs_.data(),
                                d_fv_.data(), nb, d_fh_w_.data(),
                                d_logits_.data(), stream_);
    if (!ok)
      throw std::runtime_error("fused head: unsupported geometry");
    CHECK_CUDA(cudaGetLastError());
  } else {
    bind_fusion_inputs(nb);
    enqueue_or_throw(fus_ctx_.get(), stream_, "fusion");
  }
  // scores stay on the device at their sorted slot; no
  // per-batch D2H + host sync (the GPU keeps a full queue across batches).
  logits_to_scores(d_logits_.data(), d_scores_all_.data() + base, nb, stream_);
}

void SinglePassScorer::Impl::finish_unit(UnitSlot &slot, int slot_id, int n) {
  // One D2H of all n sorted scores (pinned); collect() waits for it and
  // scatters to input order.
  CHECK_CUDA(cudaMemcpyAsync(slot.h_scores.data(), d_scores_all_.data(),
                             (size_t)n * sizeof(float), cudaMemcpyDeviceToHost,
                             stream_));
  CHECK_CUDA(cudaEventRecord(slot.done, stream_));
  inflight_.push_back(slot_id);
  next_slot_ ^= 1;
}

void SinglePassScorer::Impl::enqueue_unit(
    const std::vector<int8_t> &tokens, const std::vector<int32_t> &starts,
    const std::vector<int32_t> &stops, const std::vector<float> &fv,
    const std::vector<int> *presorted_order, const std::vector<int> *coffs,
    const std::vector<int32_t> *orf_clo, const std::vector<int32_t> *orf_chi) {
  DGF_NVTX_RANGE("sp_enqueue");
  const DeviceTokens *dtok = cur_dtok_;
  int64_t L64 = static_cast<int64_t>(tokens.size());
  if (dtok) {
    L64 = 0;
    for (int32_t l : dtok->len) {
      if (l < 0)
        throw std::invalid_argument("enqueue: negative device_tokens length");
      L64 += l;
    }
  }
  if (L64 > INT32_MAX)
    throw std::invalid_argument("enqueue: unit longer than 2^31 bases");
  const int L = static_cast<int>(L64);
  const int n = static_cast<int>(starts.size());
  const UnitGeo g = unit_geo();
  const int nf = g.nf;
  if (static_cast<int>(stops.size()) != n ||
      (n > 0 && !g.dev_feat && static_cast<int>(fv.size()) != n * nf))
    throw std::runtime_error("score_contig: starts/stops/fv size mismatch");
  // a pre_encode() of this very unit: its token upload and (when the
  // segment matches) its encode are already queued
  const PreEncoded pre = pre_;
  pre_ = {};
  const bool pre_tok = pre.L >= 0 && coffs == nullptr && !dtok &&
                       pre.tok == tokens.data() && pre.L == L;
  if (pre.L >= 0 && !pre_tok)
    drain_streams(); // not this unit: its work read the caller's buffer
  if (pre.L >= 0 && DGF_ENV_ON_CACHED("DGF_STAGE_PROFILE"))
    std::cerr << "[stage] sp_pre_encode " << (pre_tok ? "tokens" : "miss")
              << " [" << pre.lo << ", " << pre.hi << ")\n";
  const int slot_id = next_slot_;
  UnitSlot &slot = slots_[slot_id];
  slot.n = n;
  slot.order = nullptr;
  if (n == 0) {
    inflight_.push_back(slot_id);
    next_slot_ ^= 1;
    return;
  }
  if (!slot.done)
    slot.done.create(cudaEventDisableTiming);

  // the caller may sort on its prefetch thread (sorting here is a serial
  // host stall with the GPU idle).
  if (presorted_order) {
    slot.order = presorted_order;
  } else {
    slot.order_store = sort_by_start(starts);
    slot.order = &slot.order_store;
  }
  const std::vector<int> &order = *slot.order;

  const UnitSrc src = stage_inputs(slot, g, tokens, starts, stops, fv, order,
                                   coffs, orf_clo, orf_chi);
  const bool packed = coffs != nullptr;
  const void *d_enc_tokens = upload_unit(slot, g, src, L, n, packed, pre_tok);

  // Bound the per-segment feature map to map_budget_bytes_ so arbitrarily long
  // contigs are handled: process ORFs in start-sorted segments whose positional
  // footprint (max_stop+dn) - (min_start-up) fits the budget. Each segment
  // encodes only its sub-range of the non-coding maps. A single ORF longer than
  // the budget gets its own segment (its map is just that ORF's span).
  const long max_pos = segment_max_pos();

  const int B = geo_.fusion_batch;

  // Opt-in profiling (DGF_SP_PROFILE=1): split wall time into encode vs fusion
  // via stream syncs. Off by default, so the production path runs without added
  // syncs.
  const bool prof = DGF_ENV_ON_CACHED("DGF_SP_PROFILE");
  double enc_ms = 0.0, fus_ms = 0.0;

  int si = 0;
  while (si < n) {
    int map_lo = 0, map_hi = 0;
    const int sj = next_segment(starts, stops, order, si, n, g.up, g.dn,
                                max_pos, L, map_lo, map_hi);
    double t_enc0 = prof ? now_ms() : 0.0;
    // (the first segment's encode was queued by a matching pre_encode)
    if (!(pre_tok && si == 0 && map_lo == pre.lo && map_hi == pre.hi)) {
      // the rows the pool reads: [s - up, s) of each candidate, within its
      // contig (vlo / vhi of build_batch_inputs_i8) and the map -- merged; the
      // projection skips the others (never read)
      proj_sel_ = direct_map_ && g.fused && g.up > 0;
      if (proj_sel_) {
        const int map_len_s = map_hi - map_lo;
        proj_iv_lo_.clear();
        proj_iv_pre_.assign(1, 0);
        int cur_a = 0, cur_b = -1;
        auto flush = [&] {
          if (cur_b > cur_a) {
            proj_iv_lo_.push_back(cur_a);
            proj_iv_pre_.push_back(proj_iv_pre_.back() + (cur_b - cur_a));
          }
        };
        for (int i = si; i < sj; ++i) {
          const int oi = order[i];
          const int st = starts[oi];
          int a = st - g.up - map_lo, b = st - map_lo;
          a = std::max(a, coffs ? std::max(0, (*orf_clo)[oi] - map_lo) : 0);
          b = std::min(b, coffs ? std::min(map_len_s, (*orf_chi)[oi] - map_lo)
                                : map_len_s);
          if (a >= b)
            continue;
          if (cur_b >= cur_a && a <= cur_b) {
            cur_b = std::max(cur_b, b);
          } else {
            flush();
            cur_a = a;
            cur_b = b;
          }
        }
        flush();
      }
      // proj_sel_ is reset on every exit (an exception in encode_range must
      // not leave this unit's intervals for the next encode)
      struct ProjSelReset {
        bool &f;
        ~ProjSelReset() { f = false; }
      } proj_reset{proj_sel_};
      encode_range(d_enc_tokens, L, map_lo, map_hi, coffs);
    } else if (DGF_ENV_ON_CACHED("DGF_STAGE_PROFILE"))
      std::cerr << "[stage] sp_pre_encode hit\n";
    if (prof) {
      cudaStreamSynchronize(stream_);
      enc_ms += now_ms() - t_enc0;
    }
    double t_fus0 = prof ? now_ms() : 0.0;
    int map_len = map_hi - map_lo;

    for (int base = si; base < sj; base += B) {
      int nb = std::min(B, sj - base);
      score_fusion_batch(g, base, nb, map_lo, map_len, L, packed);
    }
    if (prof) {
      cudaStreamSynchronize(stream_);
      fus_ms += now_ms() - t_fus0;
    }
    si = sj;
  }

  finish_unit(slot, slot_id, n);
  if (prof)
    std::cerr << "[sp-profile] encode=" << enc_ms
              << " ms  fusion(+gather+H2D)=" << fus_ms << " ms  (n=" << n
              << " ORFs)\n";
}

} // namespace dgf
