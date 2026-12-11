// SinglePassScorer: the non-coding encoder -- the per-window encoder worker
// contexts, the segment-masked encoder for small contig windows and
// encode_range (the encoder pass over a token segment + the fused pool
// projection). The scorer itself: single_pass.cpp.
#include "dgf/env.hpp"
#include "dgf/startup_trace.hpp"
#include "fused_encoder.hpp"
#include "single_pass_internal.hpp"
#include "single_pass_kernels.hpp"

#include "dgf/trt_loader.hpp"
#include <NvInfer.h>
#include <cuda_runtime.h>

#include <algorithm>
#ifdef DGF_WITH_OPENMP
#include <parallel/algorithm>
#endif
#include <array>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "dgf/cuda_utils.hpp"
#include "log.hpp"
#include "profiling.hpp"
#include "trt_util.hpp"

namespace dgf {

namespace {
// Fewest small pieces in a unit that switch it to the segment-masked encoder.
constexpr long kMaskedMinPieces = 8;

// Device address of token position p in the encoder's x_tokens array (int32
// or int64 tokens).
const void *token_at(const void *d_tokens, bool i32, int p) {
  return i32 ? static_cast<const void *>(
                   static_cast<const int32_t *>(d_tokens) + p)
             : static_cast<const void *>(
                   static_cast<const int64_t *>(d_tokens) + p);
}

// Encoder worker window cap (bp): windows up to this run on the user-managed
// worker contexts; DGF_SP_ENC_WORKER_BP overrides, clamped to the profile max.
int enc_worker_window_cap(const nvinfer1::ICudaEngine *eng, int halo) {
  int cap = static_cast<int>(
      env_int64("DGF_SP_ENC_WORKER_BP", 65536 + 2 * halo, 0, INT32_MAX));
  const auto dmax =
      eng->getProfileShape("x_tokens", 0, nvinfer1::OptProfileSelector::kMAX);
  if (dmax.nbDims >= 2 && dmax.d[1] > 0)
    cap = static_cast<int>(std::min<int64_t>(cap, dmax.d[1]));
  return std::max(1, cap);
}

// An explicit request (PipelineConfig::sp_encoder_streams /
// set_encoder_streams > 0) wins; DGF_SP_ENC_STREAMS only replaces the auto
// default (4).
int enc_worker_count(int req) {
  if (req > 0)
    return req;
  return static_cast<int>(env_int64("DGF_SP_ENC_STREAMS", 4, 0, 1024));
}
} // namespace

int64_t SinglePassScorer::Impl::encoder_worker_bytes_estimate() const {
  if (enc_workers_init_)
    return encoder_worker_bytes();
  const int nw = enc_worker_count(enc_streams_req_);
  if (nw <= 1 || !enc_workers_ok() || !enc_engine_)
    return 0;
  // activation memory is linear in the window length.
  const auto dmax = enc_engine_->getProfileShape(
      "x_tokens", 0, nvinfer1::OptProfileSelector::kMAX);
  const double pmax = dmax.nbDims >= 2 && dmax.d[1] > 0 ? dmax.d[1] : 1.0;
  const double frac =
      std::min(1.0, enc_worker_window_cap(enc_engine_.get(), geo_.halo) / pmax);
  const int64_t out_bytes =
      direct_map_
          ? 0
          : (int64_t)enc_worker_window_cap(enc_engine_.get(), geo_.halo) *
                geo_.tower_dim * (int64_t)sizeof(__half);
  return static_cast<int64_t>((nw - 1) * frac *
                              enc_engine_->getDeviceMemorySizeV2()) +
         (int64_t)(nw - 1) * ((2 << 20) + out_bytes);
}

void SinglePassScorer::Impl::init_enc_workers() {
  enc_workers_init_ = true;
  const int nw = enc_worker_count(enc_streams_req_);
  // any single-tile window takes the parallel path
  enc_small_max_ =
      static_cast<int>(env_int64("DGF_SP_ENC_SMALL", geo_.tile, 0, INT32_MAX));
  if (nw <= 1 || !enc_workers_ok() || enc_small_max_ <= 0)
    return;
  // Worker contexts own user-managed activation memory sized for a window of
  // enc_worker_max_ bp (see EncWorker in the header for the TRT 10.8 rule
  // that makes this safe: updateDeviceMemorySizeForShapes after every shape).
  enc_worker_max_ = enc_worker_window_cap(enc_engine_.get(), geo_.halo);
  for (int k = 0; k < nw - 1; ++k) {
    EncWorker w;
    w.ctx.reset(enc_engine_->createExecutionContext(
        nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED));
    if (!w.ctx) {
      cudaGetLastError();
      break;
    }
    if (!w.ctx->setInputShape("x_tokens",
                              nvinfer1::Dims2(1, enc_worker_max_))) {
      w.ctx.reset();
      break;
    }
    // a failure below ends the worker list here (the worker under
    // construction releases what it holds)
    const size_t need = w.ctx->updateDeviceMemorySizeForShapes();
    if (need > 0) {
      if (!w.mem.try_grow(need, growth::exact))
        break;
      w.mem_size = static_cast<int64_t>(need);
    }
    w.ctx->setDeviceMemoryV2(w.mem.data(), w.mem_size);
    if (!direct_map_) {
      const size_t ob = (size_t)enc_worker_max_ * geo_.tower_dim;
      if (!w.out.try_grow(ob, growth::exact))
        break;
      w.out_size = static_cast<int64_t>(ob * sizeof(__half));
    }
    if (!w.stream.try_create(cudaStreamNonBlocking) ||
        !w.done.try_create(cudaEventDisableTiming))
      break;
    enc_workers_.push_back(std::move(w));
  }
  if (!enc_workers_.empty())
    enc_start_ev_.create(cudaEventDisableTiming);
  if (DGF_ENV_ON_CACHED("DGF_SP_PROFILE"))
    std::cerr << "[sp-profile] encoder worker contexts " << enc_workers_.size()
              << " (parallel window <= " << enc_small_max_
              << ", worker window <= " << enc_worker_max_ << ", "
              << (enc_workers_.empty() ? 0 : (enc_workers_[0].mem_size >> 20))
              << " MB each, static "
              << (enc_engine_->getDeviceMemorySizeV2() >> 20) << " MB)\n";
}

bool SinglePassScorer::Impl::init_masked_encoder(const std::string &engine_path,
                                                 int sentinel, int gap,
                                                 int max_window) {
  if (dgf::env_off("DGF_SP_MASKED"))
    return false;
  // Exactness needs the fp16 map (the masked engine writes the same HWC8 fp16
  // rows the plain engine writes) and int32 tokens: either the direct-write
  // map or, for narrower towers, the scratch path (rows copied + A projected
  // per window, == cast_project_f16).
  // (C % 4: a C = 4 tower's map rows are 8 B, the engines' linear layout;
  // ensure_masked_encoder checks both engines declare the same format.)
  const bool scratch_ok = fuse_cast_project_ && enc_out_fp16_ &&
                          geo_.tower_dim % 4 == 0 &&
                          (geo_.pool_heads == 4 || geo_.pool_heads == 8);
  // A sidecar key this engine cannot use: say so once per process (the
  // exporter writes the key only for geometries the C++ path supports, so this
  // means a hand-edited sidecar or an exporter / engine mismatch).
  auto ignored = [&](const char *why) {
    static std::once_flag once;
    std::call_once(once, [&] {
      detail::log_warn("sidecar encoder_masked (", engine_path,
                       ") ignored: ", why, "; using the per-window encoder");
    });
    return false;
  };
  if (!mk_path_.empty())
    return false;
  if (!(direct_map_ || scratch_ok) || !enc_in_i32_ || geo_.use_downstream)
    return ignored("needs an fp16 up-only map (C % 128 == 0, or C % 4 == 0 "
                   "with 4 or 8 pool heads) and int32 encoder tokens");
  max_window = static_cast<int>(
      env_int64("DGF_SP_MASKED_MAX", max_window, 0, INT32_MAX));
  if (max_window <= 0 || gap < 0)
    return ignored("max_window <= 0 or gap < 0");
  // The engine is loaded on first use (a packed unit with >= kMaskedMinPieces
  // small windows), so whole-genome runs pay nothing for it.
  mk_path_ = engine_path;
  mk_sentinel_ = sentinel;
  mk_gap_ = gap;
  mk_max_window_ = max_window;
  return true;
}

bool SinglePassScorer::Impl::init_fused_encoder(const std::string &path,
                                                int sentinel, int gap) {
  const int C = geo_.tower_dim;
  // The kernel's output rows go through the masked path's scratch-map unpack
  // (copy + A projection), as init_masked_encoder's scratch_ok; its conv
  // reach is 3 * 16 = 48 bp, so the gap must cover it.
  const bool scratch_ok = fuse_cast_project_ && enc_out_fp16_ && !direct_map_ &&
                          enc_in_i32_ && !geo_.use_downstream &&
                          (geo_.pool_heads == 4 || geo_.pool_heads == 8);
  if (dgf::env_off("DGF_SP_FUSED_ENC") || !scratch_ok ||
      !(C == 4 || C == 8 || C == 16) || gap < 48) {
    if (!dgf::env_off("DGF_SP_FUSED_ENC"))
      detail::log_warn("sidecar encoder_fused (", path,
                       ") ignored: needs a C = 4 / 8 / 16 up-only scratch map "
                       "and a gap >= 48; using the encoder engines");
    return false;
  }
  if (!fusedenc::device_fits(C, geo_.pool_heads)) {
    detail::log_warn("sidecar encoder_fused (", path,
                     ") ignored: the kernel's shared memory does not fit this "
                     "GPU; using the encoder engines");
    return false;
  }
  std::ifstream f(path, std::ios::binary);
  char magic[4] = {};
  int hdr[8] = {};
  f.read(magic, 4);
  f.read(reinterpret_cast<char *>(hdr), sizeof hdr);
  if (!f || std::memcmp(magic, "DGFE", 4) != 0 || hdr[0] != 1 || hdr[1] != C ||
      hdr[2] != 7 || hdr[3] != 3 || hdr[5] != 1 || hdr[6] != 4 || hdr[7] != 16)
    throw std::runtime_error("fused encoder weights: bad header or geometry: " +
                             path);
  std::vector<float> w(fusedenc::weight_count(C));
  f.read(reinterpret_cast<char *>(w.data()), w.size() * sizeof(float));
  if (!f)
    throw std::runtime_error("fused encoder weights truncated: " + path);
  d_fe_w_.allocate(w.size());
  CHECK_CUDA(cudaMemcpy(d_fe_w_.data(), w.data(), w.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
  if (mk_path_.empty())
    mk_path_ = path; // enables the masked path (no masked engine needed)
  mk_sentinel_ = sentinel;
  mk_gap_ = gap;
  fe_on_ = true;
  return true;
}

void SinglePassScorer::Impl::ensure_mk_capacity(int len) {
  if (len <= mk_max_len_ && d_mk_tokens_ && d_mk_out_)
    return;
  sync_inflight(); // the old buffers may still be read
  const int n = std::max(len, 1 << 20);
  mk_max_len_ = 0; // a failed allocation below leaves no stale capacity
  d_mk_tokens_.reset();
  d_mk_out_.reset();
  d_mk_tokens_.allocate((size_t)n);
  d_mk_out_.allocate((size_t)n * geo_.tower_dim);
  mk_max_len_ = n;
}

void SinglePassScorer::Impl::ensure_masked_encoder() {
  if (fe_on_) // launch_packed: no engine, no batch buffers
    return;
  if (mk_ctx_)
    return;
  mk_engine_.reset(); // a previous attempt that failed part-way
  mk_engine_.reset(deserialize(runtime_.get(), mk_path_));
  if (mk_engine_->getTensorDataType("x_tokens") != nvinfer1::DataType::kINT32 ||
      mk_engine_->getTensorDataType("feat_up") != nvinfer1::DataType::kHALF ||
      mk_engine_->getTensorFormat("feat_up") !=
          enc_engine_->getTensorFormat("feat_up"))
    throw std::runtime_error("masked encoder I/O differs from the encoder's: " +
                             mk_path_);
  const nvinfer1::Dims mx = mk_engine_->getProfileShape(
      "x_tokens", 0, nvinfer1::OptProfileSelector::kMAX);
  mk_max_len_ = mx.nbDims == 2 ? static_cast<int>(mx.d[1]) : 0;
  if (mk_max_len_ < 2 * mk_gap_ + 1)
    throw std::runtime_error("masked encoder: bad engine " + mk_path_);
  // Buffers before the context: mk_ctx_ marks the encoder ready, so a failed
  // allocation must leave it null (a retry then starts over).
  d_mk_tokens_.reset();
  d_mk_out_.reset();
  d_mk_tokens_.allocate((size_t)mk_max_len_);
  d_mk_out_.allocate((size_t)mk_max_len_ * geo_.tower_dim);
  mk_ctx_.reset(mk_engine_->createExecutionContext());
  if (!mk_ctx_)
    throw std::runtime_error("masked encoder: bad engine " + mk_path_);
  mk_max_window_ = std::min(mk_max_window_, mk_max_len_ - 2 * mk_gap_);
  if (DGF_ENV_ON_CACHED("DGF_SP_PROFILE"))
    std::cerr << "[sp-profile] masked encoder on (windows <= " << mk_max_window_
              << " bp, batch <= " << mk_max_len_ << " bp, gap " << mk_gap_
              << ", " << (mk_engine_->getDeviceMemorySizeV2() >> 20)
              << " MB)\n";
}

void SinglePassScorer::Impl::encode_masked(
    const void *d_tokens, int lo, const std::vector<std::array<int, 4>> &pcs) {
  const int C = geo_.tower_dim, halo = geo_.halo, G = mk_gap_;
  // Greedy batches in piece order: [G][w0][G][w1]...[G] <= mk_max_len_.
  // Tables for all batches, uploaded once: per window src (= window lo in the
  // token array), dst (offset in its batch buffer), len, row0 (= map row).
  const size_t nw = pcs.size();
  // + scratch path: each window's valid rows [sub_lo, sub_hi) (dst2, len2,
  // row2), the rows the per-window enqueue + cast_project_f16 write.
  const bool scratch = !direct_map_;
  std::vector<int> tab((scratch ? 7 : 4) * nw);
  int *src = tab.data(), *dst = src + nw, *len = dst + nw, *row0 = len + nw;
  int *dst2 = row0 + nw, *len2 = dst2 + nw, *row2 = len2 + nw;
  std::vector<std::array<int, 3>> batches; // {first window, n windows, total}
  // the fused kernel has no batch buffer: one batch (bounded only by int)
  const long long max_len = fe_on_ ? (1ll << 30) : mk_max_len_;
  int acc = G, first = 0;
  for (size_t k = 0; k < nw; ++k) {
    const auto &pc = pcs[k];
    const int wlo = std::max(pc[2], pc[0] - halo);
    const int whi = std::min(pc[3], pc[1] + halo);
    const int wl = whi - wlo;
    if (static_cast<long long>(acc) + wl + G > max_len &&
        k > static_cast<size_t>(first)) {
      batches.push_back({first, static_cast<int>(k) - first, acc});
      first = static_cast<int>(k);
      acc = G;
    }
    src[k] = wlo;
    dst[k] = acc;
    len[k] = wl;
    row0[k] = wlo - lo;
    if (scratch) {
      dst2[k] = acc + (pc[0] - wlo);
      len2[k] = pc[1] - pc[0];
      row2[k] = pc[0] - lo;
    }
    acc += wl + G;
  }
  batches.push_back({first, static_cast<int>(nw) - first, acc});
  mk_windows_ += static_cast<long long>(nw);
  mk_batches_ += static_cast<long long>(batches.size());
  if (tab.size() > d_mk_tab_.capacity()) {
    sync_inflight();
    d_mk_tab_.grow(tab.size(), growth::exact);
  }
  CHECK_CUDA(cudaMemcpyAsync(d_mk_tab_.data(), tab.data(),
                             tab.size() * sizeof(int), cudaMemcpyHostToDevice,
                             stream_));
  const int *t_src = d_mk_tab_.data(), *t_dst = t_src + nw, *t_len = t_dst + nw,
            *t_row0 = t_len + nw, *t_dst2 = t_row0 + nw, *t_len2 = t_dst2 + nw,
            *t_row2 = t_len2 + nw;
  __half *map16 = static_cast<__half *>(d_map_up_);
  for (const auto &b : batches) {
    const int k0 = b[0], nb = b[1], total = b[2];
    if (fe_on_) { // tokens (int8) -> map rows + A rows in one kernel
      fusedenc::Packed pk;
      pk.tok = d_tokens_i8_.data();
      pk.src = t_src + k0;
      pk.dst = t_dst + k0;
      pk.len = t_len + k0;
      pk.dst2 = t_dst2 + k0;
      pk.len2 = t_len2 + k0;
      pk.row2 = t_row2 + k0;
      pk.nwin = nb;
      if (h_W_attn_.size() > sizeof(pk.W_attn) / sizeof(float))
        throw std::runtime_error("fused encoder: unsupported tower geometry");
      std::copy(h_W_attn_.begin(), h_W_attn_.end(), pk.W_attn);
      pk.map = map16;
      pk.A = d_A_scratch_.data();
      if (!fusedenc::launch_packed(C, geo_.pool_heads, pk, total, mk_sentinel_,
                                   d_fe_w_.data(), stream_))
        throw std::runtime_error("fused encoder: unsupported tower geometry");
      CHECK_CUDA(cudaGetLastError());
      continue;
    }
    masked_pack_tokens(static_cast<const int32_t *>(d_tokens), t_src + k0,
                       t_dst + k0, t_len + k0, nb, total, mk_sentinel_,
                       d_mk_tokens_.data(), stream_);
    {
      set_shape(mk_ctx_.get(), "x_tokens", nvinfer1::Dims2(1, total),
                "masked encoder");
      set_input_addr(mk_ctx_.get(), "x_tokens", d_mk_tokens_.data());
      set_addr(mk_ctx_.get(), "feat_up", d_mk_out_.data());
      enqueue_or_throw(mk_ctx_.get(), stream_, "masked encoder");
    }
    if (!scratch)
      masked_unpack_rows(d_mk_out_.data(), t_dst + k0, t_len + k0, t_row0 + k0,
                         nb, total, C, map16, stream_);
    else if (!masked_unpack_project(d_mk_out_.data(), t_dst2 + k0, t_len2 + k0,
                                    t_row2 + k0, nb, total, C, geo_.pool_heads,
                                    d_W_attn_.data(), map16,
                                    d_A_scratch_.data(), stream_))
      throw std::runtime_error("masked encoder: unsupported tower geometry");
  }
}

namespace {

// Contig pieces of [lo, hi): one (the whole array) unless packed, where
// every tile is clipped to its own contig [ca, cb) - identical features to
// encoding that contig alone.
std::vector<std::array<int, 4>> make_pieces(int L, int lo, int hi,
                                            const std::vector<int> *coffs) {
  std::vector<std::array<int, 4>> pieces; // {sub_lo, sub_hi, ca, cb}
  if (!coffs) {
    pieces.push_back({lo, hi, 0, L});
  } else {
    for (size_t k = 0; k + 1 < coffs->size(); ++k) {
      const int ca = (*coffs)[k], cb = (*coffs)[k + 1];
      const int a = std::max(ca, lo), b = std::min(cb, hi);
      if (a < b)
        pieces.push_back({a, b, ca, cb});
    }
  }
  return pieces;
}

} // namespace

EncodePartition partition_by_cost(const std::vector<std::array<int, 4>> &small,
                                  size_t n_workers, int worker_max, int halo) {
  // Windows > worker_max do not fit a worker's user-managed memory:
  // they go to this thread (static context). This thread then takes
  // leading worker-sized pieces up to an equal share of the cost (fixed
  // per-enqueue cost + window length), and the workers split the rest into
  // contiguous, cost-balanced chunks. Placement does not change any
  // enqueue (same window, same map rows), only who issues it.
  const double kLaunchBp = 20000.0; // ~ one enqueue's host overhead in bp
  auto win_of = [&](const std::array<int, 4> &pc) {
    return std::min(pc[3], pc[1] + halo) - std::max(pc[2], pc[0] - halo);
  };
  EncodePartition part;
  std::vector<std::array<int, 4>> &mine = part.mine, &wsmall = part.wsmall;
  double total = 0, mine_cost = 0;
  for (const auto &pc : small) {
    const double c = kLaunchBp + (pc[1] - pc[0]);
    total += c;
    if (win_of(pc) > worker_max) {
      mine.push_back(pc);
      mine_cost += c;
    } else {
      wsmall.push_back(pc);
    }
  }
  const size_t nw = n_workers + 1; // + this thread
  size_t k0 = 0;
  for (; k0 < wsmall.size() && mine_cost < total / nw; ++k0) {
    mine.push_back(wsmall[k0]);
    mine_cost += kLaunchBp + (wsmall[k0][1] - wsmall[k0][0]);
  }
  const size_t nwk = n_workers;
  std::vector<size_t> &cut = part.cut;
  cut.assign(nwk + 1, wsmall.size());
  cut[0] = k0;
  {
    double rest = 0;
    for (size_t k = k0; k < wsmall.size(); ++k)
      rest += kLaunchBp + (wsmall[k][1] - wsmall[k][0]);
    double acc = 0;
    size_t c = 1;
    for (size_t k = k0; k < wsmall.size() && c < nwk; ++k) {
      acc += kLaunchBp + (wsmall[k][1] - wsmall[k][0]);
      while (c < nwk && acc >= rest * c / nwk)
        cut[c++] = k + 1;
    }
  }
  return part;
}

// Segment-masked encoder: the small single-tile pieces (window <=
// mk_max_window_) go into a few packed enqueues (exact; see
// init_masked_encoder); the rest stay in `pieces` for the paths below.
void SinglePassScorer::Impl::take_masked(
    const void *d_tokens, int lo, std::vector<std::array<int, 4>> &pieces) {
  const int halo = geo_.halo, step = geo_.step;
  if (fe_on_) { // the fused kernel takes any window, packed or not
    if (!pieces.empty()) {
      ensure_masked_encoder();
      encode_masked(d_tokens, lo, pieces);
      pieces.clear();
    }
    return;
  }
  auto is_mk = [&](const std::array<int, 4> &pc) {
    const int wlo = std::max(pc[2], pc[0] - halo);
    const int whi = std::min(pc[3], pc[1] + halo);
    return pc[1] - pc[0] <= step && whi - wlo <= mk_max_window_;
  };
  // The masked engine is deserialized lazily on first use (tens of ms), so a
  // unit with only a few small pieces (a genome's plasmids) stays on the
  // plain path; both paths give identical rows.
  if (std::count_if(pieces.begin(), pieces.end(), is_mk) >= kMaskedMinPieces) {
    ensure_masked_encoder(); // may lower mk_max_window_ to the profile
    std::vector<std::array<int, 4>> mk, rest;
    for (const auto &pc : pieces)
      (is_mk(pc) ? mk : rest).push_back(pc);
    if (mk.size() >= 2) {
      encode_masked(d_tokens, lo, mk);
      pieces.swap(rest);
    }
  }
}

// Parallel path: single-tile pieces whose window fits a worker context go
// to the workers (each enqueue is exactly the serial one: same window, same
// map rows; tiles of different contigs never share map rows, and a
// single-tile piece has no halo save/restore); the rest stay in `pieces`
// (serial). Returns the parallel set.
std::vector<std::array<int, 4>>
SinglePassScorer::Impl::take_parallel(std::vector<std::array<int, 4>> &pieces,
                                      bool packed) {
  const int halo = geo_.halo, step = geo_.step;
  // (workers are created on the first unit that can use them: a run whose
  // units never have >= 8 pieces -- whole genomes -- creates none)
  if (enc_workers_ok() && packed && pieces.size() >= 8 && !enc_workers_init_)
    init_enc_workers();
  std::vector<std::array<int, 4>> small;
  if (enc_workers_ok() && packed && !enc_workers_.empty() &&
      pieces.size() >= 8) {
    std::vector<std::array<int, 4>> rest;
    for (const auto &pc : pieces) {
      const int wlo = std::max(pc[2], pc[0] - halo);
      const int whi = std::min(pc[3], pc[1] + halo);
      if (pc[1] - pc[0] <= step && whi - wlo <= enc_small_max_)
        small.push_back(pc);
      else
        rest.push_back(pc);
    }
    pieces.swap(rest);
  }
  return small;
}

// Encode the parallel set: chunk 0 on this thread (main context, stream_),
// the cost-balanced rest on the encoder workers, joined into stream_.
void SinglePassScorer::Impl::run_parallel(
    const void *d_tokens, int lo,
    const std::vector<std::array<int, 4>> &small) {
  const int C = geo_.tower_dim, halo = geo_.halo;
  std::vector<std::thread> enc_threads;
  CHECK_CUDA(cudaEventRecord(enc_start_ev_, stream_));
  const EncodePartition part =
      partition_by_cost(small, enc_workers_.size(), enc_worker_max_, halo);
  const std::vector<std::array<int, 4>> &mine = part.mine,
                                        &wsmall = part.wsmall;
  const std::vector<size_t> &cut = part.cut;
  auto run_chunk = [&, d_tokens, lo,
                    C](nvinfer1::IExecutionContext *ctx, cudaStream_t s,
                       const std::vector<std::array<int, 4>> &list, size_t a,
                       size_t b, const EncWorker *ew) {
    __half *map16 = static_cast<__half *>(d_map_up_);
    for (size_t k = a; k < b; ++k) {
      const auto &pc = list[k];
      const int wlo = std::max(pc[2], pc[0] - halo);
      const int whi = std::min(pc[3], pc[1] + halo);
      set_shape(ctx, "x_tokens", nvinfer1::Dims2(1, whi - wlo), "encoder");
      if (ew) {
        // user-managed memory: re-partition for this shape (see header)
        const size_t need = ctx->updateDeviceMemorySizeForShapes();
        if (need == 0 || static_cast<int64_t>(need) > ew->mem_size)
          throw std::runtime_error(
              "encoder worker activation memory too small for window");
        ctx->setDeviceMemoryV2(ew->mem.data(), ew->mem_size);
      }
      set_input_addr(ctx, "x_tokens", token_at(d_tokens, enc_in_i32_, wlo));
      if (direct_map_) {
        set_addr(ctx, "feat_up", map16 + (ptrdiff_t)(wlo - lo) * C);
        enqueue_or_throw(ctx, s, "encoder");
        continue;
      }
      // scratch map: encode the window into this context's buffer, then
      // cast_project_f16 (cast + A projection) of its valid rows [pc0, pc1)
      // -- exactly the serial path's single-tile step (t = pc0)
      void *out = ew ? static_cast<void *>(ew->out.data())
                     : static_cast<void *>(d_enc_up_.data());
      set_addr(ctx, "feat_up", out);
      enqueue_or_throw(ctx, s, "encoder");
      cast_project_f16(
          static_cast<const __half *>(out) + (size_t)(pc[0] - wlo) * C, true,
          map16 + (size_t)(pc[0] - lo) * C, pc[1] - pc[0], C, geo_.pool_heads,
          d_W_attn_.data(),
          d_A_scratch_.data() + (size_t)(pc[0] - lo) * geo_.pool_heads, s);
    }
  };
  std::vector<std::exception_ptr> errs(enc_workers_.size());
  // The current device is per thread and a new thread starts on device 0:
  // the workers select this (the pipeline thread's) device first, since
  // their contexts, streams and events live there.
  int enc_dev = 0;
  CHECK_CUDA(cudaGetDevice(&enc_dev));
  // a failed std::thread joins the workers already running (std::terminate
  // otherwise), then throws: this unit is not encoded
  struct JoinAll {
    std::vector<std::thread> &v;
    ~JoinAll() {
      for (auto &t : v)
        if (t.joinable())
          t.join();
    }
  } join_workers{enc_threads};
  for (size_t w = 0; w < enc_workers_.size(); ++w) {
    const size_t a = cut[w], b = cut[w + 1];
    enc_threads.emplace_back([&, w, a, b, enc_dev]() {
      try {
        CHECK_CUDA(cudaSetDevice(enc_dev));
        EncWorker &ew = enc_workers_[w];
        CHECK_CUDA(cudaStreamWaitEvent(ew.stream, enc_start_ev_, 0));
        run_chunk(ew.ctx.get(), ew.stream, wsmall, a, b, &ew);
        CHECK_CUDA(cudaEventRecord(ew.done, ew.stream));
      } catch (...) {
        errs[w] = std::current_exception();
      }
    });
  }
  // chunk 0 on this thread with the main context (before the serial pieces)
  std::exception_ptr err0;
  try {
    run_chunk(enc_ctx_.get(), stream_, mine, 0, mine.size(), nullptr);
  } catch (...) {
    err0 = std::current_exception();
  }
  for (auto &t : enc_threads)
    t.join();
  enc_threads.clear();
  // (on an error, enqueue_impl drains stream_ and the workers' streams --
  // the other chunks' enqueues -- before the exception leaves the scorer)
  if (err0)
    std::rethrow_exception(err0);
  for (auto &e : errs)
    if (e)
      std::rethrow_exception(e);
  for (auto &ew : enc_workers_)
    CHECK_CUDA(cudaStreamWaitEvent(stream_, ew.done, 0));
}

// The serial tiles of the remaining pieces on this thread's context.
void SinglePassScorer::Impl::encode_tiles_serial(
    const void *d_tokens, int lo,
    const std::vector<std::array<int, 4>> &pieces) {
  const int C = geo_.tower_dim, halo = geo_.halo, step = geo_.step;
  const bool use_up = geo_.use_up != 0;
  const bool use_dn = geo_.use_downstream != 0;
  for (const auto &pc : pieces)
    for (int t = pc[0]; t < pc[1]; t += step) {
      const int sub_lo = pc[0], sub_hi = pc[1], ca = pc[2], cb = pc[3];
      int e_valid = std::min(t + step, sub_hi);
      int wlo = std::max(ca, t - halo);
      int whi = std::min(cb, e_valid + halo);
      int win_len = whi - wlo;
      int off = t - wlo; // valid-region offset inside the tile output
      int nvalid = e_valid - t;

      set_shape(enc_ctx_.get(), "x_tokens", nvinfer1::Dims2(1, win_len),
                "encoder");
      set_input_addr(enc_ctx_.get(), "x_tokens",
                     token_at(d_tokens, enc_in_i32_, wlo));
      if (direct_map_) {
        // Write the whole window [wlo, whi) into the map at local index wlo-lo.
        // Its left halo [wlo, t) overlaps the previous tile's valid rows (when
        // t > lo): save them, run, restore. Right-halo rows are rewritten by
        // the next tile or land in the pad.
        __half *map16 = static_cast<__half *>(d_map_up_);
        const int nsave = t > sub_lo ? off : 0;
        if (nsave > 0)
          CHECK_CUDA(cudaMemcpyAsync(d_halo_save_.data(),
                                     map16 + (size_t)(wlo - lo) * C,
                                     (size_t)nsave * C * sizeof(__half),
                                     cudaMemcpyDeviceToDevice, stream_));
        set_addr(enc_ctx_.get(), "feat_up", map16 + (ptrdiff_t)(wlo - lo) * C);
        enqueue_or_throw(enc_ctx_.get(), stream_, "encoder");
        if (nsave > 0)
          CHECK_CUDA(cudaMemcpyAsync(map16 + (size_t)(wlo - lo) * C,
                                     d_halo_save_.data(),
                                     (size_t)nsave * C * sizeof(__half),
                                     cudaMemcpyDeviceToDevice, stream_));
        continue;
      }
      if (use_up)
        set_addr(enc_ctx_.get(), "feat_up", d_enc_up_.data());
      if (use_dn)
        set_addr(enc_ctx_.get(), "feat_down", d_enc_down_.data());
      enqueue_or_throw(enc_ctx_.get(), stream_, "encoder");

      if (use_up) {
        size_t dst_off = (size_t)(t - lo) * C, ne = (size_t)nvalid * C;
        if (fuse_cast_project_)
          // cast + A projection in one pass (A rows for
          // this tile's valid region, local index t-lo).
          cast_project_f16(
              enc_out_fp16_
                  ? static_cast<const void *>(
                        reinterpret_cast<const __half *>(d_enc_up_.data()) +
                        (size_t)off * C)
                  : static_cast<const void *>(d_enc_up_.data() +
                                              (size_t)off * C),
              enc_out_fp16_, static_cast<__half *>(d_map_up_) + dst_off, nvalid,
              C, geo_.pool_heads, d_W_attn_.data(),
              d_A_scratch_.data() + (size_t)(t - lo) * geo_.pool_heads,
              stream_);
        else // unfused path: fp32 map
          CHECK_CUDA(cudaMemcpyAsync(static_cast<float *>(d_map_up_) + dst_off,
                                     d_enc_up_.data() + (size_t)off * C,
                                     ne * sizeof(float),
                                     cudaMemcpyDeviceToDevice, stream_));
      }
      if (use_dn)
        CHECK_CUDA(cudaMemcpyAsync(d_map_down_.data() + (size_t)(t - lo) * C,
                                   d_enc_down_.data() + (size_t)off * C,
                                   (size_t)nvalid * C * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream_));
    }
}

// Direct map: A[q] = map16[q]*W^T over the whole segment.
void SinglePassScorer::Impl::finish_projection(int map_len) {
  const int C = geo_.tower_dim;
  if (direct_map_ && proj_sel_) {
    // only the rows the pool reads (proj_iv_*)
    const int n_iv = static_cast<int>(proj_iv_lo_.size());
    const int nrows = proj_iv_pre_.empty() ? 0 : proj_iv_pre_.back();
    if (nrows <= 0)
      return;
    const size_t need = 2 * static_cast<size_t>(n_iv) + 1;
    if (need > d_proj_iv_.capacity()) {
      sync_inflight();
      d_proj_iv_.grow(need, growth::doubling);
    }
    // (pageable: staged before the call returns)
    CHECK_CUDA(cudaMemcpyAsync(d_proj_iv_.data(), proj_iv_lo_.data(),
                               n_iv * sizeof(int), cudaMemcpyHostToDevice,
                               stream_));
    CHECK_CUDA(cudaMemcpyAsync(d_proj_iv_.data() + n_iv, proj_iv_pre_.data(),
                               (n_iv + 1) * sizeof(int), cudaMemcpyHostToDevice,
                               stream_));
    if (project_rows_f16(static_cast<const __half *>(d_map_up_), nrows, C,
                         geo_.pool_heads, d_W_attn_.data(), d_A_scratch_.data(),
                         stream_, d_proj_iv_.data(), d_proj_iv_.data() + n_iv,
                         n_iv))
      return;
  }
  if (direct_map_ && // A[q] = map16[q]*W^T over the segment (same fma chain)
      !project_rows_f16(static_cast<const __half *>(d_map_up_), map_len, C,
                        geo_.pool_heads, d_W_attn_.data(), d_A_scratch_.data(),
                        stream_))
    cast_project_f16(d_map_up_, true, nullptr, map_len, C, geo_.pool_heads,
                     d_W_attn_.data(), d_A_scratch_.data(), stream_);
}

void SinglePassScorer::Impl::encode_range(const void *d_tokens, int L, int lo,
                                          int hi,
                                          const std::vector<int> *coffs) {
  DGF_NVTX_RANGE("sp_encode_range");
  const int C = geo_.tower_dim;
  const int map_len = hi - lo;
  if ((size_t)map_len * C > d_map_cap_)
    // a whole segment's worth at once (not this segment's exact length:
    // consecutive segments of a long contig differ by a few bp, and each
    // regrowth drained the queue)
    grow_map(std::max<size_t>(
        (size_t)map_len,
        std::min<size_t>((size_t)L, (size_t)segment_max_pos())));

  // Halo-tiled, edge-clipped encoding (mirrors encode_contig_noncoding): each
  // tile's input is clipped to the contig [0,L), so interior tiles see real
  // halo context (features identical to the whole-contig encoding) and only the
  // true contig ends are zero-context. Output written at local index (t - lo).
  // Tiles run one-per-enqueue: the encoder is conv-compute-bound, so batching
  // tiles only adds packing overhead.
  std::vector<std::array<int, 4>> pieces = make_pieces(L, lo, hi, coffs);
  if (!mk_path_.empty() && (fe_on_ || (coffs && pieces.size() >= 2)))
    take_masked(d_tokens, lo, pieces);
  const std::vector<std::array<int, 4>> small =
      take_parallel(pieces, coffs != nullptr);
  if (!small.empty())
    run_parallel(d_tokens, lo, small);
  encode_tiles_serial(d_tokens, lo, pieces);
  finish_projection(map_len);
}

} // namespace dgf
