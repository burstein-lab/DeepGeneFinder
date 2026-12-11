// --partial-genes: 3'-open candidate enumeration on the GPU (see
// open3_gpu.hpp).
#include "open3_gpu.hpp"

#include <algorithm>

#include "dgf/cuda_utils.hpp"
#include "dgf/partial_genes.hpp"

#include "codon_index.cuh"

#include <cub/cub.cuh>

#include <climits>
#include <cstring>
#include <stdexcept>

namespace dgf {

namespace {

constexpr int kWarpsPerBlock = 8;

// One warp per task t = sid * 6 + (strand == -1) * 3 + frame. Mirrors
// partial::enumerate_open3: E = n - ((n - f) % 3); for p = E-3, E-6, .. >= f:
// an in-frame stop ends the scan, a start with E - p >= kMinLen is a candidate.
// Codons touching a masked (N) base are neither. Candidates whose global 3'
// coordinate exceeds INT32_MAX are dropped (append_open3_candidates).
template <bool kEmit>
__global__ void
open3_kernel(const uint8_t *__restrict__ s2b, const uint8_t *__restrict__ nmask,
             const int64_t *__restrict__ offsets,
             const uint8_t *__restrict__ exotic, int num_tasks,
             uint64_t start_mask, uint64_t stop_mask,
             int64_t *__restrict__ counts, const int64_t *__restrict__ task_off,
             int32_t *__restrict__ o_start, int32_t *__restrict__ o_stop,
             int32_t *__restrict__ o_sid, int8_t *__restrict__ o_strand,
             int8_t *__restrict__ o_frame) {
  const int t = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (t >= num_tasks)
    return;
  const int sid = t / 6, r = t - sid * 6;
  const int st = r < 3 ? 1 : -1, f = r % 3;
  const int64_t off = offsets[sid];
  const int64_t n64 = offsets[sid + 1] - off;
  int32_t running = 0;
  if (exotic[sid] == 0 && n64 >= partial::kMinLen && n64 <= INT_MAX) {
    const int n = static_cast<int>(n64);
    const int E = n - ((n - f) % 3);
    int64_t out_base = 0;
    if (kEmit)
      out_base = task_off[t];
    for (int k0 = 0;; k0 += 32) {
      const int p = E - 3 - 3 * (k0 + lane);
      const bool in = p >= f;
      bool is_stop = false, is_start = false;
      if (in) {
        int cod, m;
        if (st == 1) {
          const int64_t g = off + p;
          cod = detail::codon_at(s2b, g);
          m = nmask ? nmask[g] | nmask[g + 1] | nmask[g + 2] : 0;
        } else {
          const int64_t g = off + (n - 3 - p);
          cod = detail::rc_codon_at(s2b, g);
          m = nmask ? nmask[g] | nmask[g + 1] | nmask[g + 2] : 0;
        }
        if (m == 0) {
          is_stop = (stop_mask >> cod) & 1;
          const int64_t ge = off + (st == 1 ? E : n - p);
          is_start = ((start_mask >> cod) & 1) && E - p >= partial::kMinLen &&
                     ge <= INT32_MAX;
        }
      }
      const unsigned stops = __ballot_sync(0xffffffffu, is_stop);
      unsigned starts = __ballot_sync(0xffffffffu, is_start);
      const unsigned ins = __ballot_sync(0xffffffffu, in);
      if (stops) {
        const int lim = __ffs(stops) - 1; // nearest-the-edge stop
        starts &= (1u << lim) - 1u;
      }
      if (kEmit && ((starts >> lane) & 1)) {
        const int64_t o =
            out_base + running + __popc(starts & ((1u << lane) - 1u));
        if (st == 1) {
          o_start[o] = static_cast<int32_t>(off + p);
          o_stop[o] = static_cast<int32_t>(off + E);
        } else {
          o_start[o] = static_cast<int32_t>(off + (n - E));
          o_stop[o] = static_cast<int32_t>(off + (n - p));
        }
        o_sid[o] = sid;
        o_strand[o] = static_cast<int8_t>(st);
        o_frame[o] = static_cast<int8_t>(f);
      }
      running += __popc(starts);
      if (stops || ins != 0xffffffffu)
        break;
    }
  }
  if (!kEmit && lane == 0)
    counts[t] = running;
}

} // namespace

Open3Gpu::~Open3Gpu() {
  if (stream_)
    cudaStreamSynchronize(stream_);
}

void Open3Gpu::ensure_stream() {
  if (stream_)
    return;
  // All or nothing: the stream, its three events and the pinned total are
  // created into locals and committed together. A failure part-way (e.g. a
  // pinned-memory OOM) leaves stream_ unset: the locals release what was
  // created and the next call (--serve, a Python session) retries.
  CudaStream st;
  CudaEvent ev[3];
  PinnedBuffer<int64_t> total;
  st.create(cudaStreamNonBlocking);
  for (CudaEvent &e : ev)
    e.create(cudaEventDisableTiming);
  total.allocate(1);
  stream_ = std::move(st);
  ev_after_ = std::move(ev[0]);
  ev_total_ = std::move(ev[1]);
  ev_done_ = std::move(ev[2]);
  h_total_ = std::move(total);
}

uint8_t *Open3Gpu::host_exotic(size_t n) {
  ensure_stream();
  // The previous batch's H2D of this buffer completed: append() waited on
  // ev_done_, which follows it on stream_.
  h_exotic_.grow(
      n, [](size_t req, size_t) { return req * 2; }, retired_);
  return h_exotic_.data();
}

void Open3Gpu::launch_count(const uint8_t *d_seq2bit, const uint8_t *d_n_mask,
                            const int64_t *d_offsets, int num_sequences,
                            uint64_t start_mask, uint64_t stop_mask,
                            cudaStream_t after) {
  ensure_stream();
  if (num_sequences < 0 ||
      static_cast<size_t>(num_sequences) > h_exotic_.capacity())
    throw std::logic_error("Open3Gpu::launch_count: host_exotic() was not "
                           "sized for this batch");
  d_seq2bit_ = d_seq2bit;
  d_n_mask_ = d_n_mask;
  d_offsets_ = d_offsets;
  num_seqs_ = num_sequences;
  start_mask_ = start_mask;
  stop_mask_ = stop_mask;
  total_ = 0;
  any_exotic_ = false;
  for (int i = 0; i < num_sequences; ++i)
    if (h_exotic_.data()[i]) {
      any_exotic_ = true;
      break;
    }
  if (num_sequences <= 0)
    return;
  const size_t T = static_cast<size_t>(num_sequences) * 6;
  if (T > static_cast<size_t>(INT_MAX))
    throw std::runtime_error("open3_gpu: too many sequences in one batch");
  d_exotic_.grow(static_cast<size_t>(num_sequences), growth::doubling,
                 retired_);
  // d_task_off_ holds one more element than d_count_
  if (T > d_count_.capacity()) {
    const size_t cap = growth::doubling(T, d_count_.capacity());
    d_task_off_.grow(cap + 1, growth::exact, retired_);
    d_count_.grow(cap, growth::exact, retired_);
  }
  size_t need = 0;
  CHECK_CUDA(cub::DeviceScan::InclusiveSum(nullptr, need, d_count_.data(),
                                           d_task_off_.data() + 1,
                                           static_cast<int>(T), stream_));
  d_cub_.grow(need, growth::doubling, retired_);

  CHECK_CUDA(cudaEventRecord(ev_after_, after));
  CHECK_CUDA(cudaStreamWaitEvent(stream_, ev_after_, 0));
  CHECK_CUDA(cudaMemcpyAsync(d_exotic_.data(), h_exotic_.data(), num_sequences,
                             cudaMemcpyHostToDevice, stream_));
  const int blocks =
      static_cast<int>((T + kWarpsPerBlock - 1) / kWarpsPerBlock);
  open3_kernel<false><<<blocks, kWarpsPerBlock * 32, 0, stream_>>>(
      d_seq2bit, d_n_mask, d_offsets, d_exotic_.data(), static_cast<int>(T),
      start_mask, stop_mask, d_count_.data(), nullptr, nullptr, nullptr,
      nullptr, nullptr, nullptr);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaMemsetAsync(d_task_off_.data(), 0, sizeof(int64_t), stream_));
  size_t bytes = d_cub_.capacity();
  CHECK_CUDA(cub::DeviceScan::InclusiveSum(
      d_cub_.data(), bytes, d_count_.data(), d_task_off_.data() + 1,
      static_cast<int>(T), stream_));
  CHECK_CUDA(cudaMemcpyAsync(h_total_.data(), d_task_off_.data() + T,
                             sizeof(int64_t), cudaMemcpyDeviceToHost, stream_));
  CHECK_CUDA(cudaEventRecord(ev_total_, stream_));
}

int64_t Open3Gpu::count() const {
  if (num_seqs_ <= 0 || !ev_total_)
    return 0;
  CHECK_CUDA(cudaEventSynchronize(ev_total_));
  return *h_total_.data();
}

void Open3Gpu::launch_emit() {
  if (num_seqs_ <= 0)
    return;
  CHECK_CUDA(cudaEventSynchronize(ev_total_));
  total_ = *h_total_.data();
  const size_t T = static_cast<size_t>(num_seqs_) * 6;
  const size_t tot = static_cast<size_t>(total_);
  // +25 % + 1024, at least doubling; each SoA group shares one capacity
  const auto out_growth = [](size_t n, size_t cap) {
    return std::max(n + n / 4 + 1024, 2 * cap);
  };
  const size_t d_cap =
      min_capacity(d_start_, d_stop_, d_sid_, d_strand_, d_frame_);
  if (tot > d_cap) {
    const size_t cap = out_growth(tot, d_cap);
    d_start_.grow(cap, growth::exact, retired_);
    d_stop_.grow(cap, growth::exact, retired_);
    d_sid_.grow(cap, growth::exact, retired_);
    d_strand_.grow(cap, growth::exact, retired_);
    d_frame_.grow(cap, growth::exact, retired_);
  }
  const size_t h_cap =
      min_capacity(h_start_, h_stop_, h_sid_, h_strand_, h_frame_);
  if (tot > h_cap) {
    const size_t cap = out_growth(tot, h_cap);
    h_start_.grow(cap, growth::exact, retired_);
    h_stop_.grow(cap, growth::exact, retired_);
    h_sid_.grow(cap, growth::exact, retired_);
    h_strand_.grow(cap, growth::exact, retired_);
    h_frame_.grow(cap, growth::exact, retired_);
  }
  if (tot > 0) {
    const int blocks =
        static_cast<int>((T + kWarpsPerBlock - 1) / kWarpsPerBlock);
    open3_kernel<true><<<blocks, kWarpsPerBlock * 32, 0, stream_>>>(
        d_seq2bit_, d_n_mask_, d_offsets_, d_exotic_.data(),
        static_cast<int>(T), start_mask_, stop_mask_, nullptr,
        d_task_off_.data(), d_start_.data(), d_stop_.data(), d_sid_.data(),
        d_strand_.data(), d_frame_.data());
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaMemcpyAsync(h_start_.data(), d_start_.data(),
                               tot * sizeof(int32_t), cudaMemcpyDeviceToHost,
                               stream_));
    CHECK_CUDA(cudaMemcpyAsync(h_stop_.data(), d_stop_.data(),
                               tot * sizeof(int32_t), cudaMemcpyDeviceToHost,
                               stream_));
    CHECK_CUDA(cudaMemcpyAsync(h_sid_.data(), d_sid_.data(),
                               tot * sizeof(int32_t), cudaMemcpyDeviceToHost,
                               stream_));
    CHECK_CUDA(cudaMemcpyAsync(h_strand_.data(), d_strand_.data(), tot,
                               cudaMemcpyDeviceToHost, stream_));
    CHECK_CUDA(cudaMemcpyAsync(h_frame_.data(), d_frame_.data(), tot,
                               cudaMemcpyDeviceToHost, stream_));
  }
  if (any_exotic_) {
    h_task_off_.grow(T + 1, growth::doubling, retired_);
    CHECK_CUDA(cudaMemcpyAsync(h_task_off_.data(), d_task_off_.data(),
                               (T + 1) * sizeof(int64_t),
                               cudaMemcpyDeviceToHost, stream_));
  }
  CHECK_CUDA(cudaEventRecord(ev_done_, stream_));
}

size_t Open3Gpu::append(const std::vector<std::string> &sequences,
                        const std::vector<int64_t> &offsets, int table,
                        ORFBatch &orfs) {
  if (num_seqs_ <= 0)
    return 0;
  CHECK_CUDA(cudaEventSynchronize(ev_done_));
  const size_t base_n = orfs.size();
  const size_t tot = static_cast<size_t>(total_);
  if (!any_exotic_) {
    orfs.starts.resize(base_n + tot);
    orfs.stops.resize(base_n + tot);
    orfs.seq_ids.resize(base_n + tot);
    orfs.strands.resize(base_n + tot);
    orfs.frames.resize(base_n + tot);
    if (tot > 0) {
      std::memcpy(orfs.starts.data() + base_n, h_start_.data(), tot * 4);
      std::memcpy(orfs.stops.data() + base_n, h_stop_.data(), tot * 4);
      std::memcpy(orfs.seq_ids.data() + base_n, h_sid_.data(), tot * 4);
      std::memcpy(orfs.strands.data() + base_n, h_strand_.data(), tot);
      std::memcpy(orfs.frames.data() + base_n, h_frame_.data(), tot);
    }
    return tot;
  }
  // Exotic contigs: host enumeration spliced in at the contig position.
  const partial::CodonSets codons = partial::CodonSets::for_table(table);
  std::vector<partial::Open3Candidate> cpu;
  size_t added = 0;
  auto push = [&](int32_t s, int32_t e, int32_t sid, int8_t st, int8_t f) {
    orfs.starts.push_back(s);
    orfs.stops.push_back(e);
    orfs.seq_ids.push_back(sid);
    orfs.strands.push_back(st);
    orfs.frames.push_back(f);
    ++added;
  };
  for (int sid = 0; sid < num_seqs_; ++sid) {
    if (h_exotic_.data()[sid]) {
      cpu.clear();
      partial::enumerate_open3(sequences[sid], codons, cpu);
      const int64_t base = offsets[sid];
      for (const auto &c : cpu) {
        const int64_t gs = base + c.start, ge = base + c.stop;
        if (ge > INT32_MAX)
          continue;
        push(static_cast<int32_t>(gs), static_cast<int32_t>(ge), sid, c.strand,
             c.frame);
      }
      continue;
    }
    for (int64_t i = h_task_off_.data()[sid * 6];
         i < h_task_off_.data()[sid * 6 + 6]; ++i)
      push(h_start_.data()[i], h_stop_.data()[i], h_sid_.data()[i],
           h_strand_.data()[i], h_frame_.data()[i]);
  }
  return added;
}

} // namespace dgf
