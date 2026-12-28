// GPU backend for the genetic-code classifier's 6-frame scan, parallelized
// WITHIN each contig (not across contigs) so a single large chromosome
// saturates the device. ORFs are delimited by stops, so each segment between
// two consecutive same-set stops holds exactly one ORF (first start after the
// previous stop -> this stop).
//
// Kernel: one thread per (contig, strand, frame, chunk of kChunkCodons
// codons) runs detail::scan_frame's two state machines over its chunk; the
// state at the chunk start (open ORF starts, set-B TGA count) comes from a
// segmented prefix scan over per-chunk summaries (detail::ScanSummary; linear
// however far apart the stops are). Stats are reduced per warp before the
// global atomics (integer sums and a max: order-independent). It uses the
// detail::t11_stop / detail::common_start / detail::complement primitives of
// the CPU backend, so CPU and GPU are bit-identical.

#include "codon_scan_core.hpp"
#include "dgf/codon_classifier.hpp"
#include "dgf/cuda_utils.hpp"
#include "dgf/env.hpp"
#include "profiling.hpp"

#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace dgf {

namespace {

// Per-thread ORF stats of one stop set.
struct OrfContrib {
  unsigned long long sum = 0, long_sum = 0, tga = 0, n = 0, n_long = 0, max = 0,
                     term[3] = {0, 0, 0};
};

__device__ inline void add_orf(OrfContrib &c, long long L, int long_thr,
                               int term_type, long long tga) {
  c.n += 1;
  c.sum += static_cast<unsigned long long>(L);
  c.max = max(c.max, static_cast<unsigned long long>(L));
  if (L >= long_thr) {
    c.n_long += 1;
    c.long_sum += static_cast<unsigned long long>(L);
    c.term[term_type] += 1;
    c.tga += static_cast<unsigned long long>(tga);
  }
}

// Merge into g: StopSetStats = n_orfs, n_long, sum_codons,
// long_total_codons, max_codons, in_frame_tga_count_in_long,
// terminal_stop_counts[3].
// merge_atomic addresses StopSetStats as 9 consecutive 64-bit counters (the
// index of each field below); pin that layout.
static_assert(sizeof(StopSetStats) == 9 * sizeof(unsigned long long) &&
                  sizeof(std::int64_t) == sizeof(unsigned long long),
              "StopSetStats: 9 packed 64-bit counters expected");
static_assert(offsetof(StopSetStats, n_orfs) == 0 * 8 &&
                  offsetof(StopSetStats, n_long) == 1 * 8 &&
                  offsetof(StopSetStats, sum_codons) == 2 * 8 &&
                  offsetof(StopSetStats, long_total_codons) == 3 * 8 &&
                  offsetof(StopSetStats, max_codons) == 4 * 8 &&
                  offsetof(StopSetStats, in_frame_tga_count_in_long) == 5 * 8 &&
                  offsetof(StopSetStats, terminal_stop_counts) == 6 * 8,
              "StopSetStats field order changed: update merge_atomic");
__device__ inline void merge_atomic(const OrfContrib &c, StopSetStats *g,
                                    bool is_b) {
  if (!c.n)
    return;
  auto *u = reinterpret_cast<unsigned long long *>(g);
  atomicAdd(&u[0], c.n);
  atomicAdd(&u[2], c.sum);
  atomicMax(&u[4], c.max);
  if (c.n_long) {
    atomicAdd(&u[1], c.n_long);
    atomicAdd(&u[3], c.long_sum);
    for (int k = 0; k < 3; ++k)
      if (c.term[k])
        atomicAdd(&u[6 + k], c.term[k]);
    if (is_b && c.tga)
      atomicAdd(&u[5], c.tga);
  }
}

// Warp sum / max of c into lane 0 (all 32 lanes call this, converged).
__device__ inline void warp_reduce(OrfContrib &c) {
  for (int o = 16; o > 0; o >>= 1) {
    c.sum += __shfl_down_sync(0xffffffffu, c.sum, o);
    c.long_sum += __shfl_down_sync(0xffffffffu, c.long_sum, o);
    c.tga += __shfl_down_sync(0xffffffffu, c.tga, o);
    c.n += __shfl_down_sync(0xffffffffu, c.n, o);
    c.n_long += __shfl_down_sync(0xffffffffu, c.n_long, o);
    c.term[0] += __shfl_down_sync(0xffffffffu, c.term[0], o);
    c.term[1] += __shfl_down_sync(0xffffffffu, c.term[1], o);
    c.term[2] += __shfl_down_sync(0xffffffffu, c.term[2], o);
    c.max = max(c.max, __shfl_down_sync(0xffffffffu, c.max, o));
  }
}

// Upper-casing on read: x & 0xDF maps exactly {a, A} -> A, {c, C} -> C, ...
// and never maps any other byte onto A/C/G/T, so stop / start / complement
// tests see what they would on the upper-cased contig (cf. upper_copy).
__device__ inline char fold(char c) {
  return static_cast<char>(static_cast<unsigned char>(c) & 0xDFu);
}
__device__ inline char base_at(const char *s, int n, int strand, int p) {
  return strand > 0 ? fold(s[p]) : detail::complement(fold(s[n - 1 - p]));
}

// Rightmost index c in [0, n] with off[c] <= x.
__device__ inline int rightmost_le(const long long *off, int n, long long x) {
  int lo = 0, hi = n;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (off[mid] <= x)
      lo = mid;
    else
      hi = mid - 1;
  }
  return lo;
}

__device__ inline void emit_span(OrfSpan *spans, long long max_spans,
                                 unsigned long long *n_spans, int c, int len,
                                 int strand, int m, int p) {
  const unsigned long long k = atomicAdd(n_spans, 1ULL);
  if (static_cast<long long>(k) < max_spans) {
    OrfSpan sp;
    sp.seq_idx = c;
    sp.start = strand > 0 ? m : len - (p + 3);
    sp.stop = sp.start + (p + 3 - m);
    sp.strand = static_cast<int8_t>(strand);
    spans[k] = sp;
  }
}

constexpr int kScanTpb = kTpb;
constexpr int kChunkCodons = 256;

// Number of chunks of contig length len (all three frames).
__host__ __device__ inline long long chunks_of(long long len) {
  long long n = 0;
  for (int f = 0; f < 3; ++f) {
    const long long codons = len >= f + 3 ? (len - f - 3) / 3 + 1 : 0;
    n += (codons + kChunkCodons - 1) / kChunkCodons;
  }
  return n;
}

// Chunk `tid` (< chunk_off[n_contigs]) of a strand: its contig c, the first
// codon i0 and the end of its codon range (i + 3 <= len), and whether it is
// the first chunk of its (contig, frame). s_first: the block's first contig.
struct ChunkLoc {
  int c, len, i0, i_end;
  bool head;
};
__device__ inline ChunkLoc locate_chunk(const long long *offsets,
                                        const long long *chunk_off,
                                        int n_contigs, int s_first,
                                        long long tid) {
  ChunkLoc l;
  int c = s_first;
  while (c < n_contigs && chunk_off[c + 1] <= tid)
    ++c;
  l.c = c;
  l.len = static_cast<int>(offsets[c + 1] - offsets[c]);
  // local chunk -> (frame, first codon)
  long long j = tid - chunk_off[c];
  int f = 0;
  l.i0 = 0;
  l.head = false;
  for (; f < 3; ++f) {
    const long long codons = l.len >= f + 3 ? (l.len - f - 3) / 3 + 1 : 0;
    const long long nch = (codons + kChunkCodons - 1) / kChunkCodons;
    if (j < nch) {
      l.i0 = f + 3 * static_cast<int>(j * kChunkCodons);
      l.head = j == 0;
      break;
    }
    j -= nch;
  }
  l.i_end = min(l.len - 2, l.i0 + 3 * kChunkCodons);
  return l;
}

// Pass 1: each chunk's summary (codon_scan_core.hpp), at
// sum[strand * n_chunks + tid]. grid.y = strand (0: +, 1: -).
__global__ void __launch_bounds__(kScanTpb)
    summarize_chunk_kernel(const char *buf, const long long *offsets,
                           const long long *chunk_off, int n_contigs,
                           bool tag_sense, detail::ScanSummary *sum) {
  __shared__ int s_first;
  const int strand = blockIdx.y == 0 ? 1 : -1;
  const long long t0 = static_cast<long long>(blockIdx.x) * blockDim.x;
  const long long tid = t0 + threadIdx.x;
  if (threadIdx.x == 0)
    s_first = rightmost_le(chunk_off, n_contigs, t0);
  __syncthreads();
  const long long n_chunks = chunk_off[n_contigs];
  if (tid >= n_chunks)
    return;
  const ChunkLoc l = locate_chunk(offsets, chunk_off, n_contigs, s_first, tid);
  const char *s = buf + offsets[l.c];
  detail::ScanSummary r;
  for (int i = l.i0; i < l.i_end; i += 3) {
    const char q0 = base_at(s, l.len, strand, i);
    const char q1 = base_at(s, l.len, strand, i + 1);
    const char q2 = base_at(s, l.len, strand, i + 2);
    detail::summary_step(r, i, detail::t11_stop(q0, q1, q2, tag_sense),
                         detail::common_start(q0, q1, q2));
  }
  r.head = l.head ? 1 : 0;
  sum[static_cast<long long>(blockIdx.y) * n_chunks + tid] = r;
}

// Pass 3 (after the segmented inclusive scan of pass 2 over `scan`):
// detail::scan_frame's two state machines over each chunk, started from the
// state the scan gives at the chunk's first codon.
__global__ void __launch_bounds__(kScanTpb)
    classify_chunk_kernel(const char *buf, const long long *offsets,
                          const long long *chunk_off, int n_contigs,
                          const detail::ScanSummary *scan, bool tag_sense,
                          int long_thr, StopSetStats *t11g, StopSetStats *t425g,
                          OrfSpan *spans, long long max_spans,
                          unsigned long long *n_spans) {
  __shared__ int s_first;
  const int strand = blockIdx.y == 0 ? 1 : -1;
  const long long t0 = static_cast<long long>(blockIdx.x) * blockDim.x;
  const long long tid = t0 + threadIdx.x;
  if (threadIdx.x == 0)
    s_first = rightmost_le(chunk_off, n_contigs, t0);
  __syncthreads();

  OrfContrib ca, cb;
  const long long n_chunks = chunk_off[n_contigs];
  if (tid < n_chunks) {
    const ChunkLoc l =
        locate_chunk(offsets, chunk_off, n_contigs, s_first, tid);
    const int c = l.c, len = l.len, i0 = l.i0, i_end = l.i_end;
    const char *s = buf + offsets[c];
    // Carry-in state at i0: the (contig, frame)'s codons before i0, i.e. the
    // inclusive scan at the previous chunk (none at the frame's first chunk).
    int a_start = -1, b_start = -1;
    long long b_tga = 0;
    if (!l.head) {
      const detail::ScanSummary &p =
          scan[static_cast<long long>(blockIdx.y) * n_chunks + tid - 1];
      a_start = p.a;
      b_start = p.b;
      b_tga = p.b >= 0 ? p.b_tga : 0;
    }
    // detail::scan_frame over the chunk's codons.
    for (int i = i0; i < i_end; i += 3) {
      const char c0 = base_at(s, len, strand, i);
      const char c1 = base_at(s, len, strand, i + 1);
      const char c2 = base_at(s, len, strand, i + 2);
      const int st = detail::t11_stop(c0, c1, c2, tag_sense);
      const bool is_start = detail::common_start(c0, c1, c2);
      if (st >= 0) {
        if (a_start >= 0)
          add_orf(ca, (i - a_start) / 3, long_thr, st, 0);
        a_start = -1;
      } else if (a_start < 0 && is_start) {
        a_start = i;
      }
      if (st == 0 || st == 1) {
        if (b_start >= 0) {
          const int L = (i - b_start) / 3;
          add_orf(cb, L, long_thr, st, b_tga);
          // Read-through test input: every long set-B ORF as a forward-strand
          // span (order arbitrary; the host hash-samples them only when the
          // decision tree's pick sends the genome to the test).
          if (spans != nullptr && L >= long_thr)
            emit_span(spans, max_spans, n_spans, c, len, strand, b_start, i);
        }
        b_start = -1;
        b_tga = 0;
      } else if (b_start < 0) {
        if (is_start) {
          b_start = i;
          b_tga = 0;
        }
      } else if (st == 2) {
        ++b_tga;
      }
    }
  }
  warp_reduce(ca);
  warp_reduce(cb);
  if ((threadIdx.x & 31) == 0) {
    merge_atomic(ca, t11g, false);
    merge_atomic(cb, t425g, true);
  }
}

// Device scratch for one classify_scan_gpu call, all work on a private
// non-blocking stream (no legacy-default-stream or device-wide syncs, so
// concurrent dgf_infer pipelines keep running). Allocation is stream-ordered
// (cudaMallocAsync) where the device supports memory pools, else cudaMalloc.
struct ScanStream {
  cudaStream_t stream = nullptr;
  bool pools = false;
  std::vector<void *> owned;

  bool init() {
    int dev = 0, pools_attr = 0;
    if (cudaGetDevice(&dev) != cudaSuccess)
      return false;
    pools = cudaDeviceGetAttribute(&pools_attr, cudaDevAttrMemoryPoolsSupported,
                                   dev) == cudaSuccess &&
            pools_attr != 0;
    return cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
           cudaSuccess;
  }
  template <class T> bool alloc(T **p, std::size_t bytes) {
    void *v = nullptr;
    const cudaError_t e =
        pools ? cudaMallocAsync(&v, bytes, stream) : cudaMalloc(&v, bytes);
    if (e != cudaSuccess)
      return false;
    owned.push_back(v);
    *p = static_cast<T *>(v);
    return true;
  }
  void release(void *v) {
    for (auto &o : owned)
      if (o == v) {
        pools ? cudaFreeAsync(v, stream) : cudaFree(v);
        o = nullptr;
      }
  }
  ~ScanStream() {
    for (void *v : owned)
      if (v)
        pools ? cudaFreeAsync(v, stream) : cudaFree(v);
    if (stream) {
      cudaStreamSynchronize(stream);
      cudaStreamDestroy(stream);
    }
  }
};

// Upload the contigs back to back (offsets = prefix sums) in few copies:
// small contigs are packed into a pageable staging buffer of up to
// kStageBytes, larger ones copied directly. One cudaMemcpy per contig is slow
// on many-contig input (each a synchronous round trip). A pageable
// cudaMemcpyAsync returns once its source is staged, so the buffer can be
// refilled right away; the bytes on the device are the same either way.
bool upload_contigs(const std::vector<std::string> &sequences,
                    const std::vector<long long> &offsets, char *bufd,
                    cudaStream_t stream) {
  constexpr std::size_t kStageBytes = std::size_t(16) << 20;
  std::vector<char> stage;
  long long stage_begin = 0; // device offset of stage[0]
  auto flush = [&]() {
    if (stage.empty())
      return true;
    const bool ok =
        cudaMemcpyAsync(bufd + stage_begin, stage.data(), stage.size(),
                        cudaMemcpyHostToDevice, stream) == cudaSuccess;
    stage.clear();
    return ok;
  };
  for (std::size_t i = 0; i < sequences.size(); ++i) {
    const std::string &sq = sequences[i];
    if (sq.empty())
      continue;
    if (sq.size() >= kStageBytes) {
      if (!flush() ||
          cudaMemcpyAsync(bufd + offsets[i], sq.data(), sq.size(),
                          cudaMemcpyHostToDevice, stream) != cudaSuccess)
        return false;
      continue;
    }
    if (stage.size() + sq.size() > kStageBytes && !flush())
      return false;
    if (stage.empty()) {
      stage.reserve(kStageBytes);
      stage_begin = offsets[i];
    }
    stage.insert(stage.end(), sq.begin(), sq.end());
  }
  return flush();
}

// Upload through caller-owned pinned staging: the concatenation is gathered
// into the pinned buffer in chunks (gather_contigs), each chunk's
// H2D overlapping the next chunk's gather. Same device bytes as
// upload_contigs, without the pageable double copy.
bool upload_contigs_pinned(const std::vector<std::string> &sequences,
                           const std::vector<long long> &offsets, char *host,
                           char *bufd, cudaStream_t stream) {
  constexpr long long kChunk = 32LL << 20;
  const long long total = offsets.back();
  for (long long lo = 0; lo < total; lo += kChunk) {
    const long long hi = std::min(total, lo + kChunk);
    gather_contigs(sequences, offsets, lo, hi, host);
    if (cudaMemcpyAsync(bufd + lo, host + lo, static_cast<std::size_t>(hi - lo),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess)
      return false;
  }
  return true;
}

} // namespace

bool classify_scan_gpu(const std::vector<std::string> &sequences,
                       int long_threshold, StopSetStats &t11,
                       StopSetStats &t425) {
  return classify_scan_gpu(sequences, long_threshold, t11, t425, nullptr,
                           nullptr, nullptr);
}

namespace {
// classify_scan_gpu_impl's device buffers (owned by its ScanStream).
struct ScanBufs {
  char *bufd = nullptr;
  long long *offd = nullptr;
  StopSetStats *t11d = nullptr;
  StopSetStats *t425d = nullptr;
  // long set-B ORF spans (none: spand null; max_spans -1 = their allocation
  // failed, the CPU collector takes over)
  OrfSpan *spand = nullptr;
  unsigned long long *nspand = nullptr;
  long long max_spans = 0;
};

// Allocate the scan buffers and enqueue the contig bytes (through the
// caller's pinned staging when `staging` is given: b.bufd is then its device
// buffer), the offsets and the zeroed stats.
bool upload(ScanStream &ss, const std::vector<std::string> &sequences,
            const std::vector<long long> &offsets,
            const ClassifyStaging *staging, ScanBufs &b) {
  cudaStream_t st = ss.stream;
  const int n_contigs = static_cast<int>(sequences.size());
  const long long total_bases = offsets[n_contigs];
  const bool staged = staging != nullptr;
  if ((!staged && !ss.alloc(&b.bufd, total_bases)) ||
      !ss.alloc(&b.offd, (n_contigs + 1) * sizeof(long long)) ||
      !ss.alloc(&b.t11d, sizeof(StopSetStats)) ||
      !ss.alloc(&b.t425d, sizeof(StopSetStats)))
    return false;
  // All-zero bytes == StopSetStats{} (int64 fields only).
  if (!(staged ? upload_contigs_pinned(sequences, offsets, staging->host_pinned,
                                       b.bufd, st)
               : upload_contigs(sequences, offsets, b.bufd, st)) ||
      cudaMemcpyAsync(b.offd, offsets.data(),
                      (n_contigs + 1) * sizeof(long long),
                      cudaMemcpyHostToDevice, st) != cudaSuccess ||
      cudaMemsetAsync(b.t11d, 0, sizeof(StopSetStats), st) != cudaSuccess ||
      cudaMemsetAsync(b.t425d, 0, sizeof(StopSetStats), st) != cudaSuccess)
    return false;
  return true;
}

// Long set-B ORF spans for the read-through test, emitted by the same
// kernel. Exact capacity bound: within one (contig, strand, frame) long
// ORFs are disjoint and span >= 3 * (long_threshold + 1) nt.
void alloc_spans(ScanStream &ss, const std::vector<std::string> &sequences,
                 int long_threshold, ScanBufs &b) {
  cudaStream_t st = ss.stream;
  const long long min_nt = 3LL * (long_threshold + 1);
  for (const auto &sq : sequences)
    b.max_spans += 6 * (static_cast<long long>(sq.size()) / min_nt);
  if (b.max_spans > 0) {
    OrfSpan *sp = nullptr;
    unsigned long long *ns = nullptr;
    const bool ok_sp = ss.alloc(&sp, b.max_spans * sizeof(OrfSpan));
    const bool ok_ns = ok_sp && ss.alloc(&ns, sizeof(unsigned long long));
    if (ok_ns &&
        cudaMemsetAsync(ns, 0, sizeof(unsigned long long), st) == cudaSuccess) {
      b.spand = sp;
      b.nspand = ns;
    } else {
      if (sp)
        ss.release(sp);
      if (ns)
        ss.release(ns);
      cudaGetLastError(); // clear a failed allocation's error state
      b.max_spans = -1;   // no spans: *spans_ok stays false -> CPU collector
    }
  }
}

// The chunked scan: per-contig chunk prefix sums, the chunk summaries of
// both strands scanned in place (CUB, segmented at the first chunk of every
// (contig, strand, frame)) into each chunk's carry, then the classify kernel.
bool chunk_scan(ScanStream &ss, const std::vector<long long> &offsets,
                int n_contigs, int long_threshold, bool tag_sense,
                const ScanBufs &b) {
  cudaStream_t st = ss.stream;
  // Per-contig chunk prefix sums (uploaded after the offsets).
  std::vector<long long> chunk_off(n_contigs + 1);
  chunk_off[0] = 0;
  for (int i = 0; i < n_contigs; ++i)
    chunk_off[i + 1] = chunk_off[i] + chunks_of(offsets[i + 1] - offsets[i]);
  long long *chunkd = nullptr;
  if (!ss.alloc(&chunkd, (n_contigs + 1) * sizeof(long long)) ||
      cudaMemcpyAsync(chunkd, chunk_off.data(),
                      (n_contigs + 1) * sizeof(long long),
                      cudaMemcpyHostToDevice, st) != cudaSuccess)
    return false;
  const long long n_chunks = chunk_off[n_contigs];
  const long long n_blocks = (n_chunks + kScanTpb - 1) / kScanTpb;
  if (n_blocks > 0) {
    // Chunk summaries of both strands, scanned in place into each chunk's
    // carry (segmented at the first chunk of every (contig, strand, frame)).
    const long long n_sum = 2 * n_chunks;
    if (n_sum > INT32_MAX)
      return false; // CUB's int item count: the CPU scan takes it
    detail::ScanSummary *sumd = nullptr;
    void *tmpd = nullptr;
    std::size_t tmp_bytes = 0;
    if (!ss.alloc(&sumd, n_sum * sizeof(detail::ScanSummary)) ||
        cub::DeviceScan::InclusiveScan(
            nullptr, tmp_bytes, sumd, sumd, detail::SegmentedCompose(),
            static_cast<int>(n_sum), st) != cudaSuccess ||
        !ss.alloc(&tmpd, std::max<std::size_t>(tmp_bytes, 1)))
      return false;
    const dim3 grid(static_cast<unsigned int>(n_blocks), 2);
    summarize_chunk_kernel<<<grid, kScanTpb, 0, st>>>(
        b.bufd, b.offd, chunkd, n_contigs, tag_sense, sumd);
    if (cudaGetLastError() != cudaSuccess ||
        cub::DeviceScan::InclusiveScan(
            tmpd, tmp_bytes, sumd, sumd, detail::SegmentedCompose(),
            static_cast<int>(n_sum), st) != cudaSuccess)
      return false;
    classify_chunk_kernel<<<grid, kScanTpb, 0, st>>>(
        b.bufd, b.offd, chunkd, n_contigs, sumd, tag_sense, long_threshold,
        b.t11d, b.t425d, b.spand, b.max_spans, b.nspand);
  }
  // the pageable chunk_off copy was staged before cudaMemcpyAsync returned
  if (cudaGetLastError() != cudaSuccess)
    return false;
  return true;
}

// Both tables' stats and the span count back to the host (synchronous).
bool read_stats(cudaStream_t st, const ScanBufs &b, StopSetStats &h11,
                StopSetStats &h425, unsigned long long &n_found) {
  return cudaMemcpyAsync(&h11, b.t11d, sizeof(StopSetStats),
                         cudaMemcpyDeviceToHost, st) == cudaSuccess &&
         cudaMemcpyAsync(&h425, b.t425d, sizeof(StopSetStats),
                         cudaMemcpyDeviceToHost, st) == cudaSuccess &&
         !(b.nspand &&
           cudaMemcpyAsync(&n_found, b.nspand, sizeof(unsigned long long),
                           cudaMemcpyDeviceToHost, st) != cudaSuccess) &&
         cudaStreamSynchronize(st) == cudaSuccess;
}

// Copy the n_found spans back and keep the hash-sampled ones (same selection
// as the CPU collector). Returns false (spans empty) when they cannot be
// read: the caller's CPU collector takes over.
bool sample_spans(cudaStream_t st, const ScanBufs &b,
                  unsigned long long n_found, std::int64_t stride,
                  std::vector<OrfSpan> &spans) {
  bool ok = b.max_spans == 0;
  std::vector<OrfSpan> all;
  if (!ok && static_cast<long long>(n_found) <= b.max_spans) {
    all.resize(static_cast<std::size_t>(n_found));
    ok = n_found == 0 ||
         (cudaMemcpyAsync(all.data(), b.spand, n_found * sizeof(OrfSpan),
                          cudaMemcpyDeviceToHost, st) == cudaSuccess &&
          cudaStreamSynchronize(st) == cudaSuccess);
  }
  spans.clear();
  if (ok) {
    const std::uint64_t mask = static_cast<std::uint64_t>(stride - 1);
    for (const auto &sp : all)
      if ((detail::readthrough_hash(sp.seq_idx, sp.start, sp.strand) & mask) ==
          0)
        spans.push_back(sp);
  }
  return ok;
}

// A second scan of the uploaded contigs with TAG = sense (stops TAA / TGA):
// every long ORF's span. False (the CPU collector takes over) when a buffer or
// a copy fails.
bool scan_tag_spans(ScanStream &ss, const std::vector<std::string> &sequences,
                    const std::vector<long long> &offsets, int long_threshold,
                    const ScanBufs &uploaded, std::vector<OrfSpan> &spans) {
  cudaStream_t st = ss.stream;
  ScanBufs b;
  b.bufd = uploaded.bufd;
  b.offd = uploaded.offd;
  StopSetStats h11{}, h_tag{};
  unsigned long long n_found = 0;
  if (!ss.alloc(&b.t11d, sizeof(StopSetStats)) ||
      !ss.alloc(&b.t425d, sizeof(StopSetStats)) ||
      cudaMemsetAsync(b.t11d, 0, sizeof(StopSetStats), st) != cudaSuccess ||
      cudaMemsetAsync(b.t425d, 0, sizeof(StopSetStats), st) != cudaSuccess)
    return false;
  alloc_spans(ss, sequences, long_threshold, b);
  return b.max_spans >= 0 &&
         chunk_scan(ss, offsets, static_cast<int>(sequences.size()),
                    long_threshold, true, b) &&
         read_stats(st, b, h11, h_tag, n_found) &&
         sample_spans(st, b, n_found, 1, spans);
}

bool classify_scan_gpu_impl(
    const std::vector<std::string> &sequences, int long_threshold,
    StopSetStats &t11, StopSetStats &t425,
    std::int64_t (*gate_stride)(const StopSetStats &, const StopSetStats &,
                                int),
    std::vector<OrfSpan> *spans, bool *spans_ok, const ClassifyStaging *staging,
    std::vector<OrfSpan> *tag_spans, bool *tag_spans_ok) {
  if (spans_ok)
    *spans_ok = false;
  if (tag_spans_ok)
    *tag_spans_ok = false;
  const int n_contigs = static_cast<int>(sequences.size());
  if (n_contigs == 0)
    return true;

  int ndev = 0;
  if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0)
    return false;

  std::vector<long long> offsets(n_contigs + 1);
  offsets[0] = 0;
  for (int i = 0; i < n_contigs; ++i)
    offsets[i + 1] = offsets[i] + static_cast<long long>(sequences[i].size());
  const long long total_bases = offsets[n_contigs];
  if (total_bases == 0)
    return true;

  ScanStream ss;
  if (!ss.init())
    return false;
  cudaStream_t st = ss.stream;
  ScanBufs b;
  const bool staged =
      staging != nullptr && staging->host_pinned != nullptr &&
      staging->device != nullptr &&
      staging->host_bytes >= static_cast<std::size_t>(total_bases) &&
      staging->device_bytes >= static_cast<std::size_t>(total_bases);
  if (staged)
    b.bufd = staging->device;
  // DGF_CLASSIFY_TRACE=1: host-side sub-timings on stderr.
  const bool trace = DGF_ENV_ON_CACHED("DGF_CLASSIFY_TRACE");
  using clk = std::chrono::steady_clock;
  const auto tr0 = clk::now();
  if (!upload(ss, sequences, offsets, staged ? staging : nullptr, b))
    return false;
  if (gate_stride && spans)
    alloc_spans(ss, sequences, long_threshold, b);

  const double tr_upload = trace ? ms_since(tr0) : 0.0;
  if (trace)
    cudaStreamSynchronize(st);
  const double tr_h2d = trace ? ms_since(tr0) : 0.0;
  if (!chunk_scan(ss, offsets, n_contigs, long_threshold, false, b))
    return false;

  StopSetStats h11{}, h425{};
  unsigned long long n_found = 0;
  if (!read_stats(st, b, h11, h425, n_found))
    return false;
  t11 = h11;
  t425 = h425;
  if (trace)
    std::fprintf(stderr,
                 "[classify] staged %d upload_enqueue %.1f ms h2d_done %.1f ms "
                 "kernel_done %.1f ms\n",
                 static_cast<int>(staged), tr_upload, tr_h2d, ms_since(tr0));

  // Second stage, only when the decision tree's pick for these stats sends
  // the genome to the read-through test.
  const std::int64_t stride = (gate_stride && spans && b.max_spans >= 0)
                                  ? gate_stride(t11, t425, long_threshold)
                                  : 0;
  if (stride > 0)
    *spans_ok = sample_spans(st, b, n_found, stride, *spans);
  if (tag_spans)
    *tag_spans_ok =
        scan_tag_spans(ss, sequences, offsets, long_threshold, b, *tag_spans);
  return true;
}
} // namespace

bool classify_scan_gpu(const std::vector<std::string> &sequences,
                       int long_threshold, StopSetStats &t11,
                       StopSetStats &t425,
                       std::int64_t (*gate_stride)(const StopSetStats &,
                                                   const StopSetStats &, int),
                       std::vector<OrfSpan> *spans, bool *spans_ok,
                       const ClassifyStaging *staging,
                       std::vector<OrfSpan> *tag_spans, bool *tag_spans_ok) {
  const bool ok =
      classify_scan_gpu_impl(sequences, long_threshold, t11, t425, gate_stride,
                             spans, spans_ok, staging, tag_spans, tag_spans_ok);
  // A failed allocation / copy (the caller falls back to the CPU scan) must
  // not leave its error for the next unrelated CHECK_CUDA_KERNEL to report:
  // clear it once the scan's scratch has been released.
  if (!ok || (tag_spans && !*tag_spans_ok))
    (void)cudaGetLastError();
  return ok;
}

bool collect_long_set_b_orfs_gpu(const std::vector<std::string> &sequences,
                                 int long_threshold, std::int64_t stride,
                                 std::vector<OrfSpan> &out) {
  // Standalone collector (tests / tools): a gate that always fires.
  static thread_local std::int64_t g_stride = 1;
  g_stride = stride;
  StopSetStats t11{}, t425{};
  bool ok = false;
  auto gate = [](const StopSetStats &, const StopSetStats &,
                 int) -> std::int64_t { return g_stride; };
  if (!classify_scan_gpu(sequences, long_threshold, t11, t425, +gate, &out,
                         &ok))
    return false;
  return ok;
}

} // namespace dgf
