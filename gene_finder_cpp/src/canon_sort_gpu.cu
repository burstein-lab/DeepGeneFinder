// Canonical candidate sort on the GPU (see canon_sort_gpu.hpp). The host
// bucket sort (canon_sort_staged) orders the kept rows by the 64-bit key
// seq << 33 | strand bit << 32 | uint32 stop, then uint32 start, then row
// index. Here: a stable radix pass over the row indices by start, then a
// stable pass by (seq, strand bit, stop) -- the same order, the index
// tie-break coming from stability (the passes start in index order). Dropped
// rows (keep == 0) get a key above every kept one, so the kept rows come
// first.

#include "canon_sort_gpu.hpp"

#include <algorithm>
#include <cub/cub.cuh>

#include <stdexcept>
#include <string>

namespace dgf {

namespace {

constexpr int kTpb = 256;

int bits_for(unsigned long long v) { // bits to hold 0 .. v
  int b = 0;
  while (b < 64 && (v >> b) != 0)
    ++b;
  return b;
}

// k_lo = start, idx = i; stats[0] += kept rows, stats[1] |= a kept row that
// the key cannot hold (seq >= nseq, negative / too wide coordinates).
__global__ void canon_init_kernel(
    const int32_t *__restrict__ starts, const int32_t *__restrict__ stops,
    const int32_t *__restrict__ seq_ids, const uint8_t *__restrict__ keep,
    int n, uint32_t nseq, int coord_bits, uint32_t *__restrict__ k_lo,
    int *__restrict__ idx, unsigned long long *__restrict__ stats) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  bool kept = false, bad = false;
  if (i < n) {
    const int32_t s = starts[i], e = stops[i];
    k_lo[i] = static_cast<uint32_t>(s);
    idx[i] = i;
    kept = keep == nullptr || keep[i] != 0;
    const unsigned long long lim = 1ull << coord_bits;
    bad = kept && (static_cast<uint32_t>(seq_ids[i]) >= nseq || s < 0 ||
                   e < 0 || static_cast<unsigned long long>(s) >= lim ||
                   static_cast<unsigned long long>(e) >= lim);
  }
  const int c = __syncthreads_count(kept);
  const int b = __syncthreads_or(bad);
  if (threadIdx.x == 0) {
    if (c)
      atomicAdd(&stats[0], static_cast<unsigned long long>(c));
    if (b)
      atomicOr(&stats[1], 1ull);
  }
}

// k_hi[j] for row idx[j]: seq | strand bit | stop, or `dropped` (above all)
__global__ void canon_hi_kernel(const int *__restrict__ idx, int n,
                                const int32_t *__restrict__ stops,
                                const int32_t *__restrict__ seq_ids,
                                const int8_t *__restrict__ strands,
                                const uint8_t *__restrict__ keep,
                                int coord_bits, unsigned long long dropped,
                                unsigned long long *__restrict__ k_hi) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n)
    return;
  const int r = idx[j];
  if (keep != nullptr && keep[r] == 0) {
    k_hi[j] = dropped;
    return;
  }
  k_hi[j] = (static_cast<unsigned long long>(static_cast<uint32_t>(seq_ids[r]))
             << (coord_bits + 1)) |
            (static_cast<unsigned long long>(strands[r] < 0 ? 0u : 1u)
             << coord_bits) |
            static_cast<unsigned long long>(static_cast<uint32_t>(stops[r]));
}

__global__ void canon_gather_kernel(
    const int *__restrict__ idx, int m, const int32_t *__restrict__ starts,
    const int32_t *__restrict__ stops, const int32_t *__restrict__ seq_ids,
    const int8_t *__restrict__ strands, const int8_t *__restrict__ frames,
    int32_t *__restrict__ o_start, int32_t *__restrict__ o_stop,
    int32_t *__restrict__ o_seq, int8_t *__restrict__ o_strand,
    int8_t *__restrict__ o_frame) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= m)
    return;
  const int r = idx[j];
  o_start[j] = starts[r];
  o_stop[j] = stops[r];
  o_seq[j] = seq_ids[r];
  o_strand[j] = strands[r];
  o_frame[j] = frames[r];
}

constexpr int kCoordBits = 31; // int32 global coordinates (checked per row)

// key layout + scratch sizes for n rows of nseq contigs (false: not sortable
// here)
struct Plan {
  int nn = 0, end_hi = 0;
  unsigned long long dropped = 0;
  size_t t1 = 0, t2 = 0, k8 = 0, i4 = 0, tmp = 0, total = 0;
};

bool make_plan(size_t n, uint32_t nseq, Plan &pl) {
  if (n == 0 || n > static_cast<size_t>(INT32_MAX) || nseq == 0)
    return false;
  pl.nn = static_cast<int>(n);
  const int hi_bits = bits_for(nseq - 1) + 1 + kCoordBits; // kept < 2^hi_bits
  if (hi_bits + 1 > 64)
    return false;
  pl.dropped = 1ull << hi_bits;
  pl.end_hi = hi_bits + 1;
  cub::DoubleBuffer<uint32_t> klo(nullptr, nullptr);
  cub::DoubleBuffer<unsigned long long> khi(nullptr, nullptr);
  cub::DoubleBuffer<int> vals(nullptr, nullptr);
  if (cub::DeviceRadixSort::SortPairs(nullptr, pl.t1, klo, vals, pl.nn, 0,
                                      kCoordBits) != cudaSuccess ||
      cub::DeviceRadixSort::SortPairs(nullptr, pl.t2, khi, vals, pl.nn, 0,
                                      pl.end_hi) != cudaSuccess)
    return false;
  // 2 x 8n (64-bit keys, then the gathered rows) + 2 x 4n (row indices) +
  // 256 B stats + CUB temp
  pl.tmp = (std::max(pl.t1, pl.t2) + 255) & ~size_t(255);
  pl.k8 = (n * 8 + 255) & ~size_t(255);
  pl.i4 = (n * 4 + 255) & ~size_t(255);
  pl.total = 2 * pl.k8 + 2 * pl.i4 + 256 + pl.tmp;
  return true;
}

} // namespace

size_t canon_sort_gpu_bytes(size_t n, uint32_t nseq) {
  Plan pl;
  return make_plan(n, nseq, pl) ? pl.total : 0;
}

bool canon_sort_gpu(int32_t *starts, int32_t *stops, int32_t *seq_ids,
                    int8_t *strands, int8_t *frames, const uint8_t *keep,
                    size_t n, uint32_t nseq, void *scratch,
                    size_t scratch_bytes, size_t *m, cudaStream_t stream) {
  *m = 0;
  Plan pl;
  if (!make_plan(n, nseq, pl))
    return false;
  const int nn = pl.nn, coord_bits = kCoordBits, end_hi = pl.end_hi;
  const unsigned long long dropped = pl.dropped;
  size_t t1 = pl.t1, t2 = pl.t2;
  const size_t k8 = pl.k8, i4 = pl.i4;
  char *own = nullptr; // allocated here (scratch too small or absent)
  bool ok = false;
  bool clobbered = false; // the inputs were (partly) overwritten
  do {
    cub::DoubleBuffer<uint32_t> klo(nullptr, nullptr);
    cub::DoubleBuffer<unsigned long long> khi(nullptr, nullptr);
    cub::DoubleBuffer<int> vals(nullptr, nullptr);
    char *p = static_cast<char *>(scratch);
    if (!p || scratch_bytes < pl.total) {
      if (cudaMallocAsync(&own, pl.total, stream) != cudaSuccess) {
        own = nullptr;
        break;
      }
      p = own;
    }
    auto *ka = reinterpret_cast<unsigned long long *>(p);
    auto *kb = reinterpret_cast<unsigned long long *>(p + k8);
    int *ia = reinterpret_cast<int *>(p + 2 * k8);
    int *ib = reinterpret_cast<int *>(p + 2 * k8 + i4);
    auto *stats = reinterpret_cast<unsigned long long *>(p + 2 * k8 + 2 * i4);
    void *temp = p + 2 * k8 + 2 * i4 + 256;
    const unsigned grid = static_cast<unsigned>((n + kTpb - 1) / kTpb);
    if (cudaMemsetAsync(stats, 0, 2 * sizeof(unsigned long long), stream) !=
        cudaSuccess)
      break;
    // pass 1: by start (row indices in index order: stable -> index ties)
    canon_init_kernel<<<grid, kTpb, 0, stream>>>(
        starts, stops, seq_ids, keep, nn, nseq, coord_bits,
        reinterpret_cast<uint32_t *>(ka), ia, stats);
    klo = cub::DoubleBuffer<uint32_t>(reinterpret_cast<uint32_t *>(ka),
                                      reinterpret_cast<uint32_t *>(kb));
    vals = cub::DoubleBuffer<int>(ia, ib);
    if (cub::DeviceRadixSort::SortPairs(temp, t1, klo, vals, nn, 0, coord_bits,
                                        stream) != cudaSuccess)
      break;
    // pass 2: by (seq, strand bit, stop), stable
    int *cur = vals.Current(), *alt = vals.Alternate();
    canon_hi_kernel<<<grid, kTpb, 0, stream>>>(cur, nn, stops, seq_ids, strands,
                                               keep, coord_bits, dropped, ka);
    khi = cub::DoubleBuffer<unsigned long long>(ka, kb);
    vals = cub::DoubleBuffer<int>(cur, alt);
    if (cub::DeviceRadixSort::SortPairs(temp, t2, khi, vals, nn, 0, end_hi,
                                        stream) != cudaSuccess)
      break;
    // (pageable destination: returns once the stream got here)
    unsigned long long h_stats[2] = {0, 0};
    if (cudaMemcpyAsync(h_stats, stats, sizeof h_stats, cudaMemcpyDeviceToHost,
                        stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess)
      break;
    if (h_stats[1] != 0 || h_stats[0] > n)
      break; // a row the key cannot hold: the host sort handles it
    const size_t mk = static_cast<size_t>(h_stats[0]);
    // gather the kept rows into the key buffers (14 B/row <= 16 B), then
    // back over the inputs
    char *g = reinterpret_cast<char *>(ka);
    const size_t g4 = (mk * 4 + 255) & ~size_t(255);
    auto *o_start = reinterpret_cast<int32_t *>(g);
    auto *o_stop = reinterpret_cast<int32_t *>(g + g4);
    auto *o_seq = reinterpret_cast<int32_t *>(g + 2 * g4);
    auto *o_strand = reinterpret_cast<int8_t *>(g + 3 * g4);
    auto *o_frame =
        reinterpret_cast<int8_t *>(g + 3 * g4 + ((mk + 255) & ~size_t(255)));
    if (mk > 0) {
      const unsigned gm = static_cast<unsigned>((mk + kTpb - 1) / kTpb);
      canon_gather_kernel<<<gm, kTpb, 0, stream>>>(
          vals.Current(), static_cast<int>(mk), starts, stops, seq_ids, strands,
          frames, o_start, o_stop, o_seq, o_strand, o_frame);
      if (cudaGetLastError() != cudaSuccess)
        break; // the inputs are untouched until the copies below
      // past here the inputs are overwritten: a failure can no longer fall
      // back to the host sort (thrown below)
      clobbered = true;
      if (cudaMemcpyAsync(starts, o_start, mk * 4, cudaMemcpyDeviceToDevice,
                          stream) != cudaSuccess ||
          cudaMemcpyAsync(stops, o_stop, mk * 4, cudaMemcpyDeviceToDevice,
                          stream) != cudaSuccess ||
          cudaMemcpyAsync(seq_ids, o_seq, mk * 4, cudaMemcpyDeviceToDevice,
                          stream) != cudaSuccess ||
          cudaMemcpyAsync(strands, o_strand, mk, cudaMemcpyDeviceToDevice,
                          stream) != cudaSuccess ||
          cudaMemcpyAsync(frames, o_frame, mk, cudaMemcpyDeviceToDevice,
                          stream) != cudaSuccess)
        break;
    }
    if (cudaGetLastError() != cudaSuccess)
      break;
    *m = mk;
    ok = true;
  } while (false);
  if (own)
    cudaFreeAsync(own, stream);
  if (!ok) {
    cudaStreamSynchronize(stream);
    const cudaError_t err = cudaGetLastError();
    *m = 0;
    if (clobbered)
      throw std::runtime_error(
          std::string("canonical sort: copying the sorted rows back failed: ") +
          cudaGetErrorString(err));
  }
  return ok;
}

} // namespace dgf
