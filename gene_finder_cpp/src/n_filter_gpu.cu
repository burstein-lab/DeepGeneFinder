// Device N-fraction filter. The N-mask (d_n_mask_) and the ORF start/stop
// arrays are already on the GPU (produced by the ORF finder), so the whole
// filter runs there: a CUB inclusive scan builds the N-count prefix sum
// on-device, a kernel computes the per-ORF keep flag, and only the tiny
// keep-mask returns to the host (the host then does the cheap
// stream-compaction). Bit-identical to the host scan: integer prefix sum
// + the same float condition. Avoids the host per-base prefix-sum buffer.

#include "dgf/cuda_utils.hpp"
#include "n_filter_gpu.hpp"

#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <thrust/iterator/transform_iterator.h>

namespace dgf {

namespace {

// uint8 mask (bit 0 == N; 2 = another codon-masking byte, not counted) ->
// int64 0/1, so the CUB scan accumulates in int64 (counts can be large).
struct MaskToI64 {
  __host__ __device__ int64_t operator()(uint8_t x) const { return x & 1; }
};

__global__ void n_keep_kernel(const int32_t *__restrict__ starts,
                              const int32_t *__restrict__ stops, int n_orfs,
                              const int64_t *__restrict__ cs, int64_t cs_len,
                              float max_n_frac, uint8_t *__restrict__ keep) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_orfs)
    return;
  const int32_t s = starts[k], e = stops[k];
  if (s < 0 || static_cast<int64_t>(e) >= cs_len ||
      s > e) { // defensive drop (matches host)
    keep[k] = 0;
    return;
  }
  const int64_t n_count = cs[e] - cs[s];
  const int32_t length = e - s;
  const bool too_many =
      static_cast<float>(n_count) > max_n_frac * static_cast<float>(length);
  keep[k] = too_many ? 0 : 1;
}

// Thread per run (runs are short: a gap of Ns is one run of a few hundred).
__global__ void expand_runs_kernel(uint8_t *__restrict__ mask,
                                   const int64_t *__restrict__ start,
                                   const int32_t *__restrict__ len,
                                   const uint8_t *__restrict__ cls, int nruns) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= nruns)
    return;
  uint8_t *m = mask + start[k];
  const uint8_t c = cls[k];
  for (int32_t i = 0; i < len[k]; ++i)
    m[i] = c;
}

// N bases at positions < x (0 <= x <= n_total): the runs starting before x
__device__ __forceinline__ int64_t n_before(const int64_t *__restrict__ rs,
                                            const int32_t *__restrict__ rl,
                                            const int64_t *__restrict__ rc,
                                            int nruns, int64_t x) {
  int lo = 0, hi = nruns; // first run with start >= x
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (rs[mid] < x)
      lo = mid + 1;
    else
      hi = mid;
  }
  if (lo == 0)
    return 0;
  const int k = lo - 1;
  const int64_t in = x - rs[k];
  return rc[k] + (in < rl[k] ? in : rl[k]);
}

__global__ void n_keep_runs_kernel(const int32_t *__restrict__ starts,
                                   const int32_t *__restrict__ stops,
                                   int n_orfs, const int64_t *__restrict__ rs,
                                   const int32_t *__restrict__ rl,
                                   const int64_t *__restrict__ rc, int nruns,
                                   int64_t cs_len, float max_n_frac,
                                   uint8_t *__restrict__ keep) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_orfs)
    return;
  const int32_t s = starts[k], e = stops[k];
  if (s < 0 || static_cast<int64_t>(e) >= cs_len ||
      s > e) { // defensive drop (matches n_keep_kernel)
    keep[k] = 0;
    return;
  }
  const int64_t n_count =
      n_before(rs, rl, rc, nruns, e) - n_before(rs, rl, rc, nruns, s);
  const int32_t length = e - s;
  const bool too_many =
      static_cast<float>(n_count) > max_n_frac * static_cast<float>(length);
  keep[k] = too_many ? 0 : 1;
}

} // namespace

bool expand_mask_runs(uint8_t *d_n_mask, int64_t n_total,
                      const int64_t *d_start, const int32_t *d_len,
                      const uint8_t *d_cls, int nruns, cudaStream_t stream) {
  if (n_total <= 0)
    return true;
  if (cudaMemsetAsync(d_n_mask, 0, static_cast<size_t>(n_total), stream) !=
      cudaSuccess)
    return false;
  if (nruns > 0)
    expand_runs_kernel<<<grid_blocks(nruns), kTpb, 0, stream>>>(
        d_n_mask, d_start, d_len, d_cls, nruns);
  return cudaGetLastError() == cudaSuccess;
}

bool n_filter_keep_runs_gpu(const int32_t *d_starts, const int32_t *d_stops,
                            int n_orfs, const int64_t *d_run_start,
                            const int32_t *d_run_len, const int64_t *d_run_cum,
                            int nruns, int64_t n_total, float max_n_frac,
                            uint8_t *d_keep, uint8_t *keep_host,
                            cudaStream_t stream) {
  if (n_orfs <= 0)
    return true;
  n_keep_runs_kernel<<<grid_blocks(n_orfs), kTpb, 0, stream>>>(
      d_starts, d_stops, n_orfs, d_run_start, d_run_len, d_run_cum, nruns,
      n_total + 1, max_n_frac, d_keep);
  if (cudaGetLastError() != cudaSuccess)
    return false;
  if (cudaMemcpyAsync(keep_host, d_keep, static_cast<size_t>(n_orfs),
                      cudaMemcpyDeviceToHost, stream) != cudaSuccess)
    return false;
  return cudaStreamSynchronize(stream) == cudaSuccess;
}

bool n_filter_keep_gpu(const int32_t *d_starts, const int32_t *d_stops,
                       int n_orfs, const uint8_t *d_n_mask, int n_total,
                       float max_n_frac, int64_t *d_cs, uint8_t *d_keep,
                       DeviceBuffer<char> &d_temp, uint8_t *keep_host,
                       cudaStream_t stream) {
  if (n_orfs <= 0)
    return true;
  // cs[0] = 0; cs[1..n_total] = inclusive scan of the mask.
  if (cudaMemsetAsync(d_cs, 0, sizeof(int64_t), stream) != cudaSuccess)
    return false;
  const auto it = thrust::make_transform_iterator(d_n_mask, MaskToI64());
  size_t need = 0;
  if (cub::DeviceScan::InclusiveSum(nullptr, need, it, d_cs + 1, n_total,
                                    stream) != cudaSuccess)
    return false;
  if (!d_temp.try_grow(need, growth::exact))
    return false;
  size_t temp_bytes = d_temp.capacity();
  if (cub::DeviceScan::InclusiveSum(d_temp.data(), temp_bytes, it, d_cs + 1,
                                    n_total, stream) != cudaSuccess)
    return false;

  n_keep_kernel<<<grid_blocks(n_orfs), kTpb, 0, stream>>>(
      d_starts, d_stops, n_orfs, d_cs, static_cast<int64_t>(n_total) + 1,
      max_n_frac, d_keep);
  if (cudaGetLastError() != cudaSuccess)
    return false;
  if (cudaMemcpyAsync(keep_host, d_keep, static_cast<size_t>(n_orfs),
                      cudaMemcpyDeviceToHost, stream) != cudaSuccess)
    return false;
  return cudaStreamSynchronize(stream) == cudaSuccess;
}

} // namespace dgf
