// Private: the device N-fraction filter (src/n_filter_gpu.cu).
#ifndef DGF_SRC_N_FILTER_GPU_HPP
#define DGF_SRC_N_FILTER_GPU_HPP

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

#include "dgf/device_buffer.hpp"

namespace dgf {

// Device N-fraction filter: CUB-scan d_n_mask (n_total bytes) into the d_cs
// prefix sum, then a kernel writes per-ORF keep flags (D2H'd to keep_host).
// d_cs (>= n_total+1 int64), d_keep (>= n_orfs), d_temp (grown exactly to
// the CUB need) are caller-owned reused scratch. Returns false on any CUDA/CUB
// error (caller falls back to the host scan).
bool n_filter_keep_gpu(const int32_t *d_starts, const int32_t *d_stops,
                       int n_orfs, const uint8_t *d_n_mask, int n_total,
                       float max_n_frac, int64_t *d_cs, uint8_t *d_keep,
                       DeviceBuffer<char> &d_temp, uint8_t *keep_host,
                       cudaStream_t stream);

// The mask from runs of one class (MaskRuns): d_n_mask[0, n_total) zeroed,
// then run k's len[k] bytes from start[k] set to cls[k] -- the bytes
// encode_batch_into wrote, without uploading n_total of them.
bool expand_mask_runs(uint8_t *d_n_mask, int64_t n_total,
                      const int64_t *d_start, const int32_t *d_len,
                      const uint8_t *d_cls, int nruns, cudaStream_t stream);

// n_filter_keep_gpu from the N runs (class 1 of MaskRuns: start ascending,
// len, cum[k] = N bases in runs before k) instead of a per-base prefix sum:
// the same counts (N bases in [start, stop)), the same keep flags.
bool n_filter_keep_runs_gpu(const int32_t *d_starts, const int32_t *d_stops,
                            int n_orfs, const int64_t *d_run_start,
                            const int32_t *d_run_len, const int64_t *d_run_cum,
                            int nruns, int64_t n_total, float max_n_frac,
                            uint8_t *d_keep, uint8_t *keep_host,
                            cudaStream_t stream);

} // namespace dgf

#endif // DGF_SRC_N_FILTER_GPU_HPP
