#ifndef DGF_SRC_SMEM_FIT_CUH
#define DGF_SRC_SMEM_FIT_CUH

// Private: whether a kernel can run with a given dynamic shared memory size
// on the current device (static + dynamic within the opt-in per-block limit;
// e.g. 99 KB on sm_89, 64 KB on sm_75), setting the attribute as its launches
// do. The fused kernels' init checks this, so a GPU without the room keeps the
// TensorRT engines instead of failing every launch.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "dgf/env.hpp"

namespace dgf {
namespace detail {

template <class F> bool smem_fits(F *kernel, size_t dynamic_bytes) {
  int dev = 0, optin = 0;
  cudaFuncAttributes a{};
  // DGF_SMEM_OPTIN_MAX (bytes, testing): a lower limit, e.g. 65536 = sm_75's
  static const int64_t cap =
      env_int64("DGF_SMEM_OPTIN_MAX", INT64_MAX, 0, INT64_MAX);
  const bool ok =
      cudaGetDevice(&dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                             dev) == cudaSuccess &&
      cudaFuncGetAttributes(&a, kernel) == cudaSuccess &&
      a.sharedSizeBytes + dynamic_bytes <=
          static_cast<size_t>(std::min<int64_t>(optin, cap)) &&
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           static_cast<int>(dynamic_bytes)) == cudaSuccess;
  if (!ok)
    (void)cudaGetLastError(); // not sticky: clear it for later checks
  return ok;
}

} // namespace detail
} // namespace dgf

#endif // DGF_SRC_SMEM_FIT_CUH
