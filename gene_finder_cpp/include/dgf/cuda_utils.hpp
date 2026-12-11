#ifndef DGF_CUDA_UTILS_HPP
#define DGF_CUDA_UTILS_HPP

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace dgf {

/**
 * CUDA error checking macro.
 *
 * Wraps CUDA API calls and throws an exception with file/line information
 * if the call fails. Use this for all cudaMalloc, cudaMemcpy, cudaFree, etc.
 *
 * Example:
 *   CHECK_CUDA(cudaMalloc(&ptr, size));
 *   CHECK_CUDA(cudaMemcpy(dst, src, size, cudaMemcpyHostToDevice));
 */
#define CHECK_CUDA(call)                                                       \
  do {                                                                         \
    cudaError_t dgf_cuda_err_ = (call);                                        \
    if (dgf_cuda_err_ != cudaSuccess) {                                        \
      throw std::runtime_error(std::string("CUDA error at ") + __FILE__ +      \
                               ":" + std::to_string(__LINE__) + " in " +       \
                               __func__ + ": " +                               \
                               cudaGetErrorString(dgf_cuda_err_));             \
    }                                                                          \
  } while (0)

/**
 * CUDA kernel error checking macro.
 *
 * Checks for errors after kernel launches. CUDA kernel launches are
 * asynchronous and don't return errors directly, so this macro checks
 * cudaGetLastError() to catch launch configuration errors.
 *
 * Note: This does NOT synchronize. To catch runtime kernel errors,
 * you must synchronize first (e.g., cudaDeviceSynchronize()).
 *
 * Example:
 *   my_kernel<<<grid, block>>>(args);
 *   CHECK_CUDA_KERNEL();
 */
#define CHECK_CUDA_KERNEL()                                                    \
  do {                                                                         \
    cudaError_t dgf_cuda_err_ = cudaGetLastError();                            \
    if (dgf_cuda_err_ != cudaSuccess) {                                        \
      throw std::runtime_error(std::string("CUDA kernel error at ") +          \
                               __FILE__ + ":" + std::to_string(__LINE__) +     \
                               " in " + __func__ + ": " +                      \
                               cudaGetErrorString(dgf_cuda_err_));             \
    }                                                                          \
  } while (0)

/// Threads per block of the 1-D element-wise kernels.
constexpr int kTpb = 256;

/// Blocks of `tpb` threads covering `n` (>= 0) elements: ceil(n / tpb).
template <typename N> constexpr unsigned grid_blocks(N n, int tpb = kTpb) {
  return static_cast<unsigned>((n + tpb - 1) / tpb);
}

} // namespace dgf

#endif // DGF_CUDA_UTILS_HPP
