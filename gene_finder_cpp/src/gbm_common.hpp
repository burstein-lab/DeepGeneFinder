// What the two GBM forest loaders share: the coding re-ranker
// (coding_reranker.cu, DGFRRNK binary) and the partial-gene forests
// (partial_genes_assets.cpp, HistGB JSON). Their kernels stay separate: each
// is bit-exact against a different sklearn model.
#ifndef DGF_SRC_GBM_COMMON_HPP
#define DGF_SRC_GBM_COMMON_HPP

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "dgf/cuda_utils.hpp"

namespace dgf {
namespace detail {

// sklearn numbers a node's children after it: an internal node i of a tree
// whose nodes end before `end` needs l, r in (i, end). That keeps every
// descent inside its tree and finite (a back edge in a corrupt file would
// loop forever, on the GPU too).
inline bool gbm_children_ok(int64_t i, int64_t l, int64_t r, int64_t end) {
  return l > i && l < end && r > i && r < end;
}

// Copy a host array of POD nodes / roots / values to device memory of at
// least its size: on `stream` (asynchronous), or synchronously without one.
template <class T>
void upload_pod(T *dst, const std::vector<T> &src, cudaStream_t stream) {
  CHECK_CUDA(cudaMemcpyAsync(dst, src.data(), src.size() * sizeof(T),
                             cudaMemcpyHostToDevice, stream));
}
template <class T> void upload_pod(T *dst, const std::vector<T> &src) {
  CHECK_CUDA(cudaMemcpy(dst, src.data(), src.size() * sizeof(T),
                        cudaMemcpyHostToDevice));
}

} // namespace detail
} // namespace dgf

#endif // DGF_SRC_GBM_COMMON_HPP
