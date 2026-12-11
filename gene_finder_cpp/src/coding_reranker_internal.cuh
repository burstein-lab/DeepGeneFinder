// Private to the coding re-ranker translation units (src/coding_reranker*.cu):
// shared includes, constants, the device kernels
// (coding_reranker_kernels.cu) and the batched path's device scratch.
#ifndef DGF_SRC_CODING_RERANKER_INTERNAL_CUH
#define DGF_SRC_CODING_RERANKER_INTERNAL_CUH

#include "coding_reranker.hpp"
#include "dgf/cuda_utils.hpp"
#include "dgf/device_buffer.hpp"
#include "gbm_common.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace dgf {

using GbmNode = GbmForest::Node; // POD, usable in device code

namespace rerank {

constexpr int VOCAB = defaults::kCodingVocab; // 4^6 hexamers
// confident-ORF floor for self-training the coding table
constexpr int MIN_CODING_LEN = defaults::kMinCodingLen;

constexpr int BS = kTpb;
inline long grid(long n) { return (n + BS - 1) / BS; }

// Kernels (coding_reranker_kernels.cu).
__global__ void track_seg(const uint8_t *__restrict__ bytes,
                          const long *__restrict__ boff,
                          const int *__restrict__ nlen,
                          int32_t *__restrict__ Hf, int32_t *__restrict__ Hr);
__global__ void bg_hist_seg(const int32_t *__restrict__ H,
                            const long *__restrict__ boff,
                            const int *__restrict__ nlen,
                            unsigned int *__restrict__ bg);
__global__ void
rescore_seg(const int32_t *__restrict__ start, const int32_t *__restrict__ stop,
            const int8_t *__restrict__ strand, const int *__restrict__ sc,
            long Ntot, const long *__restrict__ boff,
            const int *__restrict__ nlen, const int32_t *__restrict__ Hf,
            const int32_t *__restrict__ Hr, const float *__restrict__ lr,
            const float *__restrict__ cl1, const uint8_t *__restrict__ bytes,
            const GbmNode *__restrict__ nodes, const int32_t *__restrict__ root,
            int n_trees, double baseline, float *__restrict__ out_prob);
__global__ void coding_hist_seg_sm(const long *__restrict__ lo,
                                   const long *__restrict__ pos_off,
                                   const int *__restrict__ orf_c, long nORF,
                                   const int32_t *__restrict__ H,
                                   const long *__restrict__ boff,
                                   const int *__restrict__ nlen,
                                   unsigned int *__restrict__ cod, long per);
__global__ void logratio_seg(const unsigned int *__restrict__ bg,
                             const unsigned int *__restrict__ cod,
                             float *__restrict__ lr);

} // namespace rerank

// -------------------------------------------------- batched re-score
// Reusable device scratch for the batched path. All of its work (copies,
// memsets, kernels) runs on a private non-blocking stream, so it never
// serialises with the network-scoring streams (the legacy default stream
// would wait for, and block, every blocking stream in the context). By default
// the scratch grows on demand (exact size; cudaFree on growth) and the host
// side uses pageable staging. After prepare() the host staging is pinned and
// growth never frees (old buffers are released by free_retired() after the
// job, or in the destructor), so a prepared re-ranker can run during network
// scoring without a device-wide synchronisation.
struct CodingReranker::BatchScratch {
  DeviceBuffer<uint8_t> d_bytes;
  DeviceBuffer<int32_t> d_tf, d_tr;
  DeviceBuffer<long> d_boff;
  DeviceBuffer<int> d_nlen;
  DeviceBuffer<unsigned int> d_bg, d_cod;
  DeviceBuffer<float> d_lr;
  DeviceBuffer<long> d_lo, d_off; // d_off: one more element than d_lo
  DeviceBuffer<int> d_orfc;
  DeviceBuffer<int32_t> d_ss, d_se;
  DeviceBuffer<int8_t> d_sst;
  DeviceBuffer<int> d_sc;
  DeviceBuffer<float> d_cl1, d_prob;
  DeviceBuffer<GbmNode> d_nodes;
  DeviceBuffer<int32_t> d_root;
  bool forest_up = false;

  bool prepared = false;                 // pinned staging, no-free growth
  size_t byte_budget = (size_t)64 << 20; // seq bytes per chunk
  // replaced buffers (prepared): freed by free_retired() after the job
  Graveyard grave;

  // pinned host staging (prepared only); two coding-pass sets, so the second
  // pass never overwrites a buffer whose async copy is still queued
  using HBuf = PinnedBuffer<unsigned char>; // capacity in bytes
  HBuf h_bytes, h_boff, h_nlen, h_bg, h_cod, h_lr, h_lo[2], h_off[2], h_orfc[2],
      h_ss, h_se, h_sst, h_sc, h_cl1, h_prob;

  // declared last, so destroyed first: its work is synchronised before the
  // buffers above are freed
  CudaStream stream;

  void ensure_stream() {
    if (!stream)
      stream.create(cudaStreamNonBlocking);
  }
  // A group of device buffers grows together: exactly to the request, or
  // when prepared to at least 1.5x the group's capacity, with the replaced
  // buffers kept in the graveyard (no cudaFree while scoring runs).
  size_t group_cap(size_t n, size_t old) const {
    return prepared ? growth::by_half(n, old) : n;
  }
  template <typename T> void regrow(DeviceBuffer<T> &b, size_t n) {
    if (prepared)
      b.grow(n, growth::exact, grave);
    else
      b.grow(n, growth::exact);
  }
  // host staging for n elements: pinned when prepared (at least 1.5x growth,
  // replaced buffers to the graveyard), else the caller's pageable vector
  // (the pre-prepare behavior)
  template <typename T> T *host(HBuf &b, std::vector<T> &fb, size_t n) {
    if (!prepared) {
      fb.resize(n);
      return fb.data();
    }
    b.grow(std::max<size_t>(n, 1) * sizeof(T), growth::by_half, grave);
    return reinterpret_cast<T *>(b.data());
  }

  void ensure_bytes(size_t n) {
    const size_t old = min_capacity(d_bytes, d_tf, d_tr);
    if (n <= old)
      return;
    const size_t c = group_cap(n, old);
    regrow(d_bytes, c);
    regrow(d_tf, c);
    regrow(d_tr, c);
  }
  void ensure_c(size_t n) {
    const size_t old = min_capacity(d_boff, d_nlen);
    if (n <= old)
      return;
    const size_t c = group_cap(n, old);
    regrow(d_boff, c);
    regrow(d_nlen, c);
  }
  void ensure_cv(size_t n) {
    const size_t old = min_capacity(d_bg, d_cod, d_lr);
    if (n <= old)
      return;
    const size_t c = group_cap(n, old);
    regrow(d_bg, c);
    regrow(d_cod, c);
    regrow(d_lr, c);
  }
  void ensure_orf(size_t n) {
    const size_t old = min_capacity(d_lo, d_orfc);
    if (n <= old && n + 1 <= d_off.capacity())
      return;
    const size_t c = group_cap(n, old);
    regrow(d_lo, c);
    regrow(d_off, c + 1);
    regrow(d_orfc, c);
  }
  void ensure_surv(size_t n) {
    const size_t old = min_capacity(d_ss, d_se, d_sst, d_sc, d_cl1, d_prob);
    if (n <= old)
      return;
    const size_t c = group_cap(n, old);
    regrow(d_ss, c);
    regrow(d_se, c);
    regrow(d_sst, c);
    regrow(d_sc, c);
    regrow(d_cl1, c);
    regrow(d_prob, c);
  }
  void upload_forest(const GbmForest &forest) {
    if (forest_up)
      return;
    // (re)allocated: an earlier attempt may have thrown part-way
    d_nodes.allocate(forest.nodes.size());
    d_root.allocate(forest.root.size());
    detail::upload_pod(d_nodes.data(), forest.nodes, stream);
    detail::upload_pod(d_root.data(), forest.root, stream);
    forest_up = true;
  }
  // Free the replaced buffers once the stream's work is done.
  void free_retired() {
    if (grave.empty())
      return;
    if (stream)
      CHECK_CUDA(cudaStreamSynchronize(stream));
    grave.clear();
  }

  BatchScratch() = default;
  BatchScratch(const BatchScratch &) = delete;
  BatchScratch &operator=(const BatchScratch &) = delete;
};

} // namespace dgf

#endif // DGF_SRC_CODING_RERANKER_INTERNAL_CUH
