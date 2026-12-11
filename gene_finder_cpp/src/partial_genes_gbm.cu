// partial genes -- the three HistGradientBoosting forests on the GPU.
//
// Bit-identity with Forest::raw (partial_genes_assets.cpp):
//  * split test: features arrive exactly binned on the host (Forest::bin_row:
//    bin = #{distinct thresholds of that feature < x}, NaN -> 255), and each
//    split node carries the index tb of its threshold in that list, so
//    "bin <= tb" == "x <= threshold" for every double x, "bin == 255" == NaN
//    -> missing_left. Integer compares only.
//  * sum: raw = baseline, then += the leaf value of each tree in file order,
//    in double with round-to-nearest adds (__dadd_rn; the file is also built
//    with -fmad=false) -- the CPU's exact add chain.
//  * the sigmoid stays on the host (glibc exp of the same raw score).
// One launch per ContigProcessor::process call (job) evaluates every open5 /
// open3 / both-open row of the job (one thread per row looping over its
// forest's trees; 12-byte nodes, L1/L2-resident). Binning cuts the
// host->device copy 8x vs doubles, small enough for pageable memcpy, so no
// pinned allocation is paid per process.

#include "dgf/cuda_utils.hpp"
#include "dgf/device_buffer.hpp"
#include "dgf/env.hpp"
#include "dgf/partial_genes.hpp"
#include "gbm_common.hpp"
#include "profiling.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace dgf {
namespace partial {
namespace {

using BinNode = Forest::BinNode;

struct DevForests {
  BinNode *nodes = nullptr; // all three forests
  double *values = nullptr; // leaf value per node
  int32_t *roots = nullptr; // absolute node index per tree
  int root_off[4] = {0, 0, 0, 0};
  double baseline[3] = {0, 0, 0};
  int nf[3] = {0, 0, 0};
};

struct Seg {
  const uint8_t *X; // device binned rows (row-major, nf bytes per row)
  long n;           // rows
  int nf;
  int r0, r1; // tree range in roots
  double base;
};

__global__ void forest_raw_kernel(const BinNode *__restrict__ nodes,
                                  const double *__restrict__ values,
                                  const int32_t *__restrict__ roots, Seg s0,
                                  Seg s1, Seg s2, double *__restrict__ out) {
  const long g = blockIdx.x * (long)blockDim.x + threadIdx.x;
  long row = g;
  Seg s;
  if (row < s0.n) {
    s = s0;
  } else if ((row -= s0.n) < s1.n) {
    s = s1;
  } else if ((row -= s1.n) < s2.n) {
    s = s2;
  } else {
    return;
  }
  const uint8_t *x = s.X + row * (long)s.nf;
  double r = s.base;
  for (int t = s.r0; t < s.r1; ++t) {
    int i = __ldg(roots + t);
    BinNode nd = nodes[i];
    while (nd.f >= 0) {
      const uint8_t b = x[nd.f];
      const bool go_left = b == Forest::kNanBin ? nd.ml != 0 : b <= nd.tb;
      i = go_left ? nd.l : nd.r;
      nd = nodes[i];
    }
    r = __dadd_rn(r, __ldg(values + i));
  }
  out[g] = r;
}

// Device copies of a bundle's forests, per (bundle content, device): keyed by
// the v3_bundle.json sha256, not the Bundle's address (a freed bundle and a
// new one at the same address must not share forests; equal content may). A
// few hundred kB per entry, kept for the process lifetime.
std::mutex g_mu;
std::map<std::pair<std::string, int>, DevForests> g_dev;

const DevForests &device_forests(const Bundle &b, int dev) {
  std::lock_guard<std::mutex> lk(g_mu);
  auto key = std::make_pair(b.sha256, dev);
  auto it = g_dev.find(key);
  if (it != g_dev.end())
    return it->second;
  DevForests d;
  std::vector<BinNode> nodes;
  std::vector<double> values;
  std::vector<int32_t> roots;
  const Forest *fs[3] = {&b.open5, &b.open3, &b.both_open};
  for (int k = 0; k < 3; ++k) {
    if (!fs[k]->binnable())
      throw std::runtime_error("partial_genes_gbm: forest not binnable");
    d.root_off[k] = static_cast<int>(roots.size());
    fs[k]->flatten(nodes, values, roots);
    d.baseline[k] = fs[k]->baseline();
    d.nf[k] = fs[k]->n_features();
  }
  d.root_off[3] = static_cast<int>(roots.size());
  try {
    CHECK_CUDA(cudaMalloc(&d.nodes, nodes.size() * sizeof(BinNode)));
    CHECK_CUDA(cudaMalloc(&d.values, values.size() * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d.roots, roots.size() * sizeof(int32_t)));
    detail::upload_pod(d.nodes, nodes);
    detail::upload_pod(d.values, values);
    detail::upload_pod(d.roots, roots);
  } catch (...) { // free what was allocated (cudaFree(nullptr) is a no-op)
    cudaFree(d.nodes);
    cudaFree(d.values);
    cudaFree(d.roots);
    throw;
  }
  return g_dev.emplace(key, d).first->second;
}

// Device side (stream + grow-only buffer): a per-device pool of slots, each
// leased by one host thread for the duration of one gbm_cuda_raw call. The
// pipeline's streaming post-processing worker is a new thread per genome and
// several pipelines may post-process concurrently, so per-thread device
// scratch would pay a cudaMalloc + cudaFree (a device sync) per genome; the
// pool keeps at most "max concurrent callers per device" slots alive for the
// life of the process (released by the driver at exit).
struct DevSlot {
  CudaStream stream;
  DeviceBuffer<uint8_t> d; // [binned rows | pad | raw out]
};
std::mutex g_pool_mu;
std::map<int, std::vector<DevSlot *>> g_pool; // device -> idle slots

/// RAII lease of one idle slot of `dev` (created on first use; the caller's
/// current device must be `dev`). Returned to the pool on scope exit.
struct SlotLease {
  int dev;
  DevSlot *slot = nullptr;
  explicit SlotLease(int device) : dev(device) {
    {
      std::lock_guard<std::mutex> lk(g_pool_mu);
      auto &v = g_pool[dev];
      if (!v.empty()) {
        slot = v.back();
        v.pop_back();
      }
    }
    if (!slot) {
      auto s = std::make_unique<DevSlot>();
      s->stream.create(cudaStreamNonBlocking);
      slot = s.release();
    }
  }
  ~SlotLease() {
    std::lock_guard<std::mutex> lk(g_pool_mu);
    g_pool[dev].push_back(slot);
  }
  SlotLease(const SlotLease &) = delete;
  SlotLease &operator=(const SlotLease &) = delete;
};

// Host side, per thread: pageable staging (filled by the caller through
// gbm_cuda_stage before gbm_cuda_raw) and the raw-score output the caller
// reads after gbm_cuda_raw returns.
struct Scratch {
  std::vector<uint8_t> h;
  std::vector<double> out;
};
thread_local Scratch t_scratch;

bool trace() {
  static const bool on = dgf::env_on("DGF_PARTIAL_GBM_TRACE");
  return on;
}

} // namespace

bool gbm_cuda_available() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return n > 0;
}

uint8_t *gbm_cuda_stage(size_t n_bytes) {
  Scratch &sc = t_scratch;
  if (sc.h.size() < n_bytes)
    sc.h.resize(n_bytes);
  return sc.h.data();
}

const double *gbm_cuda_raw(const Bundle &b, size_t n5, size_t n3, size_t nF,
                           int device) {
  const double t0 = now_ms();
  int dev = 0;
  CHECK_CUDA(cudaGetDevice(&dev));
  // run on `device` (the pipeline's GPU) whatever this thread's current
  // device is; the caller's current device is restored on return
  struct DeviceRestore {
    int prev = -1;
    ~DeviceRestore() {
      if (prev >= 0)
        cudaSetDevice(prev);
    }
  } restore;
  if (device >= 0 && device != dev) {
    CHECK_CUDA(cudaSetDevice(device));
    restore.prev = dev;
    dev = device;
  }
  const DevForests &df = device_forests(b, dev);
  Scratch &sc = t_scratch;
  const size_t nbytes = n5 * df.nf[0] + n3 * df.nf[1] + nF * df.nf[2];
  const size_t nrows = n5 + n3 + nF;
  if (sc.h.size() < nbytes)
    throw std::runtime_error("partial_genes_gbm: staging buffer not prepared");
  sc.out.resize(nrows);
  if (nrows == 0)
    return sc.out.data();
  SlotLease lease(dev);
  DevSlot &ds = *lease.slot;
  const size_t off_out = (nbytes + 255) & ~size_t(255);
  const size_t need = off_out + nrows * sizeof(double);
  // the slot's stream is idle (every call ends with a stream sync)
  ds.d.grow(need, growth::request_plus_quarter);
  const double t1 = now_ms();
  uint8_t *dX = ds.d.data();
  double *dOut = reinterpret_cast<double *>(dX + off_out);
  CHECK_CUDA(cudaMemcpyAsync(dX, sc.h.data(), nbytes, cudaMemcpyHostToDevice,
                             ds.stream));
  Seg s[3];
  const uint8_t *x = dX;
  const size_t ns[3] = {n5, n3, nF};
  for (int k = 0; k < 3; ++k) {
    s[k].X = x;
    s[k].n = static_cast<long>(ns[k]);
    s[k].nf = df.nf[k];
    s[k].r0 = df.root_off[k];
    s[k].r1 = df.root_off[k + 1];
    s[k].base = df.baseline[k];
    x += ns[k] * df.nf[k];
  }
  const int bs = 128;
  const unsigned grid = static_cast<unsigned>((nrows + bs - 1) / bs);
  forest_raw_kernel<<<grid, bs, 0, ds.stream>>>(df.nodes, df.values, df.roots,
                                                s[0], s[1], s[2], dOut);
  CHECK_CUDA(cudaGetLastError());
  double t2 = t1;
  if (trace()) {
    CHECK_CUDA(cudaStreamSynchronize(ds.stream));
    t2 = now_ms();
  }
  CHECK_CUDA(cudaMemcpyAsync(sc.out.data(), dOut, nrows * sizeof(double),
                             cudaMemcpyDeviceToHost, ds.stream));
  CHECK_CUDA(cudaStreamSynchronize(ds.stream));
  if (trace())
    std::fprintf(stderr,
                 "[v3gbm] setup_ms %.3f h2d+kernel_ms %.3f d2h_ms %.3f "
                 "total_ms %.3f rows %zu bytes %zu\n",
                 t1 - t0, t2 - t1, now_ms() - t2, now_ms() - t0, nrows, nbytes);
  return sc.out.data();
}

} // namespace partial
} // namespace dgf
