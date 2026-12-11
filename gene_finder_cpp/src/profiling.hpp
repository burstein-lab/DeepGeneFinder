#ifndef DGF_PROFILING_HPP
#define DGF_PROFILING_HPP

#include <chrono>
#include <string>

#ifdef DGF_WITH_NVTX
#include <nvtx3/nvToolsExt.h>
#endif

namespace dgf {

/// Milliseconds on the steady clock (monotonic; meaningful as differences).
inline double now_ms() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

/// Milliseconds elapsed since `t0`.
inline double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - t0)
      .count();
}

/// RAII timer that accumulates elapsed ms into ``out`` on destruction.
/// Cost: a few ns; intended for sub-stage host-side breakdowns when the
/// existing pipeline ``Stats`` fields are too coarse.
class ScopedTimer {
public:
  ScopedTimer(double &out)
      : out_(out), start_(std::chrono::steady_clock::now()) {}
  ~ScopedTimer() {
    auto end = std::chrono::steady_clock::now();
    out_ += std::chrono::duration<double, std::milli>(end - start_).count();
  }
  ScopedTimer(const ScopedTimer &) = delete;
  ScopedTimer &operator=(const ScopedTimer &) = delete;

private:
  double &out_;
  std::chrono::steady_clock::time_point start_;
};

#ifdef DGF_WITH_NVTX
/// RAII NVTX range. Use via the ``DGF_NVTX_RANGE(name)`` macro so call sites
/// are a single line and compile to nothing when NVTX is off.
class NvtxRange {
public:
  explicit NvtxRange(const char *name) { nvtxRangePushA(name); }
  ~NvtxRange() { nvtxRangePop(); }
  NvtxRange(const NvtxRange &) = delete;
  NvtxRange &operator=(const NvtxRange &) = delete;
};
#define DGF_NVTX_CONCAT_(a, b) a##b
#define DGF_NVTX_CONCAT(a, b) DGF_NVTX_CONCAT_(a, b)
#define DGF_NVTX_RANGE(name)                                                   \
  ::dgf::NvtxRange DGF_NVTX_CONCAT(_dgf_nvtx_, __LINE__)(name)
#else
#define DGF_NVTX_RANGE(name) ((void)0)
#endif

} // namespace dgf

#endif // DGF_PROFILING_HPP
