#ifndef DGF_STARTUP_TRACE_HPP
#define DGF_STARTUP_TRACE_HPP

#include <cstdio>
#include <cstdlib>
#include <ctime>

#include "dgf/env.hpp"

namespace dgf {

/// DGF_STARTUP_TRACE=1: print "[trace] <label> <CLOCK_MONOTONIC ms>" to stderr.
/// The absolute monotonic time lets a harness that records its own
/// CLOCK_MONOTONIC before exec / after wait split the process wall into
/// exec + library load, CUDA init, engine load, warm-up, run and exit.
inline bool startup_trace_on() {
  static const bool on = dgf::env_on("DGF_STARTUP_TRACE");
  return on;
}

inline void trace_mark(const char *label) {
  if (!startup_trace_on())
    return;
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  std::fprintf(stderr, "[trace] %s %.3f\n", label,
               ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6);
}

} // namespace dgf

#endif // DGF_STARTUP_TRACE_HPP
