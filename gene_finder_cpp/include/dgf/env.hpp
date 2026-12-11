#ifndef DGF_ENV_HPP
#define DGF_ENV_HPP

// Environment knobs (DGF_*). None is needed for normal use; they are
// diagnostics, parity switches, or tuning.
// Every on/off knob parses the same way: unset or empty = the knob's default;
// 0 / off / false / no (any case) = off; any other value = on.
//
// Off by default (diagnostics / parity paths; identical output):
//   DGF_STAGE_PROFILE     per-stage wall times on stderr (also dgf_infer -v)
//   DGF_SP_PROFILE        single-pass scorer counters (keeps the teardown)
//   DGF_STARTUP_TRACE     "[trace] <label> <monotonic ms>" start-up marks
//   DGF_CLEAN_EXIT        dgf_infer runs the destructors instead of _Exit
//   DGF_CLASSIFY_TRACE    codon classifier: timings
//   DGF_PARTIAL_GBM_TRACE      partial-gene GPU GBM trace
// On by default (set 0 / off to disable):
//   DGF_FASTA_PREFETCH    read the first FASTA while the engines load
//   DGF_SP_MASKED         segment-masked encoder engine when deployed
//   DGF_SP_FUSED_ENC      the fused narrow encoder kernel when deployed
//                         (sidecar encoder_fused; 0: the encoder engines)
//   DGF_SP_FUSED_HEAD     the fused fusion-network kernel when deployed
//                         (sidecar head_fused; 0: the fusion engine)
//   DGF_ORF_FUSED         the ORF scan's next-stop pass as one fused kernel
//                         per chunk (0: keys, scan and starts launches)
//   DGF_SP_GC_BITS        codon-GC features from per-32-position GC bit
//                         words (0: the per-position prefix count)
//   DGF_DEFERRED_TEARDOWN dgf_infer leaves driver teardown to a helper
//   DGF_PP_STREAM         streamed post-processing (1 also forces it on)
// Unset = automatic, 0 / 1 = force: DGF_PARTIAL_STREAM_RERANK,
//   DGF_PP_STREAM_RERANK.
// Numeric (env_int64: a decimal integer in the knob's range, else an
//   error naming the knob; unset or empty = default): DGF_ORF_CHUNK_SLOTS,
//   DGF_ORF_ROWS_EST, DGF_SP_ENC_STREAMS, DGF_SP_ENC_SMALL,
//   DGF_SP_ENC_WORKER_BP, DGF_SP_MASKED_MAX, DGF_SP_MAP_BUDGET_MB,
//   DGF_WARMUP_BP, DGF_PACK_BP, DGF_PREP_LANES, DGF_PP_STREAM_THREADS,
//   DGF_PP_STREAM_MIN_CONTIGS, DGF_PP_STREAM_MIN_BP, DGF_MAX_BATCH_BP,
//   DGF_SMEM_OPTIN_MAX (testing: a lower per-block shared memory limit for the
//   fused kernels' fit check, e.g. 65536 as on sm_75);
//   DGF_DUMP_SCORES=<file> appends every scored candidate (debug).

#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace dgf {

/// -1 unset or empty, 0 for 0/off/false/no (any case), 1 for anything else.
inline int env_tristate(const char *name) {
  const char *e = std::getenv(name);
  if (e == nullptr || *e == '\0')
    return -1;
  std::string v(e);
  for (auto &c : v)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (v == "0" || v == "off" || v == "false" || v == "no")
    return 0;
  return 1;
}

/// An opt-in knob (default off): on unless unset / empty / 0 / off / ...
inline bool env_on(const char *name) { return env_tristate(name) == 1; }

/// An opt-out knob (default on): off only when set to 0 / off / false / no.
inline bool env_off(const char *name) { return env_tristate(name) == 0; }

/// A numeric knob: `dflt` when unset or empty, else the value, which must be
/// a whole decimal integer in [lo, hi] (std::invalid_argument naming the knob
/// otherwise -- no atoi-style 0 for junk, no unsigned wrap of "-1").
inline int64_t env_int64(const char *name, int64_t dflt, int64_t lo,
                         int64_t hi) {
  const char *e = std::getenv(name);
  if (e == nullptr || *e == '\0')
    return dflt;
  char *end = nullptr;
  errno = 0;
  const long long v = std::strtoll(e, &end, 10);
  if (end == e || *end != '\0' || errno != 0 || v < lo || v > hi)
    throw std::invalid_argument(std::string(name) + " must be an integer in [" +
                                std::to_string(lo) + ", " + std::to_string(hi) +
                                "], got '" + e + "'");
  return static_cast<int64_t>(v);
}

} // namespace dgf

/// env_on(name) read once per call site (hot paths; the process environment
/// is not expected to change during a run).
#define DGF_ENV_ON_CACHED(name)                                                \
  ([] {                                                                        \
    static const bool dgf_env_v = ::dgf::env_on(name);                         \
    return dgf_env_v;                                                          \
  }())

#endif // DGF_ENV_HPP
