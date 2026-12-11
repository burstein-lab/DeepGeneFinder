#ifndef DGF_DEFAULTS_HPP
#define DGF_DEFAULTS_HPP

// The engine's user-facing defaults, in one place: PipelineConfig,
// ORFFinderConfig, the partial-gene method, the dgf_infer --help text and the
// Python binding (dgf_cpp.defaults) all read them. The values shared with the
// Python package are asserted equal to its constants by
// tests/test_cpp_python_comparison.py (TestDefaultsMatchPython).

#include <cstdint>

namespace dgf {
namespace defaults {

// Shared with Python.
constexpr int kMinOrfLen = 90;        // InferenceConfig.orf_valid_length[0]
constexpr int kMaxOrfLen = 100000;    // InferenceConfig.orf_valid_length[1]
constexpr int kWisOverlapBudget = 60; // post_processing.wis.DEFAULT_WIS_...
constexpr std::int64_t kAutoGbmMinLen = 100000; // InferenceConfig.auto_gbm_...
// Coding-potential re-ranker (preprocess.coding_potential): hexamer table
// size and the confident-ORF floor of the self-trained coding table.
constexpr int kCodingVocab = 4096;
constexpr int kMinCodingLen = 900;
// Scalar score gate (used when length thresholds are off):
// inference.pipeline.DEFAULT_SCORE_THRESHOLD.
constexpr float kScoreThreshold = 0.5f;

} // namespace defaults
} // namespace dgf

#endif // DGF_DEFAULTS_HPP
