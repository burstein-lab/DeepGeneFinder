// The dgf_cpp Python module: the bindings live per area in python/bind_*.cpp
// (bind_common.hpp); this file registers them in order.
#include "bind_common.hpp"

PYBIND11_MODULE(dgf_cpp, m) {
  m.doc() = "DeepGeneFinder C++/CUDA inference engine";

  // Engine defaults (include/dgf/defaults.hpp), for the tests that keep them
  // equal to the Python package's.
  py::module_ dm = m.def_submodule(
      "defaults", "Engine defaults (include/dgf/defaults.hpp).");
  dm.attr("MIN_ORF_LEN") = dgf::defaults::kMinOrfLen;
  dm.attr("MAX_ORF_LEN") = dgf::defaults::kMaxOrfLen;
  dm.attr("WIS_OVERLAP_BUDGET") = dgf::defaults::kWisOverlapBudget;
  dm.attr("AUTO_GBM_MIN_LEN") = dgf::defaults::kAutoGbmMinLen;
  dm.attr("CODING_VOCAB") = dgf::defaults::kCodingVocab;
  dm.attr("MIN_CODING_LEN") = dgf::defaults::kMinCodingLen;
  dm.attr("SCORE_THRESHOLD") = dgf::defaults::kScoreThreshold;

  dgf_py::bind_types(m);
  dgf_py::bind_postprocess(m);
  dgf_py::bind_config(m);
  dgf_py::bind_pipeline(m);
  dgf_py::bind_io(m);
  dgf_py::bind_encoding(m);
  dgf_py::bind_engine(m);
  dgf_py::bind_classifier(m);

  // ========================================================================
  // Version Info
  // ========================================================================

  // One source: CMake project(VERSION ...) -> DGF_VERSION (dgf_infer
  // --version prints the same string).
  m.attr("__version__") = DGF_VERSION;

  // CUDA runtime the module was compiled against (e.g. 12080 = 12.8);
  // CUDART_VERSION comes from cuda_runtime_api.h (CUDA_VERSION is the driver
  // API's cuda.h macro, not included here).
  m.attr("cuda_version") = CUDART_VERSION;

#ifdef DGF_WITH_TENSORRT
  m.attr("has_tensorrt") = true;
#else
  m.attr("has_tensorrt") = false;
#endif
}
