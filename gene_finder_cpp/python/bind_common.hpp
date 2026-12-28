// Shared by the translation units of the dgf_cpp Python module: bindings.cpp
// (PYBIND11_MODULE) calls one bind_<area>() per python/bind_<area>.cpp, in
// registration order (a type is registered before the signatures that use
// it).
#ifndef DGF_PYTHON_BIND_COMMON_HPP
#define DGF_PYTHON_BIND_COMMON_HPP

#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring> // std::memcpy
#include <map>
#include <memory>
#include <mutex>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "dgf/codon_classifier.hpp"
#include "dgf/config.hpp"
#include "dgf/output_writer.hpp"
#include "dgf/partial_genes.hpp"
#include "dgf/pipeline.hpp"
#include "dgf/post_processing.hpp"
#include "dgf/protein.hpp"
#include "dgf/sequence_encoder.hpp"
#include "dgf/single_pass.hpp"
#include "dgf/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace py = pybind11;

namespace dgf_py {

// A C-contiguous numpy argument of element type T (converted when needed).
template <typename T>
using carr = py::array_t<T, py::array::c_style | py::array::forcecast>;

// A numpy copy of v.
template <typename T> py::array_t<T> to_np(const std::vector<T> &v) {
  py::array_t<T> out(v.size());
  std::memcpy(out.mutable_data(), v.data(), v.size() * sizeof(T));
  return out;
}

// A std::vector copy of a (contiguous) numpy argument.
template <typename T> std::vector<T> from_np(const carr<T> &a) {
  const T *p = a.data();
  return std::vector<T>(p, p + a.size());
}

// A 0/1 keep-mask as a numpy bool array.
inline py::array_t<bool> mask_to_np(const std::vector<uint8_t> &mask) {
  py::array_t<bool> out(mask.size());
  for (size_t i = 0; i < mask.size(); i++)
    out.mutable_at(i) = mask[i] != 0;
  return out;
}

// ``[(150, 0.80), (300, 0.60), (None, 0.20)]`` -> vector<LengthBin> (None:
// the catch-all bin), as the Python InferenceConfig field; ValueError for a
// malformed list (dgf::parse_length_bins).
std::vector<dgf::LengthBin> bins_from_pylist(py::list py_bins);

// Partial-gene assets of a directory, loaded once (bind_postprocess.cpp).
std::shared_ptr<dgf::partial::Bundle> partial_bundle(const std::string &dir);

// The partial-gene step on a pipeline's raw output (what `dgf_infer
// --partial-genes` does after predict(fasta, false)).
std::vector<dgf::GenePrediction> run_partial_genes(
    const std::vector<dgf::GenePrediction> &preds,
    const std::vector<std::string> &contigs, int table,
    const dgf::PostProcessConfig &cfg, const std::string &assets_dir,
    const std::vector<std::string> &overrides, int gbm_device = -1,
    const std::vector<std::uint8_t> &contig_tables = {});

void bind_types(py::module_ &m);
void bind_postprocess(py::module_ &m);
void bind_config(py::module_ &m);
void bind_pipeline(py::module_ &m);
void bind_io(py::module_ &m);
void bind_encoding(py::module_ &m);
void bind_engine(py::module_ &m);
void bind_classifier(py::module_ &m);

} // namespace dgf_py

#endif // DGF_PYTHON_BIND_COMMON_HPP
