// dgf_cpp bindings: the single-pass scorer and its geometry.
#include "bind_common.hpp"

namespace dgf_py {

void bind_engine(py::module_ &m) {
#ifdef DGF_WITH_TENSORRT
  // ========================================================================
  // Single-pass (contig-wide) scorer
  // ========================================================================
  py::class_<dgf::SinglePassGeometry>(m, "SinglePassGeometry")
      .def(py::init<>())
      .def_readwrite("halo", &dgf::SinglePassGeometry::halo)
      .def_readwrite("tile", &dgf::SinglePassGeometry::tile)
      .def_readwrite("step", &dgf::SinglePassGeometry::step)
      .def_readwrite("upstream_bp", &dgf::SinglePassGeometry::upstream_bp)
      .def_readwrite("downstream_bp", &dgf::SinglePassGeometry::downstream_bp)
      .def_readwrite("orf_head_bp", &dgf::SinglePassGeometry::orf_head_bp)
      .def_readwrite("orf_tail_bp", &dgf::SinglePassGeometry::orf_tail_bp)
      .def_readwrite("tower_dim", &dgf::SinglePassGeometry::tower_dim)
      .def_readwrite("n_features", &dgf::SinglePassGeometry::n_features)
      .def_readwrite("use_up", &dgf::SinglePassGeometry::use_up)
      .def_readwrite("use_start", &dgf::SinglePassGeometry::use_start)
      .def_readwrite("use_end", &dgf::SinglePassGeometry::use_end)
      .def_readwrite("use_downstream", &dgf::SinglePassGeometry::use_downstream)
      .def_readwrite("fusion_batch", &dgf::SinglePassGeometry::fusion_batch)
      .def_readwrite("fp16_map", &dgf::SinglePassGeometry::fp16_map)
      .def_readwrite("gpu_features", &dgf::SinglePassGeometry::gpu_features);

  py::class_<dgf::SinglePassScorer>(
      m, "SinglePassScorer",
      "Contig-wide single-pass scorer (encoder + fusion TensorRT engines).")
      .def(py::init<const std::string &, const std::string &,
                    const dgf::SinglePassGeometry &, int, size_t>(),
           py::arg("encoder_engine"), py::arg("fusion_engine"),
           py::arg("geometry"), py::arg("device_id") = 0,
           py::arg("map_budget_bytes") = (size_t)1 << 30)
      .def(
          "score_contig",
          [](dgf::SinglePassScorer &self, carr<int8_t> tokens,
             carr<int32_t> starts, carr<int32_t> stops, carr<float> fv) {
            const auto scores = self.score_contig(
                from_np(tokens), from_np(starts), from_np(stops), from_np(fv));
            return to_np(scores);
          },
          py::arg("tokens"), py::arg("starts"), py::arg("stops"), py::arg("fv"),
          "Score ORFs (start/stop in the strand token array's frame) -> "
          "probability of class 1.")
      .def_property_readonly("geometry", &dgf::SinglePassScorer::geometry,
                             py::return_value_policy::reference_internal);
#endif
}

} // namespace dgf_py
