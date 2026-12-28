// dgf_cpp bindings: Post-processing: length bins, WIS and the partial-gene
// step.
#include "bind_common.hpp"

namespace dgf_py {

// Partial-gene assets, loaded once per directory (Python callers may score
// many genomes) and reloaded when the directory's v3_bundle.json changes (its
// sha256 differs from the cached bundle's).
std::shared_ptr<dgf::partial::Bundle> partial_bundle(const std::string &dir) {
  static std::mutex mu;
  static std::map<std::string, std::shared_ptr<dgf::partial::Bundle>> cache;
  std::lock_guard<std::mutex> lk(mu);
  auto &b = cache[dir];
  if (!b || dgf::partial::sha256_file(dir + "/v3_bundle.json") != b->sha256)
    b = dgf::partial::Bundle::load(dir);
  return b;
}

// The partial-gene post-processing step on a pipeline's raw output (what
// `dgf_infer --partial-genes` does after predict(fasta, false)).
std::vector<dgf::GenePrediction>
run_partial_genes(const std::vector<dgf::GenePrediction> &preds,
                  const std::vector<std::string> &contigs, int table,
                  const dgf::PostProcessConfig &cfg,
                  const std::string &assets_dir,
                  const std::vector<std::string> &overrides, int gbm_device,
                  const std::vector<std::uint8_t> &contig_tables) {
  if (assets_dir.empty())
    throw std::invalid_argument(
        "partial genes: no assets directory (set "
        "PipelineConfig.partial_assets_dir or deploy the engine with its "
        "<ckpt-stem>.partial/ assets)");
  dgf::partial::Prepared prep;
  prep.assets_dir = assets_dir;
  prep.bundle = partial_bundle(assets_dir);
  dgf::partial::check_engine_config(cfg, *prep.bundle);
  // bundle parameters + developer overrides ("key=value" strings)
  prep.params = prep.bundle->params;
  for (const auto &kv : overrides)
    prep.params.set(kv);
  return dgf::partial::run(prep, preds, contigs, table, cfg, gbm_device,
                           nullptr, nullptr, nullptr, contig_tables);
}

std::vector<dgf::LengthBin> bins_from_pylist(py::list py_bins) {
  // As JSON through the one bin parser (dgf::parse_length_bins); numpy
  // scalars become Python numbers (.item()) on the way.
  py::object to_py = py::cpp_function(
      [](py::object o) -> py::object { return o.attr("item")(); });
  const auto text = py::module_::import("json")
                        .attr("dumps")(py_bins, py::arg("default") = to_py)
                        .cast<std::string>();
  try {
    return dgf::parse_length_bins(text);
  } catch (const std::invalid_argument &e) {
    throw py::value_error(e.what());
  }
}

void bind_postprocess(py::module_ &m) {
  // ========================================================================
  // Post-processing config
  // ========================================================================

  py::class_<dgf::LengthBin>(m, "LengthBin",
                             "One bin in the length-conditional threshold "
                             "filter. ``max_length`` is the upper exclusive "
                             "bound (last bin: INT_MAX as sentinel).")
      .def(py::init<>())
      .def(py::init([](int max_length, float threshold) {
             return dgf::LengthBin{max_length, threshold};
           }),
           py::arg("max_length"), py::arg("threshold"))
      .def_readwrite("max_length", &dgf::LengthBin::max_length)
      .def_readwrite("threshold", &dgf::LengthBin::threshold)
      .def("__repr__", [](const dgf::LengthBin &b) {
        return "<LengthBin max_length=" + std::to_string(b.max_length) +
               " threshold=" + std::to_string(b.threshold) + ">";
      });

  py::class_<dgf::PostProcessConfig>(
      m, "PostProcessConfig",
      "Post-processing configuration: length-conditional thresholds + WIS.")
      .def(py::init<>())
      .def_readwrite("length_threshold_enabled",
                     &dgf::PostProcessConfig::length_threshold_enabled)
      .def_readwrite("length_threshold_bins",
                     &dgf::PostProcessConfig::length_threshold_bins)
      .def_readwrite("length_threshold_bins_gbm",
                     &dgf::PostProcessConfig::length_threshold_bins_gbm)
      .def_readwrite("wis_enabled", &dgf::PostProcessConfig::wis_enabled)
      .def_readwrite("wis_overlap_budget",
                     &dgf::PostProcessConfig::wis_overlap_budget)
      .def_readwrite("wis_weight_fn", &dgf::PostProcessConfig::wis_weight_fn)
      .def_readwrite("wis_cross_strand",
                     &dgf::PostProcessConfig::wis_cross_strand)
      .def("any_enabled", &dgf::PostProcessConfig::any_enabled);

  m.def(
      "make_length_bins",
      [](py::list py_bins) { return bins_from_pylist(py_bins); },
      py::arg("bins"),
      "Convert ``[(max_length, threshold), ...]`` list to "
      "``vector<LengthBin>``. ``None`` for ``max_length`` is the catch-all "
      "sentinel.");

  // ========================================================================
  // Free post-processing functions (for parity tests + scripting)
  // ========================================================================

  m.def(
      "apply_length_conditional_threshold",
      [](carr<float> scores, carr<int> lengths, py::object bins) {
        std::vector<dgf::LengthBin> bin_vec;
        if (py::isinstance<py::list>(bins)) {
          bin_vec = bins_from_pylist(bins.cast<py::list>());
        } else {
          bin_vec = bins.cast<std::vector<dgf::LengthBin>>();
        }
        if (scores.ndim() != 1 || lengths.ndim() != 1)
          throw std::runtime_error("scores and lengths must be 1D");
        if (scores.shape(0) != lengths.shape(0))
          throw std::runtime_error("scores and lengths must have equal size");
        int n = static_cast<int>(scores.shape(0));
        auto mask = dgf::apply_length_conditional_threshold(
            scores.data(), lengths.data(), n, bin_vec);
        return mask_to_np(mask);
      },
      py::arg("scores"), py::arg("lengths"), py::arg("bins"),
      "C++ length-conditional threshold filter. Returns a numpy bool array.");

  m.def(
      "apply_wis",
      [](carr<int> starts, carr<int> stops, carr<float> scores,
         carr<int> seq_ids, py::object strands, int overlap_budget,
         const std::string &weight_fn, bool cross_strand) {
        if (starts.ndim() != 1 || stops.ndim() != 1 || scores.ndim() != 1 ||
            seq_ids.ndim() != 1)
          throw std::runtime_error("starts/stops/scores/seq_ids must be 1D");
        int n = static_cast<int>(starts.shape(0));
        if (stops.shape(0) != n || scores.shape(0) != n ||
            seq_ids.shape(0) != n)
          throw std::runtime_error("array shapes must match");

        const int8_t *strands_ptr = nullptr;
        carr<int8_t> strands_arr;
        if (!strands.is_none()) {
          strands_arr = carr<int8_t>(strands);
          if (strands_arr.shape(0) != n)
            throw std::runtime_error("strands must have N entries");
          strands_ptr = strands_arr.data();
        }

        auto mask = dgf::apply_wis(starts.data(), stops.data(), scores.data(),
                                   seq_ids.data(), strands_ptr, n,
                                   overlap_budget, weight_fn, cross_strand);
        return mask_to_np(mask);
      },
      py::arg("starts"), py::arg("stops"), py::arg("scores"),
      py::arg("sequence_ids"), py::arg("strands") = py::none(),
      py::arg("overlap_budget") = dgf::defaults::kWisOverlapBudget,
      py::arg("weight_fn") = std::string("score_x_length"),
      py::arg("cross_strand") = true,
      "C++ genome-wide WIS. Returns a numpy bool keep-mask.");

  m.def(
      "apply_partial_genes",
      [](const std::vector<dgf::GenePrediction> &preds,
         const std::vector<std::string> &contigs, int genetic_code,
         const dgf::PostProcessConfig &cfg, const std::string &assets_dir,
         const std::vector<std::string> &partial_params,
         const std::vector<std::uint8_t> &contig_tables) {
        if (!contig_tables.empty() && contig_tables.size() != contigs.size())
          throw std::invalid_argument(
              "contig_tables must be empty or have one table per contig");
        return run_partial_genes(preds, contigs, genetic_code, cfg, assets_dir,
                                 partial_params, -1, contig_tables);
      },
      py::arg("predictions"), py::arg("contigs"), py::arg("genetic_code"),
      py::arg("config"), py::arg("assets_dir"),
      py::arg("partial_params") = std::vector<std::string>{},
      py::arg("contig_tables") = std::vector<std::uint8_t>{},
      py::call_guard<py::gil_scoped_release>(),
      "Partial-gene step in place of the post-processing chain: "
      "`predictions` = the raw output of a partial-genes pipeline "
      "(predict(fasta, apply_post_processing=False)), `contigs` = "
      "take_clean_sequences(), `genetic_code` = resolved_genetic_code(), "
      "`contig_tables` = contig_genetic_codes(). "
      "Returns the final calls, complete and partial.");
}

} // namespace dgf_py
