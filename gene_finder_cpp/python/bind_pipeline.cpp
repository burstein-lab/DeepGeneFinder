// dgf_cpp bindings: The inference pipeline and its statistics (TensorRT builds
// only).
#include "bind_common.hpp"

namespace dgf_py {

void bind_pipeline(py::module_ &m) {
#ifdef DGF_WITH_TENSORRT
  // The pipeline (src/pipeline*.cpp) is built only with TensorRT; without it
  // the module still offers the encoder / codon-table / post-processing /
  // writer utilities (has_tensorrt == False).
  // ========================================================================
  // Pipeline Statistics
  // ========================================================================

  py::class_<dgf::InferencePipeline::Stats>(m, "PipelineStats",
                                            "Statistics from a prediction run.")
      .def_readonly("num_sequences",
                    &dgf::InferencePipeline::Stats::num_sequences)
      .def_readonly("total_bases", &dgf::InferencePipeline::Stats::total_bases)
      .def_readonly("num_orfs_found",
                    &dgf::InferencePipeline::Stats::num_orfs_found)
      .def_readonly("num_orfs_n_filtered",
                    &dgf::InferencePipeline::Stats::num_orfs_n_filtered)
      .def_readonly("num_orfs_prefiltered",
                    &dgf::InferencePipeline::Stats::num_orfs_prefiltered)
      .def_readonly("num_orfs_scored",
                    &dgf::InferencePipeline::Stats::num_orfs_scored)
      .def_readonly("num_predictions",
                    &dgf::InferencePipeline::Stats::num_predictions)
      .def_readonly("fasta_read_time_ms",
                    &dgf::InferencePipeline::Stats::fasta_read_time_ms)
      .def_readonly("orf_find_time_ms",
                    &dgf::InferencePipeline::Stats::orf_find_time_ms)
      .def_readonly("inference_time_ms",
                    &dgf::InferencePipeline::Stats::inference_time_ms)
      .def_readonly("total_time_ms",
                    &dgf::InferencePipeline::Stats::total_time_ms)
      .def_readonly("orfs_per_second",
                    &dgf::InferencePipeline::Stats::orfs_per_second)
      .def_readonly("num_open3_candidates",
                    &dgf::InferencePipeline::Stats::num_open3_candidates,
                    "Partial genes: 3'-open candidates scored")
      .def_readonly("num_open3_rows",
                    &dgf::InferencePipeline::Stats::num_open3_rows,
                    "Partial genes: best start per (strand, 3' edge)")
      .def("print", &dgf::InferencePipeline::Stats::print);

  // ========================================================================
  // Inference Pipeline
  // ========================================================================

  py::class_<dgf::InferencePipeline>(
      m, "InferencePipeline",
      "Main inference pipeline for gene prediction. Not thread-safe: the "
      "predict*() calls release the GIL, so one pipeline must not be used "
      "from two Python threads at once (use one pipeline per thread).")
      .def(py::init<const dgf::PipelineConfig &>(), py::arg("config"),
           "Create inference pipeline with configuration.")
      .def(
          "predict",
          [](dgf::InferencePipeline &self, const std::string &fasta_path,
             bool apply_pp, const std::vector<std::string> &partial_params) {
            const auto &cfg = self.config();
            // this (Python) thread may have any current device: run on the
            // pipeline's GPU, like dgf_infer's per-pipeline threads
            if (const cudaError_t e = cudaSetDevice(cfg.device_id);
                e != cudaSuccess)
              throw std::runtime_error(std::string("cudaSetDevice: ") +
                                       cudaGetErrorString(e));
            if (!cfg.partial_enabled || !apply_pp)
              return self.predict(fasta_path, apply_pp);
            // Partial genes: raw output (complete argmax survivors + 3'-open
            // rows), then the partial-gene step in place of the standard
            // post-processing -- exactly dgf_infer --partial-genes.
            // The same set-up + checks as dgf_infer --partial-genes
            // (sidecar sha256, engine configuration, base model), before
            // the genome is scored.
            auto prep = dgf::partial::prepare(cfg, cfg.model_path,
                                              cfg.partial_assets_dir, true,
                                              partial_params, partial_bundle);
            auto raw = self.predict(fasta_path, false);
            auto contigs = self.take_clean_sequences();
            return dgf::partial::run(
                prep, raw, contigs, self.resolved_genetic_code(),
                cfg.post_process, cfg.device_id, nullptr, nullptr, nullptr,
                self.contig_genetic_codes());
          },
          py::arg("fasta_path"), py::arg("apply_post_processing") = true,
          py::arg("partial_params") = std::vector<std::string>{},
          py::call_guard<py::gil_scoped_release>(),
          "Predict genes in a FASTA file. Returns list of GenePrediction "
          "objects. If apply_post_processing=True (default) and "
          "config.post_process has any filter enabled, length-conditional "
          "thresholds and genome-wide WIS are applied inline before return. "
          "With config.partial_genes the partial-gene step replaces "
          "that post-processing and edge-partial calls are returned too; "
          "apply_post_processing=False then returns the raw rows "
          "(including the internal open3_row rows) for "
          "apply_partial_genes(). partial_params: developer overrides "
          "'key=value' of the bundle parameters.")
      .def("take_clean_sequences",
           &dgf::InferencePipeline::take_clean_sequences,
           "Partial genes only: the cleaned contigs of the last predict() "
           "(by sequence_id), handed over once (empty afterwards).")
      .def(
          "predict_streaming",
          [](dgf::InferencePipeline &self, const std::string &fasta_path,
             const py::function &callback, size_t sequences_per_batch) {
            // The GIL is released here (call_guard): the callback is held by
            // reference (no Python refcount change without the GIL) and the
            // GIL is re-acquired only around the call itself.
            auto cpp_callback =
                [&callback](std::vector<dgf::GenePrediction> &preds) {
                  py::gil_scoped_acquire gil;
                  callback(preds);
                };
            self.predict_streaming(fasta_path, cpp_callback,
                                   sequences_per_batch);
          },
          py::arg("fasta_path"), py::arg("callback"),
          py::arg("sequences_per_batch") = 100,
          py::call_guard<py::gil_scoped_release>(),
          "Predict genes with streaming output for large files: raw rows "
          "(no post-processing) per batch of sequences. genetic_code 0 "
          "(file) and -1 (contig) classify the whole file first; partial genes "
          "are not "
          "supported (ValueError).")
      .def("stats", &dgf::InferencePipeline::stats,
           py::return_value_policy::copy,
           "Get statistics from the last prediction run.")
      .def("config", &dgf::InferencePipeline::config,
           py::return_value_policy::copy, "Get configuration.")
      .def("is_ready", &dgf::InferencePipeline::is_ready,
           "Check if pipeline is ready for inference.")
      .def("warmup", &dgf::InferencePipeline::warmup,
           "Warm up the pipeline (load model, allocate buffers).")
      .def("sequence_names", &dgf::InferencePipeline::sequence_names,
           py::return_value_policy::copy,
           "Get sequence names from the last prediction run.")
      .def("resolved_genetic_code",
           &dgf::InferencePipeline::resolved_genetic_code,
           "NCBI translation table actually used for ORF extraction in the "
           "last predict() call. When config.genetic_code == 0 this is the "
           "value the codon-table classifier picked (on the cleaned contigs; "
           "classify_fasta on the file in streaming predict); otherwise it "
           "equals config.genetic_code.")
      .def(
          "contig_genetic_codes",
          [](const dgf::InferencePipeline &self) {
            const auto &t = self.contig_genetic_codes();
            return std::vector<int>(t.begin(), t.end());
          },
          "The table each contig of the last predict() call was scored under, "
          "by sequence_id. Empty when it was resolved_genetic_code() for all "
          "of "
          "them (always, unless config.genetic_code is -1: contig).");

#endif // DGF_WITH_TENSORRT
}

} // namespace dgf_py
