// dgf_cpp bindings: PipelineConfig and the partial-gene method enum.
#include "bind_common.hpp"

namespace dgf_py {

void bind_config(py::module_ &m) {
  // ========================================================================
  // Configuration
  // ========================================================================

  py::enum_<dgf::PartialGenesMethod>(
      m, "PartialGenesMethod",
      "Partial-gene calling method (edge-partial genes on contig ends)")
      .value("NONE", dgf::PartialGenesMethod::None)
      .value("ON", dgf::PartialGenesMethod::On);

  py::class_<dgf::PipelineConfig>(m, "PipelineConfig",
                                  "Configuration for the inference pipeline.")
      .def(py::init<>())
      .def_readwrite("model_path", &dgf::PipelineConfig::model_path,
                     "Path to the engine sidecar <stem>.singlepass.json")
      .def_readwrite("min_orf_len", &dgf::PipelineConfig::min_orf_len,
                     "Minimum ORF length in nucleotides (default: 90)")
      .def_readwrite("max_orf_len", &dgf::PipelineConfig::max_orf_len,
                     "Maximum ORF length in nucleotides (default: 100000)")
      .def_readwrite(
          "max_n_fraction", &dgf::PipelineConfig::max_n_fraction,
          "Max fraction of N bases in an ORF (1.0=disabled, default: 0.1)")
      .def_readwrite("score_threshold", &dgf::PipelineConfig::score_threshold,
                     "Score threshold for predictions (default: 0.5)")
      .def_readwrite("device_id", &dgf::PipelineConfig::device_id,
                     "CUDA device ID (default: 0)")
      .def_readwrite("save_all_orfs", &dgf::PipelineConfig::save_all_orfs,
                     "Keep candidates below the scalar score gate; the "
                     "per-stop argmax, WIS and length thresholds still apply "
                     "(default: false)")
      .def_readwrite(
          "num_cpu_threads", &dgf::PipelineConfig::num_cpu_threads,
          "OpenMP threads of the thread that constructs the pipeline and of "
          "each thread that calls predict*() (0 = the process default, "
          "OMP_NUM_THREADS or all cores; default: 0)")
      .def_readwrite(
          "max_score_per_stop_frame",
          &dgf::PipelineConfig::max_score_per_stop_frame,
          "Keep only the highest-scoring start per (sequence, strand, "
          "frame, biological_stop) group (biological_stop = forward "
          "`stop` on + strand, forward `start` on - strand)")
      .def_readwrite(
          "keep_argmax_with_wis", &dgf::PipelineConfig::keep_argmax_with_wis,
          "Keep the per-stop argmax active when WIS is enabled "
          "(argmax -> [re-rank] -> WIS -> length threshold). Default true, as "
          "in Python; false = WIS over every candidate.")
      .def_readwrite(
          "gbm_reranker_enabled", &dgf::PipelineConfig::gbm_reranker_enabled,
          "Enable the coding-potential GBM re-ranker (needs "
          "gbm_reranker_path). "
          "Re-scores per-stop argmax survivors before length-threshold + WIS.")
      .def_readwrite(
          "gbm_reranker_path", &dgf::PipelineConfig::gbm_reranker_path,
          "Path to the <ckpt>.reranker.bin sidecar (empty => disabled).")
      .def_readwrite(
          "auto_gbm", &dgf::PipelineConfig::auto_gbm,
          "Adaptive re-ranker: apply the GBM re-ranker per contig only to "
          "contigs "
          ">= auto_gbm_min_len bp; shorter contigs keep the network score.")
      .def_readwrite("auto_gbm_min_len", &dgf::PipelineConfig::auto_gbm_min_len,
                     "Contig-length cutoff (bp) for auto_gbm. Default 100000.")
      .def_readwrite("gbm_tuned_min_len",
                     &dgf::PipelineConfig::gbm_tuned_min_len,
                     "auto_gbm_min_len the GBM length bins were tuned under "
                     "(sidecar gbm_tuning; 0 = every contig, -1 = unknown).")
      .def("gbm_tuning_mismatch", &dgf::PipelineConfig::gbm_tuning_mismatch,
           "Empty if the runtime auto_gbm rule matches the GBM bins' tuning "
           "rule (or it is unknown), else the difference.")
      .def_readwrite("reranker_device_logratio",
                     &dgf::PipelineConfig::reranker_device_logratio,
                     "Batched re-ranker log-ratio on-device (faster, ~1 ulp "
                     "risk) vs host (bit-exact, "
                     "default false).")
      .def_readwrite("top_k_per_stop_frame",
                     &dgf::PipelineConfig::top_k_per_stop_frame,
                     "Pre-scoring: keep only the K longest ORFs per (sequence, "
                     "strand, frame, biological_stop) group before neural "
                     "scoring. 0 (default) = disabled.")
      .def_readwrite("post_process", &dgf::PipelineConfig::post_process,
                     "Post-processing config (length-conditional thresholds + "
                     "WIS). Both are on by default.")
      .def_readwrite("genetic_code", &dgf::PipelineConfig::genetic_code,
                     "NCBI translation table for ORF extraction. 0 = "
                     "auto-detect (a GPU classify_scan picks 4/11/25 before "
                     "the ORF finder runs; default, as in Python). "
                     "11 = bacterial, 4 = Mycoplasma, 25 = Gracilibacteria. "
                     "-1 = contig: a table per contig.")
      .def_readwrite("two_table_scoring",
                     &dgf::PipelineConfig::two_table_scoring,
                     "With genetic_code -1: score the contigs whose table is "
                     "unclear under tables 11 and 4 and keep the better one "
                     "(default False).")
      .def_property(
          "partial_genes",
          [](const dgf::PipelineConfig &c) {
            return c.partial_genes != dgf::PartialGenesMethod::None;
          },
          [](dgf::PipelineConfig &c, bool on) {
            c.set_partial_genes(on ? dgf::PartialGenesMethod::On
                                   : dgf::PartialGenesMethod::None);
          },
          "Also call edge-partial genes (dgf_infer --partial-genes). Off by "
          "default. InferencePipeline.predict() then returns the "
          "partial calls too (GenePrediction.partial != '00'). Needs "
          "partial_assets_dir (filled from a deployed sidecar by "
          "from_engine()).")
      .def_property(
          "partial_genes_method",
          [](const dgf::PipelineConfig &c) { return c.partial_genes; },
          [](dgf::PipelineConfig &c, dgf::PartialGenesMethod method) {
            c.set_partial_genes(method);
          },
          "Partial-gene method (PartialGenesMethod); partial_genes=True "
          "selects ON")
      .def_readwrite("sp_encoder_streams",
                     &dgf::PipelineConfig::sp_encoder_streams,
                     "Single-pass encoder execution contexts for packed "
                     "(multi-contig) units: 0 = auto ($DGF_SP_ENC_STREAMS, "
                     "else 4), 1 = serial, > 0 used as given (wins over the "
                     "env). Same outputs; each extra context costs encoder "
                     "activation memory.")
      .def_readwrite("partial_assets_dir",
                     &dgf::PipelineConfig::partial_assets_dir,
                     "Partial-gene assets directory (v3_bundle.json + "
                     "v3_hexamer.bin); from_engine() sets it from the "
                     "sidecar's partial_genes block, else <engine-stem>"
                     ".partial/ when present")
      .def_readonly("partial_assets_sha256",
                    &dgf::PipelineConfig::partial_assets_sha256,
                    "sha256 of v3_bundle.json recorded in the sidecar")
      .def("validate", &dgf::PipelineConfig::validate, "Validate configuration")
      .def("validation_error", &dgf::PipelineConfig::validation_error,
           "Why the configuration is invalid ('' when valid)")
      .def_static(
          "from_engine",
          [](const std::string &engine_path) {
            bool json_loaded = false;
            auto config =
                dgf::PipelineConfig::from_engine(engine_path, &json_loaded);
            config.partial_assets_dir =
                dgf::PipelineConfig::default_partial_assets_dir(config,
                                                                engine_path);
            return py::make_tuple(config, json_loaded);
          },
          py::arg("engine_path"),
          "Create a config from an engine sidecar (<stem>.singlepass.json), "
          "loading its records when it exists. Returns (config, json_loaded): "
          "a sidecar path that does not exist gives the default config and "
          "json_loaded=False, without an error; raises ValueError for a path "
          "that is not named like a sidecar (and an error for a malformed "
          "sidecar).");
}

} // namespace dgf_py
