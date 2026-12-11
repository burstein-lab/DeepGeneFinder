// Private: the *.singlepass.json engine sidecar, parsed once into a plain
// struct (src/config.cpp). PipelineConfig::from_engine takes the
// post-processing / re-ranker / partial-gene records from it and
// InferencePipeline::init_single_pass the engine geometry and files.
#ifndef DGF_SRC_SIDECAR_HPP
#define DGF_SRC_SIDECAR_HPP

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "dgf/post_processing.hpp"
#include "dgf/single_pass.hpp"

namespace dgf {

struct SidecarInfo {
  std::string path;
  std::string dir; // the sidecar's directory, with a trailing '/' ("" = cwd)

  // ---- post-processing, re-ranker, partial genes (from_engine) ----------
  bool has_score_threshold = false;
  float score_threshold = 0.5f;
  std::vector<LengthBin> length_threshold_bins;     // empty: absent
  std::vector<LengthBin> length_threshold_bins_gbm; // empty: absent
  int64_t gbm_tuned_min_len = -1; // gbm_tuning.auto_gbm_min_len, -1 absent
  std::string reranker_path;      // resolved against `dir`
  bool has_partial_genes = false;
  std::string partial_dir; // resolved against `dir`
  std::string partial_sha256;
  // `tuned` (per-GPU sizing by `gene-finder deploy`); defaults when absent
  int tuned_pipelines = 0;
  double tuned_peak_vram_mb = 2048.0;

  // ---- engine (init_single_pass); absent geometry: has_engine false -----
  bool has_engine = false;
  SinglePassGeometry geo;
  std::string encoder_engine, fusion_engine; // resolved against `dir`
  std::string pool_const;                    // fused_up_pool only
  bool has_masked_encoder = false;
  std::string masked_engine;
  int masked_sentinel = 7, masked_gap = 64, masked_max_window = 2048;
  // Optional fused narrow encoder (sidecar "encoder_fused"): weights file,
  // sentinel token and the gap between packed windows
  std::string fused_encoder_weights;
  int fused_sentinel = 7, fused_gap = 48;
  // Optional fused fusion network (sidecar "head_fused"): weights file
  std::string fused_head_weights;
};

// nullopt when `path` cannot be opened; throws std::runtime_error naming the
// file and the field for malformed JSON or a field of the wrong type.
std::optional<SidecarInfo> read_sidecar(const std::string &path);

} // namespace dgf

#endif // DGF_SRC_SIDECAR_HPP
