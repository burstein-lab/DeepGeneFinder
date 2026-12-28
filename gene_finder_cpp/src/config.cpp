// PipelineConfig's engine-sidecar loading and the single-pass sidecar parser
// (sidecar.hpp). Kept out of the public config.hpp so its users do not
// compile nlohmann/json.
#include "dgf/config.hpp"
#include "log.hpp"
#include "sidecar.hpp"

#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <new>
#include <sstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace dgf {

namespace {

std::string dir_of(const std::string &path) {
  const size_t slash = path.find_last_of('/');
  return slash == std::string::npos ? std::string() : path.substr(0, slash + 1);
}

// A relative path (what `gene-finder deploy` writes) is relative to the
// sidecar's directory; an absolute one (what a plain export writes for the
// re-ranker) is read as it is.
std::string resolve(const std::string &dir, const std::string &p) {
  return (!p.empty() && p[0] != '/') ? dir + p : p;
}

// Each entry is [max_length, threshold]; a null max_length is the catch-all
// last bin; [] is no bins. Strict: the error names the bad entry.
std::vector<LengthBin> parse_bins(const nlohmann::json &arr) {
  if (!arr.is_array())
    throw std::invalid_argument("length bins: expected a JSON array of "
                                "[max_length, threshold] pairs");
  std::vector<LengthBin> bins;
  bins.reserve(arr.size());
  for (size_t i = 0; i < arr.size(); i++) {
    const nlohmann::json &b = arr[i];
    const std::string at = "length bin " + std::to_string(i) + ": ";
    if (!b.is_array() || b.size() != 2)
      throw std::invalid_argument(
          at + "expected [max_length, threshold], got " + b.dump());
    int mx = std::numeric_limits<int>::max();
    if (!b[0].is_null()) {
      if (!b[0].is_number_integer())
        throw std::invalid_argument(at +
                                    "max_length must be an integer or "
                                    "null, got " +
                                    b[0].dump());
      const int64_t v = b[0].is_number_unsigned()
                            ? static_cast<int64_t>(std::min<uint64_t>(
                                  b[0].get<uint64_t>(), INT64_MAX))
                            : b[0].get<int64_t>();
      if (v < std::numeric_limits<int>::min() ||
          v > std::numeric_limits<int>::max())
        throw std::invalid_argument(at + "max_length " + b[0].dump() +
                                    " is out of range");
      mx = static_cast<int>(v);
    }
    if (!b[1].is_number())
      throw std::invalid_argument(at + "threshold must be a number, got " +
                                  b[1].dump());
    const float thr = b[1].get<float>();
    if (!std::isfinite(thr))
      throw std::invalid_argument(at + "threshold " + b[1].dump() +
                                  " is out of range");
    bins.push_back(LengthBin{mx, thr});
  }
  return bins;
}

bool has_suffix(const std::string &s, const std::string &suffix) {
  return s.size() >= suffix.size() &&
         s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

const char *const kSinglePassSuffix = ".singlepass.json";

bool is_singlepass_sidecar(const std::string &path) {
  return has_suffix(path, kSinglePassSuffix);
}

// The sidecar's `tuned` block, read leniently: a missing or
// mistyped block leaves the defaults (a field read before the bad one stays).
void read_tuned(const nlohmann::json &j, SidecarInfo &s) {
  if (!j.contains("tuned"))
    return;
  try {
    s.tuned_pipelines = j["tuned"].value("pipelines", 0);
    s.tuned_peak_vram_mb =
        j["tuned"].value("peak_vram_mb", s.tuned_peak_vram_mb);
  } catch (const nlohmann::json::exception &) {
  }
}

} // namespace

std::vector<LengthBin> parse_length_bins(const std::string &json) {
  nlohmann::json j;
  try {
    j = nlohmann::json::parse(json);
  } catch (const nlohmann::json::parse_error &e) {
    throw std::invalid_argument(std::string("not valid JSON: ") + e.what());
  }
  return parse_bins(j);
}

std::optional<SidecarInfo> read_sidecar(const std::string &path) {
  std::ifstream f(path);
  if (!f.is_open())
    return std::nullopt;
  SidecarInfo s;
  s.path = path;
  s.dir = dir_of(path);
  try {
    const nlohmann::json j = nlohmann::json::parse(f);
    if (j.contains("score_threshold")) {
      s.has_score_threshold = true;
      s.score_threshold = j["score_threshold"].get<float>();
    }
    // Per-model tuned length-conditional thresholds (written by the export
    // with --thresholds).
    if (j.contains("length_threshold_bins") &&
        j["length_threshold_bins"].is_array())
      s.length_threshold_bins = parse_bins(j["length_threshold_bins"]);
    if (j.contains("length_threshold_bins_gbm") &&
        j["length_threshold_bins_gbm"].is_array())
      s.length_threshold_bins_gbm = parse_bins(j["length_threshold_bins_gbm"]);
    // The rule the GBM bins were tuned under (no gbm_tuning record: stays
    // -1, unchecked).
    if (j.contains("gbm_tuning") && j["gbm_tuning"].is_object()) {
      const auto &gt = j["gbm_tuning"];
      if (gt.contains("auto_gbm_min_len") &&
          gt["auto_gbm_min_len"].is_number_integer())
        s.gbm_tuned_min_len = gt["auto_gbm_min_len"].get<int64_t>();
    }
    // Partial-gene assets deployed next to the engine (`gene-finder deploy`):
    // {"method": "v3", "dir": "<stem>.partial", "bundle_sha256": ...}.
    if (j.contains("partial_genes") && j["partial_genes"].is_object()) {
      const auto &pg = j["partial_genes"];
      s.has_partial_genes = true;
      s.partial_dir = resolve(s.dir, pg.value("dir", std::string()));
      s.partial_sha256 = pg.value("bundle_sha256", std::string());
    }
    read_tuned(j, s);
    if (j.contains("reranker") && j["reranker"].is_string())
      s.reranker_path = resolve(s.dir, j["reranker"].get<std::string>());

    // Engine geometry + files.
    if (j.contains("geometry")) {
      s.has_engine = true;
      const auto &g = j.at("geometry");
      SinglePassGeometry &geo = s.geo;
      geo.halo = g.at("halo").get<int>();
      geo.tile = g.at("tile").get<int>();
      geo.step = g.at("step").get<int>();
      geo.upstream_bp = g.at("upstream_bp").get<int>();
      geo.downstream_bp = g.at("downstream_bp").get<int>();
      geo.orf_head_bp = g.at("orf_head_bp").get<int>();
      geo.orf_tail_bp = g.at("orf_tail_bp").get<int>();
      geo.tower_dim = g.at("tower_dim").get<int>();
      geo.n_features = g.at("n_features").get<int>();
      // default 1: tower present unless flagged off
      geo.use_up = g.value("use_up", 1);
      geo.use_start = g.value("use_start", 1);
      geo.use_end = g.value("use_end", 1);
      geo.use_downstream = g.value("use_downstream", 1);
      geo.fusion_batch = j.value("fusion_batch", 2048);
      geo.pool_heads = j.value("pool_heads", 1);
      geo.fused_up_pool = j.value("fused_up_pool", false) ? 1 : 0;
      // amortized attention pool: written by the exporter for fused engines;
      // absent (non-fused engines) = off
      geo.amortized_pool = j.value("amortized_pool", false) ? 1 : 0;
      // fp16 upstream map with the fused up-pool path (halves the map's HBM
      // traffic; non-fused / downstream gathers stay fp32). The codon-GC
      // features are computed on the GPU (geo.gpu_features default).
      geo.fp16_map = geo.fused_up_pool;
      s.encoder_engine =
          s.dir + j.at("engines").at("encoder").get<std::string>();
      s.fusion_engine = s.dir + j.at("engines").at("fusion").get<std::string>();
      if (geo.fused_up_pool)
        s.pool_const = s.dir + j.at("pool_const").get<std::string>();
      // Optional segment-masked encoder (sidecar capability "encoder_masked",
      // written by the exporter only after a bit-exactness check against the
      // plain encoder).
      if (j.contains("encoder_masked")) {
        const auto &m = j.at("encoder_masked");
        s.has_masked_encoder = true;
        s.masked_engine = s.dir + m.at("engine").get<std::string>();
        s.masked_sentinel = m.value("sentinel", 7);
        s.masked_gap = m.value("gap", 64);
        s.masked_max_window = m.value("max_window", 2048);
      }
      // Optional fused narrow encoder (sidecar capability "encoder_fused",
      // written by the exporter for C = 4 / 8 towers of the standard
      // 3-block geometry): the C++ runs its own kernel instead of the
      // encoder engines (fp32 arithmetic; fidelity checked at export).
      if (j.contains("encoder_fused")) {
        const auto &f = j.at("encoder_fused");
        s.fused_encoder_weights = s.dir + f.at("weights").get<std::string>();
        s.fused_sentinel = f.value("sentinel", 7);
        s.fused_gap = f.value("gap", 48);
      }
      if (j.contains("head_fused"))
        s.fused_head_weights =
            s.dir + j.at("head_fused").at("weights").get<std::string>();
    }
  } catch (const std::bad_alloc &) {
    throw;
  } catch (const std::exception &e) {
    throw std::runtime_error("engine sidecar " + path + ": " + e.what());
  }
  return s;
}

std::string PipelineConfig::validation_error() const {
  auto num = [](double v) {
    std::ostringstream o;
    o << v;
    return o.str();
  };
  if (model_path.empty())
    return "no model path";
  if (min_orf_len < 3)
    return "minimum ORF length must be >= 3, got " + num(min_orf_len);
  if (max_orf_len < min_orf_len)
    return "maximum ORF length (" + num(max_orf_len) +
           ") must be >= the minimum (" + num(min_orf_len) + ")";
  if (!(score_threshold >= 0.0f && score_threshold <= 1.0f))
    return "score threshold must be in [0, 1], got " + num(score_threshold);
  if (!(max_n_fraction >= 0.0f && max_n_fraction <= 1.0f))
    return "max N fraction must be in [0, 1], got " + num(max_n_fraction);
  if (!detects_genetic_code(genetic_code) && !is_genetic_table(genetic_code))
    return "genetic code must be -1 (contig), 0 (file), 4, 11, 15 or 25, got " +
           num(genetic_code);
  if (two_table_scoring && genetic_code != kGeneticCodeContig)
    return "two-table scoring needs genetic code contig (-1)";
  if (post_process.wis_overlap_budget < 0)
    return "WIS overlap budget must be >= 0, got " +
           num(post_process.wis_overlap_budget);
  if (!wis_weight_fn_valid(post_process.wis_weight_fn))
    return "WIS weight must be score_x_length, score or length, got '" +
           post_process.wis_weight_fn + "'";
  return "";
}

PipelineConfig PipelineConfig::from_engine(const std::string &engine_path,
                                           bool *json_loaded) {
  if (!is_singlepass_sidecar(engine_path))
    throw std::invalid_argument("model '" + engine_path +
                                "' is not an engine sidecar "
                                "(<stem>.singlepass.json, written by "
                                "gene-finder deploy)");
  PipelineConfig config;
  config.model_path = engine_path;
  bool loaded = false;
  // The score threshold and the post-processing / re-ranker / partial-gene
  // records (the geometry and engine files are read by the pipeline at
  // init). A malformed sidecar throws; a missing one returns
  // json_loaded = false.
  const auto info = read_sidecar(engine_path);
  if (info) {
    const SidecarInfo &s = *info;
    if (s.has_score_threshold)
      config.score_threshold = s.score_threshold;
    config.tuned_pipelines = s.tuned_pipelines;
    config.tuned_peak_vram_mb = s.tuned_peak_vram_mb;
    // Use the sidecar's tuned bins, so no bins need to be passed by hand.
    if (!s.length_threshold_bins.empty()) {
      config.post_process.length_threshold_bins = s.length_threshold_bins;
      config.post_process.length_threshold_enabled = true;
    }
    // GBM-tuned length thresholds of the re-ranker (mirrors the Python
    // auto-load, inference/pipeline.py _load_threshold_sidecar).
    if (!s.length_threshold_bins_gbm.empty())
      config.post_process.length_threshold_bins_gbm =
          s.length_threshold_bins_gbm;
    config.gbm_tuned_min_len = s.gbm_tuned_min_len;
    // Partial-gene assets: recorded only; --partial-genes enables them.
    if (s.has_partial_genes) {
      config.partial_assets_dir = s.partial_dir;
      config.partial_assets_sidecar_dir = s.partial_dir;
      config.partial_assets_sha256 = s.partial_sha256;
    }
    // The re-ranker (`gene-finder deploy` copies the .bin next to the
    // engine). A configured re-ranker that does not open is reported: the
    // run goes on without it (base thresholds), a lower-F1 configuration.
    if (!s.reranker_path.empty()) {
      std::ifstream rf(s.reranker_path);
      if (rf.good()) {
        config.gbm_reranker_enabled = true;
        config.gbm_reranker_path = s.reranker_path;
      } else {
        detail::log_warn(
            "the sidecar ", engine_path, " names the re-ranker ",
            s.reranker_path,
            ", which cannot be opened; running WITHOUT the re-ranker (base "
            "length thresholds, lower F1). Re-deploy (gene-finder deploy) "
            "or restore the file.");
      }
    }
    loaded = true;
  }
  if (json_loaded)
    *json_loaded = loaded;
  return config;
}

std::string
PipelineConfig::default_partial_assets_dir(const PipelineConfig &loaded,
                                           const std::string &engine) {
  if (!loaded.partial_assets_dir.empty())
    return loaded.partial_assets_dir;
  std::string stem = engine;
  const std::string sfx(kSinglePassSuffix);
  if (stem.size() > sfx.size() && has_suffix(stem, sfx))
    stem.resize(stem.size() - sfx.size());
  const std::string dir = stem + ".partial";
  std::ifstream probe(dir + "/v3_bundle.json");
  return probe.good() ? dir : std::string();
}

void PipelineConfig::merge_sidecar(const PipelineConfig &loaded,
                                   bool json_loaded,
                                   const SidecarOverrides &cli) {
  model_path = loaded.model_path;
  tuned_pipelines = loaded.tuned_pipelines;
  tuned_peak_vram_mb = loaded.tuned_peak_vram_mb;
  // the sidecar's partial_genes record (dir + sha256) for partial::prepare;
  // inert unless --partial-genes
  partial_assets_dir = loaded.partial_assets_dir;
  partial_assets_sidecar_dir = loaded.partial_assets_sidecar_dir;
  partial_assets_sha256 = loaded.partial_assets_sha256;
  if (!json_loaded)
    return;
  if (!cli.threshold)
    score_threshold = loaded.score_threshold;
  // The tuned length-threshold bins (+ the GBM-tuned bins and their rule),
  // unless --length-bins replaced them.
  if (!cli.length_bins && !loaded.post_process.length_threshold_bins.empty()) {
    post_process.length_threshold_bins =
        loaded.post_process.length_threshold_bins;
    post_process.length_threshold_bins_gbm =
        loaded.post_process.length_threshold_bins_gbm;
    gbm_tuned_min_len = loaded.gbm_tuned_min_len;
    // --length-threshold / --no-length-threshold win over the sidecar (which
    // always enables the gate when it has bins).
    if (!cli.length_threshold)
      post_process.length_threshold_enabled =
          loaded.post_process.length_threshold_enabled;
  }
  // The re-ranker, unless --no-gbm turns it off; the
  // pipeline then keeps the base (no-GBM) length thresholds.
  if (!cli.no_reranker && loaded.gbm_reranker_enabled &&
      !loaded.gbm_reranker_path.empty()) {
    gbm_reranker_enabled = true;
    gbm_reranker_path = loaded.gbm_reranker_path;
  }
}

} // namespace dgf
