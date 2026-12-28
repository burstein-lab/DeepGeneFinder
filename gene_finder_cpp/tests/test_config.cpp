// PipelineConfig::from_engine / the single-pass sidecar parser (src/config.cpp)
// and validation_error(). CPU only.
#include "dgf/config.hpp"
#include "dgf/cuda_utils.hpp"
#include "dgf/env.hpp"
#include "dgf/types.hpp"
#include "sidecar.hpp"
#include "test_tmp.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

using dgf::PipelineConfig;

namespace {
dgf_test::TempFile write_sidecar(const std::string &json) {
  dgf_test::TempFile p(".singlepass.json");
  std::ofstream(p.path()) << json;
  return p;
}
} // namespace

TEST(Sidecar, MissingFileIsNotLoaded) {
  bool ok = true;
  const auto c =
      PipelineConfig::from_engine("/nonexistent/x.singlepass.json", &ok);
  EXPECT_FALSE(ok);
  EXPECT_EQ(c.model_path, "/nonexistent/x.singlepass.json");
}

// Only an engine sidecar is a model.
TEST(Sidecar, NonSidecarPathIsRefused) {
  for (const char *p : {"d/m.engine", "d/m.json", "d/m.onnx"})
    EXPECT_THROW(PipelineConfig::from_engine(p), std::invalid_argument) << p;
}

TEST(Sidecar, ReadsPostProcessingRecords) {
  const auto p = write_sidecar(R"({"score_threshold": 0.3,
    "length_threshold_bins": [[150, 0.8], [null, 0.2]],
    "length_threshold_bins_gbm": [[150, 0.5], [null, 0.1]],
    "gbm_tuning": {"auto_gbm_min_len": 100000, "coding_reverse_offset": 0},
    "partial_genes": {"dir": "m.partial", "bundle_sha256": "abc"}})");
  bool ok = false;
  const auto c = PipelineConfig::from_engine(p, &ok);
  ASSERT_TRUE(ok);
  EXPECT_FLOAT_EQ(c.score_threshold, 0.3f);
  ASSERT_EQ(c.post_process.length_threshold_bins.size(), 2u);
  EXPECT_EQ(c.post_process.length_threshold_bins[1].max_length,
            std::numeric_limits<int>::max());
  EXPECT_TRUE(c.post_process.length_threshold_enabled);
  EXPECT_EQ(c.post_process.length_threshold_bins_gbm.size(), 2u);
  EXPECT_EQ(c.gbm_tuned_min_len, 100000);
  const std::string dir = p.path().substr(0, p.path().find_last_of('/') + 1);
  EXPECT_EQ(c.partial_assets_dir, dir + "m.partial");
  EXPECT_EQ(c.partial_assets_sha256, "abc");
  EXPECT_FALSE(c.gbm_reranker_enabled && !c.gbm_reranker_path.empty());
}

TEST(Sidecar, MissingRerankerBinIsDropped) {
  const auto p = write_sidecar(R"({"reranker": "missing.bin",
    "length_threshold_bins_gbm": [[null, 0.1]]})");
  bool ok = false;
  const auto c = PipelineConfig::from_engine(p, &ok);
  ASSERT_TRUE(ok);
  EXPECT_EQ(c.gbm_tuned_min_len, -1);       // no gbm_tuning record: unchecked
  EXPECT_TRUE(c.gbm_reranker_path.empty()); // the .bin does not open
}

// A malformed sidecar is an error naming the file.
TEST(Sidecar, MalformedThrowsWithReason) {
  for (const char *bad :
       {R"({"length_threshold_bins": [["x", 0.8]]})", R"({"score_threshold": )",
        R"({"geometry": {"halo": 1}})", R"({"score_threshold": "high"})"}) {
    const auto p = write_sidecar(bad);
    try {
      PipelineConfig::from_engine(p);
      ADD_FAILURE() << "no error for " << bad;
    } catch (const std::runtime_error &e) {
      EXPECT_NE(std::string(e.what()).find(p), std::string::npos) << e.what();
    }
  }
}

TEST(Sidecar, EngineGeometryAndFiles) {
  const auto p = write_sidecar(R"({
    "geometry": {"halo": 10, "tile": 100, "step": 80, "upstream_bp": 60,
                 "downstream_bp": 0, "orf_head_bp": 60, "orf_tail_bp": 30,
                 "tower_dim": 32, "n_features": 4, "use_downstream": 0},
    "engines": {"encoder": "e.engine", "fusion": "f.engine"},
    "fusion_batch": 1024, "pool_heads": 4, "fused_up_pool": true,
    "amortized_pool": true, "pool_const": "pc.bin",
    "encoder_masked": {"engine": "m.engine", "gap": 32}})");
  const auto s = dgf::read_sidecar(p);
  ASSERT_TRUE(s.has_value());
  ASSERT_TRUE(s->has_engine);
  EXPECT_EQ(s->geo.tile, 100);
  EXPECT_EQ(s->geo.use_downstream, 0);
  EXPECT_EQ(s->geo.fusion_batch, 1024);
  EXPECT_EQ(s->geo.pool_heads, 4);
  EXPECT_EQ(s->geo.fp16_map, 1);
  EXPECT_EQ(s->encoder_engine, s->dir + "e.engine");
  EXPECT_EQ(s->pool_const, s->dir + "pc.bin");
  EXPECT_TRUE(s->has_masked_encoder);
  EXPECT_EQ(s->masked_gap, 32);
  EXPECT_EQ(s->masked_sentinel, 7);
}

TEST(ValidationError, NamesTheField) {
  PipelineConfig c;
  c.model_path = "m";
  EXPECT_EQ(c.validation_error(), "");
  c.score_threshold = 1.5f;
  EXPECT_NE(c.validation_error().find("score threshold"), std::string::npos);
  c.score_threshold = 0.5f;
  c.max_n_fraction = 2.0f;
  EXPECT_NE(c.validation_error().find("N fraction"), std::string::npos);
  c.max_n_fraction = 0.1f;
  c.post_process.wis_weight_fn = "foo";
  EXPECT_NE(c.validation_error().find("WIS weight"), std::string::npos);
  c.post_process.wis_weight_fn = "score";
  c.post_process.wis_overlap_budget = -1;
  EXPECT_NE(c.validation_error().find("overlap budget"), std::string::npos);
  EXPECT_FALSE(c.validate());
}

TEST(PipelineConfigTest, Validation) {
  PipelineConfig config;
  config.model_path = "model.engine";
  EXPECT_TRUE(config.validate());
  config.model_path = ""; // no model
  EXPECT_FALSE(config.validate());
  config.model_path = "model.engine";
  config.min_orf_len = 1000; // min > max ORF length
  config.max_orf_len = 100;
  EXPECT_FALSE(config.validate());
}

// -1 (contig) and 0 (file) detect the table, as in Python; the prokaryote
// tables 4, 11, 15, 25 validate; 1 (standard nuclear), 2/13 (mitochondrial), 12
// (yeast nuclear) do not.
TEST(PipelineConfigTest, GeneticCodeValidation) {
  PipelineConfig config;
  config.model_path = "model.engine";
  EXPECT_EQ(config.genetic_code, dgf::kGeneticCodeContig); // the default
  for (int table : {-1, 0, 4, 11, 15, 25}) {
    config.genetic_code = table;
    EXPECT_TRUE(config.validate()) << "table " << table << " should validate";
  }
  config.genetic_code = dgf::kGeneticCodeFile;
  config.two_table_scoring = true; // needs a table per contig
  EXPECT_FALSE(config.validate());
  config.genetic_code = dgf::kGeneticCodeContig;
  EXPECT_TRUE(config.validate());
  config.two_table_scoring = false;
  for (int table : {1, 2, 12, 13, -2}) {
    config.genetic_code = table;
    EXPECT_FALSE(config.validate())
        << "table " << table << " should NOT validate";
  }
}

// The scalar score gate is bypassed whenever the length-conditional gate is on
// -- the two never stack (Python pipeline.py's `effective_threshold`).
TEST(PipelineConfigTest, EffectiveScoreGateBypassedUnderLengthThresholds) {
  PipelineConfig config;
  config.score_threshold = 0.5f;
  config.post_process.length_threshold_enabled = true;
  EXPECT_FLOAT_EQ(config.effective_score_gate(), 0.0f)
      << "length-conditional bins must be the only score gate";
  config.post_process.length_threshold_enabled = false;
  EXPECT_FLOAT_EQ(config.effective_score_gate(), 0.5f)
      << "without the length gate the scalar threshold applies";
}

TEST(PipelineConfigTest, EffectiveScoreGateTracksScoreThreshold) {
  PipelineConfig config;
  config.post_process.length_threshold_enabled = false;
  for (float t : {0.0f, 0.25f, 0.5f, 0.9f}) {
    config.score_threshold = t;
    EXPECT_FLOAT_EQ(config.effective_score_gate(), t);
  }
}

TEST(GenePredictionTest, Length) {
  dgf::GenePrediction pred;
  pred.start = 100;
  pred.stop = 400;
  EXPECT_EQ(pred.length(), 300);
  EXPECT_EQ(pred.aa_length(), 99); // (300 - 3) / 3
}

TEST(GbmTuningRule, MismatchDetection) {
  PipelineConfig c;
  EXPECT_EQ(c.gbm_tuned_min_len, -1); // unknown: never reported
  EXPECT_TRUE(c.gbm_tuning_mismatch().empty());
  c.gbm_tuned_min_len = 100000; // runtime default auto_gbm, 100 kb
  EXPECT_TRUE(c.gbm_tuning_mismatch().empty());
  c.auto_gbm_min_len = 50000;
  EXPECT_FALSE(c.gbm_tuning_mismatch().empty());
  c.auto_gbm_min_len = 100000;
  c.auto_gbm = false; // re-ranks every contig
  EXPECT_FALSE(c.gbm_tuning_mismatch().empty());
  c.gbm_tuned_min_len = 0; // tuned with every contig re-ranked
  EXPECT_TRUE(c.gbm_tuning_mismatch().empty());
}

TEST(GbmTuningRule, FromSidecar) {
  const auto with = write_sidecar(R"({"score_threshold": 0.5,
    "length_threshold_bins_gbm": [[150, 0.2], [null, 0.1]],
    "gbm_tuning": {"auto_gbm_min_len": 250000, "min_contig": 20000}})");
  const auto without = write_sidecar(R"({"score_threshold": 0.5,
    "length_threshold_bins_gbm": [[150, 0.2], [null, 0.1]]})");
  bool ok = false;
  auto a = PipelineConfig::from_engine(with, &ok);
  EXPECT_TRUE(ok);
  EXPECT_EQ(a.gbm_tuned_min_len, 250000);
  EXPECT_FALSE(a.gbm_tuning_mismatch().empty()); // runtime default 100 kb
  a.auto_gbm_min_len = 250000;
  EXPECT_TRUE(a.gbm_tuning_mismatch().empty());
  auto b = PipelineConfig::from_engine(without, &ok); // no gbm_tuning record
  EXPECT_TRUE(ok);
  EXPECT_EQ(b.gbm_tuned_min_len, -1);
  EXPECT_TRUE(b.gbm_tuning_mismatch().empty());
}

// The sidecar's `tuned` block (dgf_infer --pipelines auto) is read with the
// rest of the sidecar; absent or mistyped keeps the defaults.
TEST(Sidecar, TunedBlock) {
  bool ok = false;
  const auto t = write_sidecar(
      R"({"tuned": {"pipelines": 3, "peak_vram_mb": 900.5, "tile": 8192}})");
  auto c = PipelineConfig::from_engine(t, &ok);
  ASSERT_TRUE(ok);
  EXPECT_EQ(c.tuned_pipelines, 3);
  EXPECT_DOUBLE_EQ(c.tuned_peak_vram_mb, 900.5);
  const auto none = write_sidecar(R"({"score_threshold": 0.5})");
  c = PipelineConfig::from_engine(none, &ok);
  EXPECT_EQ(c.tuned_pipelines, 0);
  EXPECT_DOUBLE_EQ(c.tuned_peak_vram_mb, 2048.0);
  const auto bad = write_sidecar(R"({"tuned": {"pipelines": "many"}})");
  c = PipelineConfig::from_engine(bad, &ok);
  EXPECT_TRUE(ok);
  EXPECT_EQ(c.tuned_pipelines, 0);
  EXPECT_DOUBLE_EQ(c.tuned_peak_vram_mb, 2048.0);
}

TEST(LengthBins, ParseJson) {
  const auto b = dgf::parse_length_bins("[[150, 0.80], [300,0.6],[null,2e-1]]");
  ASSERT_EQ(b.size(), 3u);
  EXPECT_EQ(b[0].max_length, 150);
  EXPECT_FLOAT_EQ(b[0].threshold, 0.80f);
  EXPECT_EQ(b[1].max_length, 300);
  EXPECT_EQ(b[2].max_length, std::numeric_limits<int>::max());
  EXPECT_FLOAT_EQ(b[2].threshold, 0.2f);
  EXPECT_EQ(dgf::parse_length_bins("[[90, 1]]")[0].threshold, 1.0f);
  EXPECT_TRUE(dgf::parse_length_bins("[]").empty());
  EXPECT_TRUE(dgf::parse_length_bins(" [ ] ").empty());
  for (const char *bad :
       {"[[150,0.8]", "[150,0.8]", "[[15x,0.8]]", "[[150,0.8,1]]", "[[150]]",
        "[[150.5,0.8]]", "[[\"150\",0.8]]", "[[150,null]]", "[[150,\"0.8\"]]",
        "[[99999999999,0.8]]", "[[150,1e39]]", "{\"a\": 1}", "",
        "[[150,0.8]]x"})
    EXPECT_THROW(dgf::parse_length_bins(bad), std::invalid_argument) << bad;
}

// merge_sidecar: explicit flag > sidecar > default.
namespace {
PipelineConfig sidecar_loaded() {
  PipelineConfig l;
  l.model_path = "m.singlepass.json";
  l.score_threshold = 0.3f;
  l.post_process.length_threshold_bins = {{150, 0.7f}, {500, 0.4f}};
  l.post_process.length_threshold_bins_gbm = {{500, 0.2f}};
  l.post_process.length_threshold_enabled = true;
  l.gbm_tuned_min_len = 123;
  l.gbm_reranker_enabled = true;
  l.gbm_reranker_path = "m.reranker.bin";
  l.partial_assets_dir = l.partial_assets_sidecar_dir = "m.partial";
  l.partial_assets_sha256 = "abc";
  l.tuned_pipelines = 2;
  l.tuned_peak_vram_mb = 512.0;
  return l;
}
} // namespace

TEST(MergeSidecar, SidecarBeatsDefault) {
  PipelineConfig c;
  c.post_process.length_threshold_enabled = false;
  c.merge_sidecar(sidecar_loaded(), true, {});
  EXPECT_EQ(c.model_path, "m.singlepass.json");
  EXPECT_FLOAT_EQ(c.score_threshold, 0.3f);
  ASSERT_EQ(c.post_process.length_threshold_bins.size(), 2u);
  EXPECT_EQ(c.post_process.length_threshold_bins[1].max_length, 500);
  ASSERT_EQ(c.post_process.length_threshold_bins_gbm.size(), 1u);
  EXPECT_TRUE(c.post_process.length_threshold_enabled);
  EXPECT_EQ(c.gbm_tuned_min_len, 123);
  EXPECT_TRUE(c.gbm_reranker_enabled);
  EXPECT_EQ(c.gbm_reranker_path, "m.reranker.bin");
  EXPECT_EQ(c.partial_assets_dir, "m.partial");
  EXPECT_EQ(c.partial_assets_sidecar_dir, "m.partial");
  EXPECT_EQ(c.partial_assets_sha256, "abc");
  EXPECT_EQ(c.tuned_pipelines, 2);
  EXPECT_DOUBLE_EQ(c.tuned_peak_vram_mb, 512.0);
}

TEST(MergeSidecar, FlagsBeatSidecar) {
  PipelineConfig c;
  c.score_threshold = 0.9f;
  c.post_process.length_threshold_bins = {{90, 0.1f}};
  c.post_process.length_threshold_enabled = false;
  dgf::SidecarOverrides o;
  o.threshold = o.length_threshold = o.no_reranker = true;
  c.merge_sidecar(sidecar_loaded(), true, o);
  EXPECT_FLOAT_EQ(c.score_threshold, 0.9f);
  // the sidecar's bins still come in (no --length-bins), the gate stays off
  EXPECT_EQ(c.post_process.length_threshold_bins.size(), 2u);
  EXPECT_FALSE(c.post_process.length_threshold_enabled);
  EXPECT_TRUE(c.gbm_reranker_path.empty()); // no re-ranker

  PipelineConfig d;
  d.post_process.length_threshold_bins = {{90, 0.1f}};
  dgf::SidecarOverrides bins;
  bins.length_bins = true;
  d.merge_sidecar(sidecar_loaded(), true, bins);
  ASSERT_EQ(d.post_process.length_threshold_bins.size(), 1u);
  EXPECT_EQ(d.post_process.length_threshold_bins[0].max_length, 90);
  EXPECT_TRUE(d.post_process.length_threshold_bins_gbm.empty());
  EXPECT_EQ(d.gbm_tuned_min_len, -1);
  EXPECT_TRUE(d.gbm_reranker_enabled); // --length-bins keeps the re-ranker
}

TEST(MergeSidecar, NotLoadedKeepsDefaults) {
  const PipelineConfig def;
  PipelineConfig c;
  c.merge_sidecar(sidecar_loaded(), false, {});
  EXPECT_EQ(c.model_path, "m.singlepass.json"); // always from from_engine
  EXPECT_EQ(c.tuned_pipelines, 2);
  EXPECT_FLOAT_EQ(c.score_threshold, def.score_threshold);
  EXPECT_EQ(c.post_process.length_threshold_bins.size(),
            def.post_process.length_threshold_bins.size());
  EXPECT_TRUE(c.gbm_reranker_path.empty()); // no re-ranker
  EXPECT_EQ(c.gbm_tuned_min_len, -1);
}

// Numeric DGF_* knobs: unset / empty = default; otherwise a whole decimal
// integer in range, else an error naming the knob.
TEST(Env, Int64KnobIsStrict) {
  const char *k = "DGF_TEST_ENV_INT64";
  unsetenv(k);
  EXPECT_EQ(dgf::env_int64(k, 7, 0, 100), 7);
  setenv(k, "", 1);
  EXPECT_EQ(dgf::env_int64(k, 7, 0, 100), 7);
  setenv(k, "42", 1);
  EXPECT_EQ(dgf::env_int64(k, 7, 0, 100), 42);
  setenv(k, "0", 1);
  EXPECT_EQ(dgf::env_int64(k, 7, 0, 100), 0);
  setenv(k, "9000000000", 1);
  EXPECT_EQ(dgf::env_int64(k, 7, 0, INT64_MAX), 9000000000LL);
  for (const char *bad :
       {"-1", "101", "abc", "12x", " ", "1e3", "99999999999999999999"}) {
    setenv(k, bad, 1);
    try {
      dgf::env_int64(k, 7, 0, 100);
      ADD_FAILURE() << "accepted '" << bad << "'";
    } catch (const std::invalid_argument &e) {
      EXPECT_NE(std::string(e.what()).find(k), std::string::npos);
    }
  }
  unsetenv(k);
}

TEST(CudaUtils, GridBlocksIsCeilDiv) {
  EXPECT_EQ(dgf::grid_blocks(0), 0u);
  EXPECT_EQ(dgf::grid_blocks(1), 1u);
  EXPECT_EQ(dgf::grid_blocks(256), 1u);
  EXPECT_EQ(dgf::grid_blocks(257), 2u);
  EXPECT_EQ(dgf::grid_blocks(int64_t{1} << 33), (1u << 25));
  EXPECT_EQ(dgf::grid_blocks(size_t{1000}, 128), 8u);
}
