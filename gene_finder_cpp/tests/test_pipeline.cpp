#include <algorithm>
#include <array>
#include <cctype>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "dgf/pipeline.hpp"
#include "dgf/single_pass.hpp"
#include "test_gpu.hpp"
#include "test_tmp.hpp"

using namespace dgf;
namespace fs = std::filesystem;

// Engine tests share a temp directory.
class PipelineTest : public ::testing::Test {
protected:
  dgf_test::TempDir temp_dir;
};

// Engine tests: $DGF_TEST_SP_ENGINE (a deployed *.singlepass.json; default the
// -DDGF_TEST_SP_ENGINE=... CMake variable, else the lean_cl1_edge engine
// deployed for this GPU). Without one the tests are skipped (ctest reports
// them as skipped).

#ifdef DGF_WITH_TENSORRT
namespace {
#ifndef DGF_TEST_SP_ENGINE_DEFAULT
#define DGF_TEST_SP_ENGINE_DEFAULT ""
#endif
#ifndef DGF_REPO_DIR
#define DGF_REPO_DIR ""
#endif
// The production engine deployed for this GPU (`gene-finder deploy`):
// <repo>/outputs/rt_engines/<gpu key>_trt*/lean_cl1_edge/
// lean_cl1_edge.singlepass.json, the key built as deploy.gpu_info does
// (name with non-alphanumeric runs as '_', then _sm<major><minor>). The last
// TensorRT version (sorted) wins. Empty when none is deployed.
std::string deployed_sp_engine() {
  namespace fs = std::filesystem;
  const fs::path root = fs::path(DGF_REPO_DIR) / "outputs" / "rt_engines";
  cudaDeviceProp prop{};
  std::error_code ec;
  if (!*DGF_REPO_DIR || !fs::is_directory(root, ec) ||
      cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
    (void)cudaGetLastError();
    return "";
  }
  std::string key;
  for (const char *c = prop.name; *c; ++c) {
    const bool an = std::isalnum(static_cast<unsigned char>(*c));
    if (an)
      key += *c;
    else if (!key.empty() && key.back() != '_')
      key += '_';
  }
  while (!key.empty() && key.back() == '_')
    key.pop_back();
  key +=
      "_sm" + std::to_string(prop.major) + std::to_string(prop.minor) + "_trt";
  std::vector<std::string> found;
  for (const auto &d : fs::directory_iterator(root, ec)) {
    const std::string dn = d.path().filename().string();
    const fs::path sc =
        d.path() / "lean_cl1_edge" / "lean_cl1_edge.singlepass.json";
    if (dn.rfind(key, 0) == 0 && fs::is_regular_file(sc, ec))
      found.push_back(sc.string());
  }
  std::sort(found.begin(), found.end());
  return found.empty() ? "" : found.back();
}

// $DGF_TEST_SP_ENGINE, else the CMake default compiled in, else the deployed
// production engine; null when none is available (a configured path that does
// not exist is reported and skipped).
const char *sp_engine() {
  const char *p = std::getenv("DGF_TEST_SP_ENGINE");
  if (!p)
    p = DGF_TEST_SP_ENGINE_DEFAULT;
  if (*p) {
    if (std::ifstream(p).good())
      return p;
    std::fprintf(stderr, "DGF_TEST_SP_ENGINE=%s does not exist\n", p);
    return nullptr;
  }
  static const std::string deployed = deployed_sp_engine();
  return deployed.empty() ? nullptr : deployed.c_str();
}

// A random-ish 120 kb contig (thousands of candidate ORFs) + a short one with
// N runs.
std::string write_big_fasta(const std::string &dir) {
  const std::string path = dir + "/big.fasta";
  std::ofstream f(path);
  uint32_t x = 12345u;
  auto next = [&] {
    x = x * 1664525u + 1013904223u;
    return "ACGT"[(x >> 24) & 3];
  };
  f << ">big1\n";
  for (int i = 0; i < 120000; ++i) {
    f << next();
    if (i % 80 == 79)
      f << "\n";
  }
  f << "\n>small2\n";
  for (int i = 0; i < 6000; ++i)
    f << ((i / 500) % 3 == 1 && i % 500 < 40 ? 'N' : next());
  f << "\n";
  return path;
}

} // namespace

// Single-pass smoke test: a deployed sidecar loads, scores and calls genes.
TEST_F(PipelineTest, SinglePassSmoke) {
  const char *sidecar = sp_engine();
  if (!sidecar)
    GTEST_SKIP() << "DGF_TEST_SP_ENGINE not set (a *.singlepass.json) and no "
                    "lean_cl1_edge engine deployed for this GPU under "
                    "outputs/rt_engines/";
  const std::string fasta = write_big_fasta(temp_dir.path());
  bool ok = false;
  PipelineConfig cfg = PipelineConfig::from_engine(sidecar, &ok);
  ASSERT_TRUE(ok);
  cfg.model_path = sidecar;
  InferencePipeline pipeline(cfg);
  ASSERT_TRUE(pipeline.is_ready());
  const auto raw = pipeline.predict(fasta, false);
  ASSERT_GT(raw.size(), 100u);
  for (const auto &p : raw) {
    EXPECT_GE(p.score, 0.0f);
    EXPECT_LE(p.score, 1.0f);
    EXPECT_LT(p.start, p.stop);
  }
  const auto calls = pipeline.predict(fasta, true);
  EXPECT_LE(calls.size(), raw.size());
  // the same input twice: identical output
  const auto again = pipeline.predict(fasta, true);
  ASSERT_EQ(again.size(), calls.size());
  for (size_t i = 0; i < calls.size(); ++i) {
    EXPECT_EQ(again[i].start, calls[i].start);
    EXPECT_EQ(again[i].score, calls[i].score);
  }
}

// Opt-in (DGF_GPU_TESTS=1 + a single-pass sidecar): the staged canonical sort
// hands the scorer every candidate once, in (contig, strand -1 before +1, stop,
// start) order. Read back through DGF_DUMP_SCORES (one line per scored
// candidate, in scoring order) on a fragmented input (many contigs, N runs).
TEST_F(PipelineTest, CanonicalCandidateOrder) {
  const char *opt = std::getenv("DGF_GPU_TESTS");
  if (!opt || std::string(opt) != "1")
    GTEST_SKIP() << "opt-in: set DGF_GPU_TESTS=1";
  const char *sidecar = sp_engine();
  if (!sidecar)
    GTEST_SKIP() << "no single-pass sidecar (DGF_TEST_SP_ENGINE)";
  const std::string fasta = temp_dir.file("frag.fasta");
  {
    std::ofstream f(fasta);
    std::mt19937 rng(99);
    std::uniform_int_distribution<int> base(0, 3), len(200, 6000);
    for (int i = 0; i < 400; ++i) {
      std::string s(len(rng), 'A');
      for (auto &c : s)
        c = "ACGT"[base(rng)];
      if (i % 5 == 0)
        for (size_t k = s.size() / 2; k < s.size() / 2 + 20; ++k)
          s[k] = 'N';
      f << ">c" << i << "\n" << s << "\n";
    }
  }
  const std::string dump = temp_dir.file("scores.txt");
  bool ok = false;
  PipelineConfig cfg = PipelineConfig::from_engine(sidecar, &ok);
  ASSERT_TRUE(ok);
  cfg.model_path = sidecar;
  cfg.genetic_code = 11;
  setenv("DGF_DUMP_SCORES", dump.c_str(), 1);
  {
    InferencePipeline pipeline(cfg);
    ASSERT_TRUE(pipeline.is_ready());
    (void)pipeline.predict(fasta, false);
  }
  unsetenv("DGF_DUMP_SCORES");
  std::ifstream in(dump);
  using Key = std::tuple<int64_t, int, int64_t, int64_t>;
  std::vector<Key> keys;
  int64_t sid, start, stop;
  int strand;
  std::string score;
  while (in >> sid >> start >> stop >> strand >> score)
    keys.emplace_back(sid, strand < 0 ? 0 : 1, stop, start);
  ASSERT_GT(keys.size(), 1000u);
  size_t bad = 0;
  for (size_t i = 1; i < keys.size(); ++i)
    bad += !(keys[i - 1] < keys[i]); // ordered, no duplicate key
  EXPECT_EQ(bad, 0u) << "of " << keys.size() << " candidates";
}
#endif

// process_batch splits a batch over INT32_MAX bases into runs of whole
// contigs (the candidate stage's int32 coordinates); no data needed.
TEST(SplitBatchRuns, CrossesInt32) {
  const int64_t lim = INT32_MAX;
  using Runs = std::vector<std::pair<size_t, size_t>>;
  // fits: one run (normal inputs take the unsplit path)
  EXPECT_EQ(split_batch_runs({100, 200, 300}, lim), (Runs{{0, 3}}));
  EXPECT_EQ(split_batch_runs({}, lim), (Runs{{0, 0}}));
  // 2.5 Gbp of 500 Mbp contigs: 4 + 1 (4 x 500 M = 2.0 G <= 2^31 - 1)
  const std::vector<size_t> big(5, 500000000);
  EXPECT_EQ(split_batch_runs(big, lim), (Runs{{0, 4}, {4, 5}}));
  // a run ends exactly at the limit
  EXPECT_EQ(split_batch_runs({static_cast<size_t>(lim) - 10, 10, 1}, lim),
            (Runs{{0, 2}, {2, 3}}));
  // every run fits, runs are contiguous and cover all contigs
  std::vector<size_t> mixed;
  for (int i = 0; i < 40; ++i)
    mixed.push_back(static_cast<size_t>(97000000 + 1234567 * (i % 7)));
  const auto runs = split_batch_runs(mixed, lim);
  ASSERT_GT(runs.size(), 1u);
  size_t next = 0;
  for (const auto &[a, b] : runs) {
    EXPECT_EQ(a, next);
    EXPECT_LT(a, b);
    int64_t tot = 0;
    for (size_t i = a; i < b; ++i)
      tot += static_cast<int64_t>(mixed[i]);
    EXPECT_LE(tot, lim);
    next = b;
  }
  EXPECT_EQ(next, mixed.size());
  // one contig longer than the coordinate space: refused, not dropped
  EXPECT_THROW(split_batch_runs({10, static_cast<size_t>(lim) + 1}, lim),
               std::length_error);
  // a small limit, as DGF_MAX_BATCH_BP sets for diagnostics
  EXPECT_EQ(split_batch_runs({5, 5, 5, 5, 5}, 10),
            (Runs{{0, 2}, {2, 4}, {4, 5}}));
}

// The parallel encoder's piece split (SinglePassScorer::run_parallel): windows
// larger than a worker's memory and a leading equal cost share stay on the
// calling thread, the rest go to the workers in contiguous cost-balanced
// chunks; every piece is placed exactly once, in order.
TEST(PartitionByCost, SplitsPiecesByCost) {
  using P = std::array<int, 4>;
  // halo 10, worker windows <= 100 bp; pieces = their own contigs
  // (window = length): one 500 bp piece, then six 50 bp pieces.
  std::vector<P> small{{0, 500, 0, 500}};
  for (int k = 1; k <= 6; ++k)
    small.push_back({k * 1000, k * 1000 + 50, k * 1000, k * 1000 + 50});
  const dgf::EncodePartition p = dgf::partition_by_cost(small, 2, 100, 10);
  // costs: 20500 + 6 x 20050 = 140800, a third 46933: the big piece and the
  // first two small ones (60600) on this thread; the other four split 2 / 2
  EXPECT_EQ(p.mine, (std::vector<P>{small[0], small[1], small[2]}));
  EXPECT_EQ(p.wsmall, std::vector<P>(small.begin() + 1, small.end()));
  EXPECT_EQ(p.cut, (std::vector<size_t>{2, 4, 6}));

  // the halo-clipped window decides: a 95 bp piece inside a longer contig
  // has a 115 bp window -> this thread
  const dgf::EncodePartition h =
      dgf::partition_by_cost({{100, 195, 0, 1000}}, 1, 100, 10);
  EXPECT_EQ(h.mine.size(), 1u);
  EXPECT_TRUE(h.wsmall.empty());
  EXPECT_EQ(h.cut, (std::vector<size_t>{0, 0}));

  // nothing to place
  const dgf::EncodePartition e = dgf::partition_by_cost({}, 3, 100, 10);
  EXPECT_TRUE(e.mine.empty());
  EXPECT_EQ(e.cut, (std::vector<size_t>{0, 0, 0, 0}));

  // invariants on random sets: worker chunks are contiguous, monotone and
  // cover wsmall after this thread's leading share; this thread's pieces are
  // the oversized ones (input order) followed by that leading share
  std::mt19937 rng(7);
  for (int it = 0; it < 200; ++it) {
    const int n = static_cast<int>(rng() % 40), nwk = 1 + rng() % 6;
    std::vector<P> s;
    int pos = 0;
    for (int k = 0; k < n; ++k) {
      const int len = 1 + static_cast<int>(rng() % 300);
      s.push_back({pos, pos + len, pos, pos + len});
      pos += len + 1;
    }
    const dgf::EncodePartition q = dgf::partition_by_cost(s, nwk, 150, 5);
    ASSERT_EQ(q.cut.size(), static_cast<size_t>(nwk) + 1);
    EXPECT_EQ(q.cut.back(), q.wsmall.size());
    for (size_t w = 0; w + 1 < q.cut.size(); ++w)
      EXPECT_LE(q.cut[w], q.cut[w + 1]);
    std::vector<P> big, fit;
    for (const P &pc : s)
      (pc[1] - pc[0] > 150 ? big : fit).push_back(pc);
    EXPECT_EQ(q.wsmall, fit);
    std::vector<P> want = big;
    want.insert(want.end(), fit.begin(), fit.begin() + q.cut[0]);
    EXPECT_EQ(q.mine, want);
  }
}

// Single-pass geometry is validated before any CUDA work: a
// step or fusion_batch <= 0 would loop forever, other values misread windows.
TEST(SinglePassGeometryTest, RejectsInconsistentValues) {
  dgf::SinglePassGeometry ok;
  ok.halo = 10;
  ok.tile = 100;
  ok.step = 80;
  ok.upstream_bp = 60;
  ok.downstream_bp = 0;
  ok.orf_head_bp = 60;
  ok.orf_tail_bp = 60;
  ok.tower_dim = 32;
  ok.n_features = 4;
  EXPECT_NO_THROW(dgf::validate_geometry(ok));
  auto expect_bad = [&](auto mutate) {
    dgf::SinglePassGeometry g = ok;
    mutate(g);
    EXPECT_THROW(dgf::validate_geometry(g), std::invalid_argument);
    // the scorer refuses it before loading engines or touching the GPU
    EXPECT_THROW(dgf::SinglePassScorer("missing.enc", "missing.fus", g),
                 std::invalid_argument);
  };
  expect_bad([](auto &g) { g.step = 0; });
  expect_bad([](auto &g) { g.step = 79; });
  expect_bad([](auto &g) { g.tile = 0; });
  expect_bad([](auto &g) { g.halo = -1; });
  expect_bad([](auto &g) { g.fusion_batch = 0; });
  expect_bad([](auto &g) { g.tower_dim = 0; });
  expect_bad([](auto &g) { g.upstream_bp = -1; });
  expect_bad([](auto &g) { g.orf_tail_bp = -5; });
  expect_bad([](auto &g) { g.n_features = 3; });
  expect_bad([](auto &g) { g.use_up = 2; });
  expect_bad([](auto &g) {
    g.fused_up_pool = 1;
    g.pool_heads = 3;
  });
}

// DeferEngines: the engines a fused kernel would replace are not opened by the
// constructor; finish_init() loads those still needed -- here both, as no
// fused kernel was set up, so the missing files surface there.
TEST(SinglePassDeferTest, EnginesLoadOnlyWhenNeeded) {
  DGF_REQUIRE_GPU();
  dgf::SinglePassGeometry g;
  g.halo = 64;
  g.tile = 1024;
  g.step = 896;
  g.upstream_bp = 16;
  g.downstream_bp = 0;
  g.orf_head_bp = 8;
  g.orf_tail_bp = 0;
  g.tower_dim = 4;
  g.n_features = 4;
  g.use_end = 0;
  g.use_downstream = 0;
  g.pool_heads = 4;
  g.fused_up_pool = 1;
  g.amortized_pool = 1;
  g.fp16_map = 1;
  EXPECT_THROW(dgf::SinglePassScorer("missing.enc", "missing.fus", g),
               std::runtime_error);
  dgf::DeferEngines both;
  both.encoder = true;
  both.fusion = true;
  dgf::SinglePassScorer sp("missing.enc", "missing.fus", g, 0,
                           dgf::kSinglePassMapBudgetBytes, both);
  EXPECT_THROW(sp.finish_init(), std::runtime_error);
  // a second call has nothing left to load
  EXPECT_NO_THROW(sp.finish_init());
}
