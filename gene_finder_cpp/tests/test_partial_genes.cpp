// Unit tests for the partial-gene module (include/dgf/partial_genes.hpp).
//
// The golden records (tests/data/v3_golden.jsonl + .fa) were produced by the
// Python reference gene_finder.inference.post_processing.partial_genes
// (tests/data/make_v3_golden.py) for the shipped lean_cl1_edge bundle, from
// that engine's raw rows of real metagenome-assembly contigs, under table 11
// and 4, free and lock mode, forced re-rank lock, lock_min_len 0 and a
// non-default tp3 / dc. Features must match exactly, probabilities within
// 1e-12, calls exactly.
// The assets directory comes from $DGF_PARTIAL_ASSETS (set by ctest from
// -DDGF_PARTIAL_ASSETS_DIR, default models/genemodel/lean_cl1_edge.partial). A
// configured directory that does not load FAILS the tests; without one, or
// with a bundle other than the golden one, the dependent tests skip with a
// loud message (and ctest reports the test as skipped, not passed).

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include <unistd.h>

#include "codon_index.cuh"
#include "dgf/config.hpp"
#include "dgf/output_writer.hpp"
#include "dgf/partial_genes.hpp"
#include "dgf/protein.hpp"
#include "dgf/sequence_encoder.hpp"
#include "open3_gpu.hpp"
#include "test_gpu.hpp"
#include "test_tmp.hpp"

using namespace dgf;
using json = nlohmann::json;

namespace {

std::string assets_dir() {
  const char *e = std::getenv("DGF_PARTIAL_ASSETS");
#ifdef DGF_PARTIAL_ASSETS_DEFAULT
  return e ? e : DGF_PARTIAL_ASSETS_DEFAULT;
#else
  return e ? e : "";
#endif
}

std::string data_dir() {
  std::string f = __FILE__;
  return f.substr(0, f.find_last_of('/')) + "/data";
}

std::string g_bundle_error; // why a configured assets dir did not load

std::shared_ptr<partial::Bundle> bundle() {
  static std::shared_ptr<partial::Bundle> b = [] {
    std::shared_ptr<partial::Bundle> x;
    if (!assets_dir().empty()) {
      try {
        x = partial::Bundle::load(assets_dir());
      } catch (const std::exception &e) {
        g_bundle_error = e.what();
      }
    }
    return x;
  }();
  return b;
}

// A skip is easy to miss (ctest counts a skipping gtest binary as passed
// unless SKIP_REGULAR_EXPRESSION is set, as CMakeLists.txt does): say it on
// stderr too.
#define LOUD_SKIP(msg)                                                         \
  do {                                                                         \
    std::fprintf(stderr, "\n*** test_partial_genes: SKIPPED: %s ***\n\n",      \
                 std::string(msg).c_str());                                    \
    GTEST_SKIP() << (msg);                                                     \
  } while (0)

#define REQUIRE_BUNDLE()                                                       \
  do {                                                                         \
    if (!bundle()) {                                                           \
      if (assets_dir().empty())                                                \
        LOUD_SKIP(                                                             \
            "no partial-gene assets: set DGF_PARTIAL_ASSETS or configure "     \
            "with -DDGF_PARTIAL_ASSETS_DIR=<dir with v3_bundle.json>");        \
      FAIL() << "DGF_PARTIAL_ASSETS=" << assets_dir()                          \
             << " is configured but does not load: " << g_bundle_error;        \
    }                                                                          \
  } while (0)

// The golden records and the pinned tree counts / bins below belong to the
// shipped lean_cl1_edge bundle (sha256 of its v3_bundle.json; regenerate them
// with tests/data/make_v3_golden.py for a new bundle). Another bundle is a
// different fit: those tests skip loudly; the bundle-independent ones run.
constexpr const char *kGoldenBundleSha256 =
    "fa922bb929e8cc0cf75ff724b815f6e0dd8c9999e1310d03478cca4442af369c";

#define REQUIRE_GOLDEN_BUNDLE()                                                \
  do {                                                                         \
    REQUIRE_BUNDLE();                                                          \
    if (bundle()->sha256 != kGoldenBundleSha256)                               \
      LOUD_SKIP("golden records need the lean_cl1_edge bundle (sha256 " +      \
                std::string(kGoldenBundleSha256) + "); DGF_PARTIAL_ASSETS=" +  \
                assets_dir() + " has " + bundle()->sha256);                    \
  } while (0)

// The bundle's base length-threshold bins as engine bins ([edge, thr], last
// bin open-ended), i.e. the sidecar bins of the engine it was fitted on.
std::vector<LengthBin> bundle_bins(const partial::Bundle &b) {
  std::vector<LengthBin> bins;
  for (int i = 0; i < 5; ++i)
    bins.push_back(
        {i < 4 ? b.len_edges[i + 1] : std::numeric_limits<int>::max(),
         static_cast<float>(b.len_thr[i])});
  return bins;
}

std::map<std::string, std::string> read_fasta(const std::string &path) {
  std::map<std::string, std::string> out;
  std::ifstream f(path);
  std::string line, name;
  while (std::getline(f, line)) {
    if (line.empty())
      continue;
    if (line[0] == '>') {
      name = line.substr(1, line.find_first_of(" \t") - 1);
      out[name];
    } else {
      out[name] += line;
    }
  }
  return out;
}

std::vector<partial::RawRow> rows(const json &a) {
  std::vector<partial::RawRow> r;
  for (const auto &x : a)
    r.push_back({x[0].get<int32_t>(), x[1].get<int32_t>(),
                 static_cast<int8_t>(x[2].get<int>()),
                 static_cast<float>(x[3].get<double>())});
  return r;
}

const char *kind_name(uint8_t k) {
  return k == kOpenBoth ? "p53" : k == kOpen5 ? "p5" : k == kOpen3 ? "p3" : "c";
}

} // namespace

// ---------------------------------------------------------------------------
// invalid_argument: dgf_infer goes on without partial genes unless asked for
TEST(PartialGenesPrepare, MissingAssetsAreUnavailableNotFatal) {
  EXPECT_THROW(partial::prepare(dgf::PipelineConfig(), "m.singlepass.json",
                                "/no/such/dir", false, {}),
               std::invalid_argument);
}

TEST(PartialGenesPrepare, DamagedAssetsAreUnavailableNotFatal) {
  const dgf_test::TempDir tmp;
  const std::string dir = tmp;
  std::ofstream(dir + "/v3_bundle.json") << "{\"format\": ";
  std::ofstream(dir + "/v3_hexamer.bin") << "x";
  EXPECT_THROW(partial::prepare(dgf::PipelineConfig(), "m.singlepass.json", dir,
                                false, {}),
               std::invalid_argument);
}

TEST(PartialGenes, CodonSetsPerTable) {
  auto t11 = partial::CodonSets::for_table(11);
  auto t4 = partial::CodonSets::for_table(4);
  auto idx = [](const char *s) {
    return partial::base_code(s[0]) << 4 | partial::base_code(s[1]) << 2 |
           partial::base_code(s[2]);
  };
  EXPECT_TRUE(t11.stop[idx("TGA")]);
  EXPECT_FALSE(t4.stop[idx("TGA")]);
  for (const char *s : {"TAA", "TAG"}) {
    EXPECT_TRUE(t11.stop[idx(s)]);
    EXPECT_TRUE(t4.stop[idx(s)]);
  }
  const auto t15 = partial::CodonSets::for_table(15); // TAG = Gln
  EXPECT_TRUE(t15.stop[idx("TAA")] && t15.stop[idx("TGA")]);
  EXPECT_FALSE(t15.stop[idx("TAG")]);
  for (const char *s : {"ATG", "GTG", "TTG"})
    EXPECT_TRUE(t11.start[idx(s)] && t4.start[idx(s)] && t15.start[idx(s)]);
  EXPECT_FALSE(t11.start[idx("CTG")]);
  EXPECT_THROW(partial::CodonSets::for_table(1), std::invalid_argument);
  EXPECT_EQ(partial::base_code('N'), 4);
  EXPECT_EQ(partial::base_code('g'), 2);
}

TEST(PartialGenes, EnumerateOpen3MatchesReferenceScan) {
  // + strand frame 0: ...TAA (stop) then ATG at 6 and GTG at 9, reaching the
  // 3' edge with no further stop; contig length 102 (frame-0 edge = 102).
  std::string s = "CCCTAAATGGTG";
  while (s.size() < 102)
    s += "GCC";
  auto cs = partial::CodonSets::for_table(11);
  std::vector<partial::Open3Candidate> out;
  partial::enumerate_open3(s, cs, out);
  // Expected (+, f=0): starts at 9 (len 93) and 6 (len 96), nearest the edge
  // first. GCC repeats contain no start or stop on any other frame/strand
  // except where computed below by brute force.
  std::vector<std::tuple<int, int, int>> plus;
  for (const auto &c : out)
    if (c.strand == 1 && c.frame == 0)
      plus.emplace_back(c.start, c.stop, c.frame);
  ASSERT_EQ(plus.size(), 2u);
  EXPECT_EQ(plus[0], std::make_tuple(9, 102, 0));
  EXPECT_EQ(plus[1], std::make_tuple(6, 102, 0));
  // brute-force reference for every strand/frame
  auto rc = [](const std::string &x) {
    std::string r(x.rbegin(), x.rend());
    for (char &c : r)
      c = c == 'A' ? 'T' : c == 'T' ? 'A' : c == 'C' ? 'G' : c == 'G' ? 'C' : c;
    return r;
  };
  std::vector<partial::Open3Candidate> ref;
  const int n = static_cast<int>(s.size());
  for (int st : {1, -1}) {
    const std::string o = st == 1 ? s : rc(s);
    for (int f = 0; f < 3; ++f) {
      const int E = n - ((n - f) % 3);
      for (int p = E - 3; p >= f; p -= 3) {
        const std::string c = o.substr(p, 3);
        if (c == "TAA" || c == "TAG" || c == "TGA")
          break;
        if ((c == "ATG" || c == "GTG" || c == "TTG") && E - p >= 90)
          ref.push_back(
              st == 1 ? partial::Open3Candidate{p, E, 1, (int8_t)f}
                      : partial::Open3Candidate{n - E, n - p, -1, (int8_t)f});
      }
    }
  }
  ASSERT_EQ(out.size(), ref.size());
  for (size_t i = 0; i < out.size(); ++i) {
    EXPECT_EQ(out[i].start, ref[i].start);
    EXPECT_EQ(out[i].stop, ref[i].stop);
    EXPECT_EQ(out[i].strand, ref[i].strand);
    EXPECT_EQ(out[i].frame, ref[i].frame);
  }
  // short contigs have none
  out.clear();
  partial::enumerate_open3(s.substr(0, 89), cs, out);
  EXPECT_TRUE(out.empty());
}

TEST(PartialGenes, StableWisKeepsFirstOfIdenticalIntervals) {
  // Two identical intervals with equal weight: the first in row order wins.
  auto k = partial::wis_keep_stable({0, 0}, {300, 300}, {10.0, 10.0});
  EXPECT_EQ(k, (std::vector<uint8_t>{1, 0}));
  k = partial::wis_keep_stable({0, 0, 280}, {300, 300, 600}, {5.0, 10.0, 7.0});
  EXPECT_EQ(k, (std::vector<uint8_t>{0, 1, 1})); // overlap 20 <= 60
  k = partial::wis_keep_stable({0, 200}, {300, 600}, {5.0, 7.0});
  EXPECT_EQ(k, (std::vector<uint8_t>{0, 1})); // overlap 100 > 60
}

// The partial-gene WIS is the engine's apply_wis (one contig, cross-strand,
// score x length weights): the same keep-mask on random contigs, ties of
// identical intervals included.
TEST(PartialGenes, StableWisEqualsEngineWis) {
  std::mt19937 rng(7);
  std::uniform_int_distribution<int> pos(0, 5000), len(90, 1500), m_dist(0, 60);
  std::uniform_real_distribution<float> sc(0.05f, 1.0f);
  for (int trial = 0; trial < 200; ++trial) {
    const int m = m_dist(rng);
    std::vector<int32_t> lo(m), hi(m);
    std::vector<int> lo_i(m), hi_i(m), sid(m, 0);
    std::vector<float> score(m);
    std::vector<double> w(m);
    for (int i = 0; i < m; ++i) {
      if (i > 0 && rng() % 8 == 0) { // a duplicate interval
        lo[i] = lo[i - 1];
        hi[i] = hi[i - 1];
      } else {
        lo[i] = pos(rng);
        hi[i] = lo[i] + len(rng);
      }
      lo_i[i] = lo[i];
      hi_i[i] = hi[i];
      score[i] = sc(rng);
      w[i] = static_cast<double>(score[i]) * static_cast<double>(hi[i] - lo[i]);
    }
    const auto engine =
        apply_wis(lo_i.data(), hi_i.data(), score.data(), sid.data(), nullptr,
                  m, partial::kWisBudget, "score_x_length", true);
    EXPECT_EQ(partial::wis_keep_stable(lo, hi, w), engine) << "trial " << trial;
  }
}

TEST(PartialGenes, PartialCodeConvention) {
  EXPECT_STREQ(partial_code(kComplete, 1), "00");
  EXPECT_STREQ(partial_code(kOpen5, 1), "10");
  EXPECT_STREQ(partial_code(kOpen3, 1), "01");
  EXPECT_STREQ(partial_code(kOpen5, -1), "01");
  EXPECT_STREQ(partial_code(kOpen3, -1), "10");
  EXPECT_STREQ(partial_code(kOpenBoth, -1), "11");
}

TEST(PartialGenes, BundleLoadsAndChecksEngineBins) {
  REQUIRE_GOLDEN_BUNDLE();
  const auto &b = *bundle();
  EXPECT_EQ(b.open5.n_trees(), 132);
  EXPECT_EQ(b.open3.n_trees(), 146);
  EXPECT_EQ(b.both_open.n_trees(), 300);
  EXPECT_EQ(b.base_model, "lean_cl1_edge");
  EXPECT_EQ(b.hex.grid().size(), 57u);
  EXPECT_EQ(b.params.lock_min_len, 20000);
  // lean_cl1_edge.singlepass.json's length_threshold_bins
  std::vector<LengthBin> bins = {{150, 0.6938f},
                                 {240, 0.5508f},
                                 {360, 0.5269f},
                                 {600, 0.4554f},
                                 {std::numeric_limits<int>::max(), 0.3362f}};
  EXPECT_NO_THROW(b.check_engine_bins(bins));
  bins[2].threshold = 0.6462f; // another engine's bins
  try {
    b.check_engine_bins(bins);
    ADD_FAILURE() << "check_engine_bins accepted foreign bins";
  } catch (const std::invalid_argument &e) {
    // the message names the bundle's model and both bin sets
    const std::string m = e.what();
    EXPECT_NE(m.find("lean_cl1_edge"), std::string::npos) << m;
    EXPECT_NE(m.find("[360,0.6462]"), std::string::npos) << m;
    EXPECT_NE(m.find("[360,0.5269]"), std::string::npos) << m;
    EXPECT_NE(m.find("[null,0.3362]"), std::string::npos) << m;
  }
  PostProcessConfig cfg;
  cfg.length_threshold_bins = bundle_bins(b);
  EXPECT_NO_THROW(partial::check_engine_config(cfg, b));
  cfg.wis_cross_strand = false;
  EXPECT_THROW(partial::check_engine_config(cfg, b), std::invalid_argument);
  EXPECT_EQ(b.threshold_for_length(149), 0.6938);
  EXPECT_EQ(b.threshold_for_length(150), 0.5508);
  EXPECT_EQ(b.threshold_for_length(600), 0.3362);
  partial::Params p = b.params;
  p.set("tp3=0.3");
  EXPECT_EQ(p.tp3, 0.3);
  EXPECT_THROW(p.set("nope=1"), std::invalid_argument);
}

TEST(PartialGenes, GoldenRecordsMatchPythonReference) {
  REQUIRE_GOLDEN_BUNDLE();
  const auto seqs = read_fasta(data_dir() + "/v3_golden.fa");
  std::ifstream f(data_dir() + "/v3_golden.jsonl");
  ASSERT_TRUE(f.good());
  std::string line;
  int n_rec = 0;
  while (std::getline(f, line)) {
    if (line.empty())
      continue;
    const json r = json::parse(line);
    SCOPED_TRACE(r["id"].get<std::string>());
    const std::string &seq = seqs.at(r["src"].get<std::string>());
    ASSERT_EQ((int)seq.size(), r["len"].get<int>());
    const auto C = rows(r["C"]), P3 = rows(r["P3"]);
    std::vector<uint8_t> keep0(C.size(), 0);
    for (const auto &i : r["keep0"])
      keep0[i.get<int>()] = 1;
    std::vector<partial::RawRow> E;
    for (const auto &x : r["complete"]) {
      // the engine score of a complete call = its C row's score here
      float sc = 0;
      for (const auto &c : C)
        if (c.start == x[0] && c.stop == x[1] && c.strand == x[2])
          sc = c.score;
      E.push_back({x[0].get<int32_t>(), x[1].get<int32_t>(),
                   static_cast<int8_t>(x[2].get<int>()), sc});
    }
    partial::Params prm;
    const json &pj = r["params"];
    prm.tp5 = pj["tp5"];
    prm.s5 = pj["s5"];
    prm.dc = pj["dc"];
    prm.tp3 = pj["tp3"];
    prm.use_p3 = pj["use_p3"];
    prm.s53 = pj["s53"];
    prm.t53 = pj["t53"];
    prm.lock_min_len = pj["lock_min_len"];
    partial::ContigInput in;
    in.seq = &seq;
    in.C = &C;
    in.P3 = &P3;
    in.keep0 = &keep0;
    in.engine_calls = &E;
    in.reranked = r["reranked"];
    in.table = r["table"];
    partial::ContigResult res;
    partial::run_contig(*bundle(), prm, in, res, true, nullptr);

    EXPECT_EQ(res.lock, r["lock"].get<bool>());
    EXPECT_EQ(res.changed, r["changed"].get<bool>());
    ASSERT_EQ(res.groups.size(), r["groups"].size());
    for (size_t g = 0; g < res.groups.size(); ++g) {
      const auto &G = res.groups[g];
      EXPECT_EQ(json({(int)G.strand, G.frame, G.end, G.lo, G.hi}),
                r["groups"][g]);
    }
    ASSERT_EQ(res.full.size(), r["full"].size());
    for (size_t k = 0; k < res.full.size(); ++k)
      EXPECT_EQ(json({res.full[k].lo, res.full[k].hi, (int)res.full[k].strand}),
                r["full"][k]);
    auto cmp_feat = [&](const std::vector<double> &X, const json &R, int nf,
                        const char *name) {
      ASSERT_EQ(X.size(), R.size() * nf) << name;
      for (size_t i = 0; i < R.size(); ++i)
        for (int j = 0; j < nf; ++j)
          EXPECT_EQ(X[i * nf + j], R[i][j].get<double>())
              << name << " row " << i << " col " << j;
    };
    cmp_feat(res.X5, r["X5"], partial::kNumF5, "X5");
    cmp_feat(res.X3, r["X3"], partial::kNumF3, "X3");
    cmp_feat(res.XF, r["XF"], partial::kNumFF, "XF");
    auto cmp_p = [&](const std::vector<double> &p, const json &R,
                     const char *name) {
      ASSERT_EQ(p.size(), R.size()) << name;
      for (size_t i = 0; i < p.size(); ++i)
        EXPECT_NEAR(p[i], R[i].get<double>(), 1e-12) << name << " " << i;
    };
    cmp_p(res.p5, r["p5"], "p5");
    cmp_p(res.p3, r["p3"], "p3");
    cmp_p(res.pfull, r["pfull"], "pfull");
    json calls = json::array();
    for (const auto &c : res.calls)
      calls.push_back({c.lo, c.hi, (int)c.strand, kind_name(c.kind)});
    EXPECT_EQ(calls, r["calls"]);
    ++n_rec;
  }
  EXPECT_EQ(n_rec, 60);
}

TEST(PartialGenes, ShortContigIsUnchanged) {
  REQUIRE_BUNDLE();
  // < 90 bp: no groups / frames / 3'-open rows; output == the engine's base.
  const std::string seq = "ATGAAACCCGGGTTTAAATAG";
  std::vector<partial::RawRow> C = {{0, 21, 1, 0.9f}}, P3,
                               E = {{0, 21, 1, 0.9f}};
  std::vector<uint8_t> keep0 = {1};
  partial::ContigInput in;
  in.seq = &seq;
  in.C = &C;
  in.P3 = &P3;
  in.keep0 = &keep0;
  in.engine_calls = &E;
  partial::ContigResult res;
  partial::run_contig(*bundle(), bundle()->params, in, res, false, nullptr);
  EXPECT_FALSE(res.changed);
  EXPECT_TRUE(res.groups.empty());
  ASSERT_EQ(res.calls.size(), 1u);
  EXPECT_EQ(res.calls[0].kind, kComplete);
}

// dc > 0 raises the threshold of complete rows in a 5'-open frame: on a contig
// with nothing eligible, such a row scoring in [thr, thr + dc) is left out of
// the output by design -- counted as dc_held, not as a base mismatch.
TEST(PartialGenes, DcHeldOpenRowIsNotAMismatch) {
  REQUIRE_BUNDLE();
  PostProcessConfig cfg;
  cfg.length_threshold_bins = bundle_bins(*bundle());
  // frame 0 open to the 5' edge (no stop before the ATG at 3), a TAA after
  // 150 bp, then (TTAA)n: no other open frame on either strand
  std::string body = "GCCATG";
  for (int i = 0; i < 48; ++i)
    body += "GCC";
  body += "TAA";
  for (int i = 0; i < 60; ++i)
    body += "TTAA";
  GenePrediction p;
  p.sequence_id = 0;
  p.start = 3;
  p.stop = 3 + 3 * 50; // ATG .. TAA
  p.strand = 1;
  p.frame = 0;
  const double thr = bundle()->threshold_for_length(p.stop - p.start);
  p.score = p.raw_score = static_cast<float>(thr + 0.1);
  partial::Params prm = bundle()->params;
  prm.tp5 = prm.tp3 = 2.0; // no partial call: the contig stays unchanged
  prm.use_p3 = false;
  prm.s53 = 0.0;
  prm.lock_min_len = int64_t{1} << 40; // free mode
  for (double dc : {0.2, 0.0}) {
    prm.dc = dc;
    partial::Stats st;
    auto out =
        partial::apply_partial_genes({p}, {body}, 11, cfg, *bundle(), prm, &st);
    EXPECT_EQ(st.base_mismatch, 0u) << "dc " << dc;
    EXPECT_EQ(st.n_changed, 0u) << "dc " << dc;
    EXPECT_EQ(st.n_dc_held, dc > 0 ? 1u : 0u) << "dc " << dc;
    EXPECT_EQ(out.size(), dc > 0 ? 0u : 1u) << "dc " << dc;
  }
}

TEST(PartialGenes, DriverKeepsEngineOutputWhenNothingIsEligible) {
  REQUIRE_BUNDLE();
  // apply_partial_genes on predictions without 3'-open rows over contigs whose
  // frames all stop early reproduces apply_post_processing exactly.
  PostProcessConfig cfg;
  cfg.length_threshold_bins = bundle_bins(*bundle());
  // (TTAA)n: a TAA within 12 bp in every frame of both strands -> no 5'-open
  // group, no open frame, and no 3'-open rows are given.
  std::string body;
  for (int i = 0; i < 75; ++i)
    body += "TTAA";
  std::vector<std::string> contigs = {body, body};
  std::vector<GenePrediction> preds;
  for (int sid = 0; sid < 2; ++sid)
    for (int k = 0; k < 4; ++k) {
      GenePrediction p;
      p.sequence_id = sid;
      p.start = 30 * k;
      p.stop = 30 * k + 150;
      p.strand = 1;
      p.frame = 0;
      p.score = p.raw_score = 0.5f + 0.1f * k;
      preds.push_back(p);
    }
  partial::Stats st;
  auto partial_out = partial::apply_partial_genes(
      preds, contigs, 11, cfg, *bundle(), bundle()->params, &st);
  auto ref = apply_post_processing(preds, cfg);
  ASSERT_EQ(partial_out.size(), ref.size());
  for (size_t i = 0; i < ref.size(); ++i) {
    EXPECT_EQ(partial_out[i].start, ref[i].start);
    EXPECT_EQ(partial_out[i].stop, ref[i].stop);
    EXPECT_EQ(partial_out[i].score, ref[i].score);
    EXPECT_EQ(partial_out[i].partial, 0);
  }
  EXPECT_EQ(st.base_mismatch, 0u);
  // 3'-open hand-off rows never reach standard post-processing output
  GenePrediction o3 = preds[0];
  o3.open3_row = 1;
  preds.push_back(o3);
  EXPECT_EQ(apply_post_processing(preds, cfg).size(), ref.size());
}

TEST(PartialGenes, WritersMarkPartialCalls) {
  const dgf_test::TempDir tmp;
  const std::string &dir = tmp.path();
  std::string contig = "CCC";
  for (int i = 0; i < 30; ++i)
    contig += "GCA";
  contig += "TAA"; // a stop at 93..96
  contig += "ATGGCAGCA";
  std::vector<GenePrediction> preds(2);
  preds[0].sequence_id = 0;
  preds[0].start = 0; // 5'-open, + strand: edge .. stop
  preds[0].stop = 96;
  preds[0].strand = 1;
  preds[0].score = 0.75f;
  preds[0].partial = kOpen5;
  preds[1] = preds[0];
  preds[1].start = 96; // 3'-open, + strand: start .. edge
  preds[1].stop = 105;
  preds[1].partial = kOpen3;
  const std::vector<std::string> names = {"ctg"};
  auto slurp = [](const std::string &p) {
    std::ifstream f(p);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
  };
  {
    auto w = OutputWriter::create(dir + "/a.gff3", OutputFormat::GFF3);
    w->write(preds, names);
    w->close();
  }
  const std::string gff = slurp(dir + "/a.gff3");
  EXPECT_NE(gff.find(";frame=0;partial=10;start_type=Edge\n"),
            std::string::npos);
  EXPECT_NE(gff.find(";frame=0;partial=01\n"), std::string::npos);
  {
    auto w = OutputWriter::create(dir + "/a.tsv", OutputFormat::TSV,
                                  CoordConvention::Closed1, true);
    w->write(preds, names);
    w->close();
  }
  const std::string tsv = slurp(dir + "/a.tsv");
  EXPECT_EQ(tsv.substr(0, tsv.find('\n')),
            "sequence_id\tstart\tstop\tstrand\tframe\tscore\tlength\tpartial");
  EXPECT_NE(tsv.find("\t96\t10\n"), std::string::npos);
  {
    FaaWriter w(dir + "/a.faa", {contig}, 11);
    w.write(preds, names);
    w.close();
  }
  const std::string faa = slurp(dir + "/a.faa");
  // 5'-open: first codon CCC -> P (no forced Met), stop dropped
  EXPECT_NE(faa.find("partial=10 aa_len=31"), std::string::npos);
  EXPECT_NE(faa.find("\nPAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA\n"), std::string::npos);
  // 3'-open: starts with Met, no stop codon
  EXPECT_NE(faa.find("partial=01 aa_len=3"), std::string::npos);
  EXPECT_NE(faa.find("\nMAA\n"), std::string::npos);
}

TEST(PartialGenes, DriverAndDumpMatchGoldenCalls) {
  REQUIRE_GOLDEN_BUNDLE();
  // Whole-run path: predictions (complete rows + open3_row rows) for every
  // table-11 default-parameter golden contig -> apply_partial_genes -> calls
  // and the parity dump must equal the reference calls per contig.
  const auto seqs = read_fasta(data_dir() + "/v3_golden.fa");
  std::ifstream f(data_dir() + "/v3_golden.jsonl");
  std::vector<json> recs;
  std::string line;
  while (std::getline(f, line))
    if (!line.empty()) {
      json r = json::parse(line);
      if (r["table"] == 11 && !r["reranked"].get<bool>() && r["id"] == r["src"])
        recs.push_back(std::move(r));
    }
  ASSERT_GT(recs.size(), 30u);
  std::vector<std::string> contigs, names;
  std::vector<GenePrediction> preds;
  for (size_t i = 0; i < recs.size(); ++i) {
    contigs.push_back(seqs.at(recs[i]["src"].get<std::string>()));
    names.push_back(recs[i]["id"].get<std::string>());
    const int n = static_cast<int>(contigs.back().size());
    for (const auto &x : recs[i]["C"]) {
      GenePrediction p;
      p.sequence_id = static_cast<int32_t>(i);
      p.start = x[0];
      p.stop = x[1];
      p.strand = static_cast<int8_t>(x[2].get<int>());
      p.frame = static_cast<int8_t>((p.strand == 1 ? p.start : n - p.stop) % 3);
      p.score = p.raw_score = static_cast<float>(x[3].get<double>());
      preds.push_back(p);
    }
  }
  for (size_t i = 0; i < recs.size(); ++i)
    for (const auto &x : recs[i]["P3"]) {
      GenePrediction p;
      p.sequence_id = static_cast<int32_t>(i);
      p.start = x[0];
      p.stop = x[1];
      p.strand = static_cast<int8_t>(x[2].get<int>());
      p.score = p.raw_score = static_cast<float>(x[3].get<double>());
      p.open3_row = 1;
      preds.push_back(p);
    }
  PostProcessConfig cfg;
  cfg.length_threshold_bins = bundle_bins(*bundle());
  const dgf_test::TempDir tmp;
  const std::string dpath = tmp.file("d.jsonl");
  partial::Stats st;
  std::vector<GenePrediction> out;
  {
    partial::DumpWriter dw(dpath, 2, bundle()->sha256, "golden");
    out = partial::apply_partial_genes(preds, contigs, 11, cfg, *bundle(),
                                       bundle()->params, &st, &dw, &names);
    dw.close();
  }
  EXPECT_EQ(st.base_mismatch, 0u);
  std::vector<json> got(recs.size(), json::array());
  for (const auto &p : out)
    got[p.sequence_id].push_back(
        {p.start, p.stop, (int)p.strand, kind_name(p.partial)});
  for (size_t i = 0; i < recs.size(); ++i)
    EXPECT_EQ(got[i], recs[i]["calls"]) << names[i];
  std::ifstream df(dpath);
  ASSERT_TRUE(std::getline(df, line));
  const json hdr = json::parse(line);
  EXPECT_EQ(hdr["format"], "dgf-v3-dump");
  EXPECT_EQ(hdr["bundle_sha256"], bundle()->sha256);
  size_t k = 0;
  while (std::getline(df, line)) {
    const json r = json::parse(line);
    ASSERT_LT(k, recs.size());
    EXPECT_EQ(r["id"], recs[k]["id"]);
    json calls = json::array();
    for (const auto &c : r["calls"])
      calls.push_back({c[0], c[1], c[2], c[3]});
    EXPECT_EQ(calls, recs[k]["calls"]);
    EXPECT_EQ(r["X5"], recs[k]["X5"]);
    EXPECT_EQ(r["C"], recs[k]["C"]);
    ++k;
  }
  EXPECT_EQ(k, recs.size());
}

// GPU GBM backend: the exact uint8 binning + integer split test must reproduce
// Forest::raw bit for bit. CPU emulation of the device traversal over rows
// built from every threshold, its double neighbours, NaN and +-inf.
TEST(PartialGenes, BinnedForestTraversalIsExact) {
  REQUIRE_BUNDLE();
  const auto &b = *bundle();
  const partial::Forest *fs[3] = {&b.open5, &b.open3, &b.both_open};
  std::mt19937_64 rng(7);
  for (const partial::Forest *F : fs) {
    ASSERT_TRUE(F->binnable());
    std::vector<partial::Forest::BinNode> nodes;
    std::vector<double> values;
    std::vector<int32_t> roots;
    F->flatten(nodes, values, roots);
    const int nf = F->n_features();
    std::vector<std::vector<double>> cand(nf);
    const double inf = std::numeric_limits<double>::infinity();
    for (int f = 0; f < nf; ++f) {
      cand[f] = {std::numeric_limits<double>::quiet_NaN(),
                 inf,
                 -inf,
                 0.0,
                 -0.0,
                 1e300,
                 -1e300};
      for (double t : F->thresholds(f)) {
        cand[f].push_back(t);
        cand[f].push_back(std::nextafter(t, inf));
        cand[f].push_back(std::nextafter(t, -inf));
      }
    }
    std::vector<double> x(nf);
    std::vector<uint8_t> xb(nf);
    for (int r = 0; r < 20000; ++r) {
      for (int f = 0; f < nf; ++f)
        x[f] = cand[f][rng() % cand[f].size()];
      F->bin_row(x.data(), xb.data());
      double raw = F->baseline();
      for (int32_t root : roots) {
        int i = root;
        while (nodes[i].f >= 0) {
          const uint8_t bb = xb[nodes[i].f];
          const bool left = bb == partial::Forest::kNanBin ? nodes[i].ml != 0
                                                           : bb <= nodes[i].tb;
          i = left ? nodes[i].l : nodes[i].r;
        }
        raw += values[i];
      }
      const double ref = F->raw(x.data());
      ASSERT_EQ(std::memcmp(&raw, &ref, sizeof(double)), 0) << "row " << r;
    }
  }
}

// --partial-param parsing: whole-string values, named keys in the errors.
TEST(PartialGenes, ParamsSetValidatesValues) {
  partial::Params p;
  auto msg = [&](const std::string &kv) {
    try {
      p.set(kv);
    } catch (const std::invalid_argument &e) {
      return std::string(e.what());
    }
    return std::string("<no throw>");
  };
  p.set("use_p3=no");
  EXPECT_FALSE(p.use_p3);
  p.set("use_p3=yes"); // "yes" is true, not false
  EXPECT_TRUE(p.use_p3);
  p.set("tp5=0.25");
  EXPECT_EQ(p.tp5, 0.25);
  p.set("gbm_backend=cuda");
  EXPECT_EQ(p.gbm_backend, 1);
  p.set("gbm_backend=0");
  EXPECT_EQ(p.gbm_backend, 0);
  p.set("open3_backend=auto");
  EXPECT_EQ(p.open3_backend, -1);
  p.set("lock_min_len=0");
  EXPECT_EQ(p.lock_min_len, 0);
  EXPECT_EQ(p.stream_threads, 0); // auto: half the pipeline's thread budget
  p.set("stream_threads=6");
  EXPECT_EQ(p.stream_threads, 6);
  p.set("stream_threads=0");
  EXPECT_EQ(p.stream_threads, 0);
  // bad values throw an error naming the key (not a bare "stoi" or a silent
  // default)
  EXPECT_NE(msg("gbm_backend=gpu").find("gbm_backend"), std::string::npos);
  EXPECT_NE(msg("gbm_backend=2").find("gbm_backend"), std::string::npos);
  EXPECT_NE(msg("open3_backend=x").find("open3_backend"), std::string::npos);
  EXPECT_NE(msg("use_p3=maybe").find("use_p3"), std::string::npos);
  EXPECT_NE(msg("tp5=abc").find("tp5"), std::string::npos);
  EXPECT_NE(msg("tp5=0.5x").find("tp5"), std::string::npos);
  EXPECT_NE(msg("tp3=").find("tp3"), std::string::npos);
  EXPECT_NE(msg("lock_min_len=1.5").find("lock_min_len"), std::string::npos);
  EXPECT_NE(msg("lock_min_len=-1").find("lock_min_len"), std::string::npos);
  EXPECT_NE(msg("stream_threads=-1").find("stream_threads"), std::string::npos);
  EXPECT_NE(msg("nope=1").find("nope"), std::string::npos);
  EXPECT_NE(msg("tp5").find("key=value"), std::string::npos);
  EXPECT_EQ(p.tp5, 0.25); // failed sets leave the value alone
  EXPECT_EQ(p.gbm_backend, 0);
}

// -m and a smaller -M change the complete rows and 3'-open candidates the
// assets were fitted on: refused under --partial-genes. A larger -M (giant
// genes) is accepted.
TEST(PartialGenes, OrfLengthWindowIsChecked) {
  EXPECT_NO_THROW(partial::check_orf_length_window(90, 100000, 100000));
  EXPECT_NO_THROW(partial::check_orf_length_window(90, 300000, 100000));
  EXPECT_THROW(partial::check_orf_length_window(120, 300000, 100000),
               std::invalid_argument);
  EXPECT_THROW(partial::check_orf_length_window(60, 100000, 100000),
               std::invalid_argument);
  EXPECT_THROW(partial::check_orf_length_window(120, 100000, 100000),
               std::invalid_argument);
  try {
    partial::check_orf_length_window(90, 5000, 100000);
    ADD_FAILURE() << "accepted -M 5000";
  } catch (const std::invalid_argument &e) {
    EXPECT_NE(std::string(e.what()).find("-M 5000"), std::string::npos)
        << e.what();
  }
}

// A malformed or incomplete v3_bundle.json names its path (not a raw
// nlohmann message).
TEST(PartialGenes, MalformedBundleErrorNamesThePath) {
  const dgf_test::TempDir tmp;
  const std::string &dir = tmp.path(), path = tmp.file("v3_bundle.json");
  for (const char *body :
       {"{not json", "{\"format\": \"dgf-v3-bundle\", \"version\": 1}",
        "{\"format\": \"dgf-v3-bundle\", \"version\": 1, \"params\": 3}"}) {
    {
      std::ofstream f(path);
      f << body;
    }
    try {
      partial::Bundle::load(dir);
      ADD_FAILURE() << "loaded " << body;
    } catch (const std::runtime_error &e) {
      EXPECT_NE(std::string(e.what()).find(path), std::string::npos)
          << e.what();
    }
  }
}

// CUDA GBM backend from fresh threads (the streamed partial-gene worker is a
// new thread per genome) on an explicit device: identical calls to the CPU
// backend, the calling thread's current device untouched; then several threads
// at once (the per-device scratch pool hands each concurrent caller its own
// slot).
TEST(PartialGenes, CudaGbmFromFreshThreadsMatchesCpu) {
  REQUIRE_GOLDEN_BUNDLE();
  if (!partial::gbm_cuda_available())
    LOUD_SKIP("no CUDA device");
  const auto seqs = read_fasta(data_dir() + "/v3_golden.fa");
  std::ifstream f(data_dir() + "/v3_golden.jsonl");
  std::vector<std::string> contigs;
  std::vector<GenePrediction> preds;
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty())
      continue;
    const json r = json::parse(line);
    if (r["id"] != r["src"])
      continue;
    const int32_t sid = static_cast<int32_t>(contigs.size());
    contigs.push_back(seqs.at(r["src"].get<std::string>()));
    const int n = static_cast<int>(contigs.back().size());
    for (const char *key : {"C", "P3"})
      for (const auto &x : r[key]) {
        GenePrediction p;
        p.sequence_id = sid;
        p.start = x[0];
        p.stop = x[1];
        p.strand = static_cast<int8_t>(x[2].get<int>());
        p.frame =
            static_cast<int8_t>((p.strand == 1 ? p.start : n - p.stop) % 3);
        p.score = p.raw_score = static_cast<float>(x[3].get<double>());
        p.open3_row = key[0] == 'P';
        preds.push_back(p);
      }
  }
  // complete rows first, then the 3'-open rows (the pipeline's order)
  std::stable_partition(preds.begin(), preds.end(),
                        [](const GenePrediction &p) { return !p.open3_row; });
  PostProcessConfig cfg;
  cfg.length_threshold_bins = bundle_bins(*bundle());
  partial::Params cpu = bundle()->params;
  cpu.gbm_backend = 0;
  const auto ref =
      partial::apply_partial_genes(preds, contigs, 11, cfg, *bundle(), cpu);
  partial::Params gpu = bundle()->params;
  gpu.gbm_backend = 1;
  gpu.gbm_device = 0;
  for (int t = 0; t < 3; ++t) {
    std::vector<GenePrediction> out;
    partial::Stats st;
    int dev_after = -2;
    std::thread th([&] {
      out = partial::apply_partial_genes(preds, contigs, 11, cfg, *bundle(),
                                         gpu, &st);
      cudaGetDevice(&dev_after);
    });
    th.join();
    EXPECT_GT(st.n_gbm_gpu_rows, 0u);
    EXPECT_EQ(dev_after, 0);
    ASSERT_EQ(out.size(), ref.size());
    for (size_t i = 0; i < ref.size(); ++i) {
      EXPECT_EQ(out[i].start, ref[i].start);
      EXPECT_EQ(out[i].stop, ref[i].stop);
      EXPECT_EQ(out[i].partial, ref[i].partial);
      EXPECT_EQ(std::memcmp(&out[i].score, &ref[i].score, sizeof(float)), 0);
    }
  }
  constexpr int kConc = 4;
  std::vector<std::vector<GenePrediction>> outs(kConc);
  std::vector<std::thread> ths;
  for (int t = 0; t < kConc; ++t)
    ths.emplace_back([&, t] {
      partial::Stats st;
      for (int rep = 0; rep < 3; ++rep)
        outs[t] = partial::apply_partial_genes(preds, contigs, 11, cfg,
                                               *bundle(), gpu, &st);
    });
  for (auto &th : ths)
    th.join();
  for (const auto &out : outs) {
    ASSERT_EQ(out.size(), ref.size());
    for (size_t i = 0; i < ref.size(); ++i)
      EXPECT_EQ(std::memcmp(&out[i].score, &ref[i].score, sizeof(float)), 0);
  }
}

// Opt-in (DGF_GPU_TESTS=1, needs a GPU): the
// GPU 3'-open enumeration (Open3Gpu) emits exactly the host list
// (enumerate_open3 per contig, global coordinates, contig order) for tables
// 11 / 4 / 25, on short, long, N-run and IUPAC (host-spliced) contigs.
TEST(PartialGenes, Open3GpuMatchesHostEnumeration) {
  const char *opt = std::getenv("DGF_GPU_TESTS");
  if (!opt || std::string(opt) != "1")
    GTEST_SKIP() << "opt-in: set DGF_GPU_TESTS=1";
  DGF_REQUIRE_GPU();
  std::mt19937 rng(4242);
  std::uniform_int_distribution<int> base(0, 3), len(0, 4000);
  std::vector<std::string> seqs;
  for (int i = 0; i < 300; ++i) {
    std::string s(i % 41 == 0 ? 60000 + i : len(rng), 'A');
    for (auto &c : s)
      c = "ACGT"[base(rng)];
    if (s.size() > 300 && i % 4 == 0) // an N run
      for (size_t k = s.size() / 3; k < s.size() / 3 + 30; ++k)
        s[k] = 'N';
    if (s.size() > 300 && i % 25 == 7) // IUPAC: enumerated on the host
      s[s.size() / 2] = 'R';
    if (i % 17 == 3 && !s.empty())
      s[0] = 'n';
    seqs.push_back(std::move(s));
  }
  std::vector<std::string_view> views(seqs.begin(), seqs.end());
  const int64_t total = SequenceEncoder::total_bases(views);
  std::vector<uint8_t> packed(SequenceEncoder::packed_size(total) + 1);
  std::vector<uint8_t> n_mask(total + 1);
  std::vector<int64_t> offsets(views.size() + 1);
  uint8_t *d_seq = nullptr, *d_n = nullptr;
  int64_t *d_off = nullptr;
  CHECK_CUDA_TEST(cudaMalloc(&d_seq, packed.size()));
  CHECK_CUDA_TEST(cudaMalloc(&d_n, n_mask.size()));
  CHECK_CUDA_TEST(cudaMalloc(&d_off, offsets.size() * sizeof(int64_t)));
  for (int table : {11, 4, 25}) {
    Open3Gpu o3;
    int64_t total_out = 0;
    SequenceEncoder().encode_batch_into(views, packed.data(), offsets.data(),
                                        n_mask.data(), total_out,
                                        o3.host_exotic(seqs.size()));
    CHECK_CUDA_TEST(cudaMemcpy(d_seq, packed.data(), packed.size(),
                               cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(
        cudaMemcpy(d_n, n_mask.data(), n_mask.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_off, offsets.data(),
                               offsets.size() * sizeof(int64_t),
                               cudaMemcpyHostToDevice));
    const dgf::detail::CodonMasks cm = dgf::detail::codon_masks(table);
    o3.launch_count(d_seq, d_n, d_off, static_cast<int>(seqs.size()), cm.start,
                    cm.stop, nullptr);
    o3.launch_emit();
    ORFBatch got;
    o3.append(seqs, offsets, table, got);

    const partial::CodonSets cs = partial::CodonSets::for_table(table);
    ORFBatch ref;
    for (size_t sid = 0; sid < seqs.size(); ++sid) {
      std::vector<partial::Open3Candidate> per;
      partial::enumerate_open3(seqs[sid], cs, per);
      for (const auto &c : per) {
        ref.starts.push_back(static_cast<int32_t>(offsets[sid] + c.start));
        ref.stops.push_back(static_cast<int32_t>(offsets[sid] + c.stop));
        ref.seq_ids.push_back(static_cast<int32_t>(sid));
        ref.strands.push_back(c.strand);
        ref.frames.push_back(c.frame);
      }
    }
    ASSERT_GT(ref.size(), 100u) << "table " << table;
    EXPECT_EQ(got.starts, ref.starts) << "table " << table;
    EXPECT_EQ(got.stops, ref.stops) << "table " << table;
    EXPECT_EQ(got.seq_ids, ref.seq_ids) << "table " << table;
    EXPECT_EQ(got.strands, ref.strands) << "table " << table;
    EXPECT_EQ(got.frames, ref.frames) << "table " << table;
  }
  cudaFree(d_seq);
  cudaFree(d_n);
  cudaFree(d_off);
}
