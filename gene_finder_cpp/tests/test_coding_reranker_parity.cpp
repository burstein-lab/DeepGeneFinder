// Parity test: the C++ coding-potential re-ranker (CodingReranker::
// rescore_batch) vs the Python
// reference (gene_finder.inference.reranker.Reranker.rescore, sklearn) on the
// golden records of tests/data/reranker_parity.jsonl (made by
// tests/data/make_reranker_parity.py from v3_golden.fa contigs).
//
// Needs the re-ranker sidecar the records were made with: DGF_RERANKER_BIN
// (env) or -DDGF_RERANKER_BIN=... (default
// models/genemodel/lean_cl1_edge.reranker.bin). Absent: the tests skip. The
// sidecar must be the DGFRRNK2 file of the records' GBM (sha256 in the header)
// and reproduce the reference bit for bit; any other file fails (regenerate
// the records).

#include "coding_reranker.hpp"
#include "dgf/partial_genes.hpp" // sha256_file
#include "test_gpu.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <sys/stat.h>
#include <vector>

using namespace dgf;
using json = nlohmann::json;

#ifndef DGF_RERANKER_BIN_DEFAULT
#define DGF_RERANKER_BIN_DEFAULT ""
#endif
#ifndef DGF_TEST_DATA_DIR
#define DGF_TEST_DATA_DIR "tests/data"
#endif

namespace {

std::string reranker_bin() {
  if (const char *e = std::getenv("DGF_RERANKER_BIN"))
    return e;
  return DGF_RERANKER_BIN_DEFAULT;
}

bool exists(const std::string &p) {
  struct stat st;
  return !p.empty() && stat(p.c_str(), &st) == 0;
}

std::map<std::string, std::string> read_fasta(const std::string &path) {
  std::map<std::string, std::string> out;
  std::ifstream f(path);
  std::string line, name;
  while (std::getline(f, line)) {
    if (!line.empty() && line.back() == '\r')
      line.pop_back();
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

std::vector<RerankOrf> orfs_of(const json &a) {
  std::vector<RerankOrf> o;
  o.reserve(a.size());
  for (const auto &x : a)
    o.push_back({x[0].get<int32_t>(), x[1].get<int32_t>(),
                 static_cast<int8_t>(x[2].get<int>())});
  return o;
}

std::vector<float> floats_of(const json &a) {
  std::vector<float> v;
  v.reserve(a.size());
  for (const auto &x : a)
    v.push_back(static_cast<float>(x.get<double>()));
  return v;
}

struct Golden {
  json header;
  std::vector<std::string> ids;
  std::vector<std::string> seqs;
  std::vector<std::vector<RerankOrf>> longs, surv;
  std::vector<std::vector<float>> cl1, prob;
};

const Golden &golden() {
  static const Golden golden_records = [] {
    Golden g;
    const std::string dir = DGF_TEST_DATA_DIR;
    const auto fa = read_fasta(dir + "/v3_golden.fa");
    std::ifstream f(dir + "/reranker_parity.jsonl");
    std::string line;
    if (!std::getline(f, line))
      return g;
    g.header = json::parse(line);
    while (std::getline(f, line)) {
      if (line.empty())
        continue;
      const json r = json::parse(line);
      g.ids.push_back(r["id"]);
      g.seqs.push_back(fa.at(r["id"].get<std::string>()));
      g.longs.push_back(orfs_of(r["longs"]));
      g.surv.push_back(orfs_of(r["surv"]));
      g.cl1.push_back(floats_of(r["cl1"]));
      g.prob.push_back(floats_of(r["prob"]));
    }
    return g;
  }();
  return golden_records;
}

// Whether the sidecar is the DGFRRNK2 serialisation of the golden GBM.
bool is_golden_sidecar(const std::string &bin) {
  return partial::sha256_file(bin) ==
         golden().header.value("bin_sha256_v2", "");
}

#define REQUIRE_SIDECAR()                                                      \
  const std::string bin = reranker_bin();                                      \
  if (!exists(bin))                                                            \
    GTEST_SKIP() << "no re-ranker sidecar (set DGF_RERANKER_BIN or "           \
                    "-DDGF_RERANKER_BIN)";                                     \
  ASSERT_FALSE(golden().ids.empty()) << "reranker_parity.jsonl missing";       \
  ASSERT_TRUE(is_golden_sidecar(bin))                                          \
      << bin << " is not the GBM of reranker_parity.jsonl ("                   \
      << golden().header.value("pkl", "")                                      \
      << "): regenerate it with "                                              \
         "tests/data/make_reranker_parity.py"

void expect_match(const std::vector<float> &got, const std::vector<float> &want,
                  const std::string &what) {
  ASSERT_EQ(got.size(), want.size()) << what;
  size_t ne = 0;
  double worst = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    ne += got[i] != want[i];
    worst = std::max(worst, std::fabs(static_cast<double>(got[i]) - want[i]));
  }
  EXPECT_EQ(ne, 0u) << what << ": " << ne << " of " << got.size()
                    << " not bit-equal (max diff " << worst << ")";
}

} // namespace

TEST(CodingRerankerParity, RescoreBatchMatchesReference) {
  REQUIRE_SIDECAR();
  DGF_REQUIRE_GPU();
  const Golden &g = golden();
  CodingReranker rk(bin);
  ASSERT_TRUE(rk.loaded());
  std::vector<RerankBatchItem> items(g.ids.size());
  for (size_t c = 0; c < g.ids.size(); ++c)
    items[c] = {&g.seqs[c], &g.longs[c], &g.surv[c], &g.cl1[c]};
  for (bool dev_lr : {false, true}) {
    const auto rb = rk.rescore_batch(items, dev_lr);
    ASSERT_EQ(rb.size(), g.ids.size());
    for (size_t c = 0; c < g.ids.size(); ++c)
      expect_match(rb[c], g.prob[c],
                   g.ids[c] + (dev_lr ? " batch/device-logratio" : " batch"));
  }
  // one contig per call, reversed order: same scores (per-contig data only)
  for (size_t c = g.ids.size(); c-- > 0;) {
    const auto rb = rk.rescore_batch({items[c]});
    expect_match(rb.at(0), g.prob[c], g.ids[c] + " batch-single");
  }
}
