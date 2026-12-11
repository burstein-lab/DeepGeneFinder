// GBM forest loaders reject malformed trees: a back edge would
// make the host / device descent loop forever. CPU only.
#include "coding_reranker.hpp"
#include "dgf/partial_genes.hpp"
#include "test_tmp.hpp"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace {

// One DGFRRNK2 file (or the same bytes under another 8-byte `magic`):
// a single tree per entry of `trees` (feat/left/right per node, local
// indices); thresholds `thr0` (+ 0.01 per node), leaf values 1 (+ 0.01 per
// node).
struct Tree {
  std::vector<int32_t> feat, left, right;
};

dgf_test::TempFile
write_rrnk(const std::vector<Tree> &trees,
           const std::vector<int32_t> *roots_override = nullptr,
           const char *magic = "DGFRRNK2", double thr0 = 0.5) {
  std::vector<double> thr, val;
  std::vector<int32_t> feat, left, right, root;
  int32_t base = 0;
  for (const auto &t : trees) {
    root.push_back(base);
    for (size_t i = 0; i < t.feat.size(); ++i) {
      feat.push_back(t.feat[i]);
      left.push_back(t.feat[i] < 0 ? -1 : base + t.left[i]);
      right.push_back(t.feat[i] < 0 ? -1 : base + t.right[i]);
      thr.push_back(thr0 + 0.01 * static_cast<double>(thr.size()));
      val.push_back(t.feat[i] < 0 ? 1.0 + 0.01 * static_cast<double>(i) : 0.0);
    }
    base += static_cast<int32_t>(t.feat.size());
  }
  if (roots_override)
    root = *roots_override;
  dgf_test::TempFile path(".reranker.bin");
  std::ofstream f(path.path(), std::ios::binary);
  f.write(magic, 8);
  const double baseline = 0.25;
  f.write(reinterpret_cast<const char *>(&baseline), 8);
  const int32_t n = base, nt = static_cast<int32_t>(root.size());
  f.write(reinterpret_cast<const char *>(&n), 4);
  f.write(reinterpret_cast<const char *>(&nt), 4);
  f.write(reinterpret_cast<const char *>(thr.data()), 8 * n);
  f.write(reinterpret_cast<const char *>(val.data()), 8 * n);
  f.write(reinterpret_cast<const char *>(feat.data()), 4 * n);
  f.write(reinterpret_cast<const char *>(left.data()), 4 * n);
  f.write(reinterpret_cast<const char *>(right.data()), 4 * n);
  f.write(reinterpret_cast<const char *>(root.data()), 4 * nt);
  return path;
}

const Tree kStump{{0, -1, -1}, {1, -1, -1}, {2, -1, -1}};

bool rrnk_loads(const std::vector<Tree> &trees,
                const std::vector<int32_t> *roots = nullptr) {
  const auto p = write_rrnk(trees, roots);
  bool ok = true;
  try {
    dgf::GbmForest::load(p);
  } catch (const std::runtime_error &) {
    ok = false;
  }
  return ok;
}

} // namespace

TEST(GbmForestLoad, AcceptsWellFormedTrees) {
  const auto p = write_rrnk({kStump, kStump});
  const auto g = dgf::GbmForest::load(p);
  EXPECT_EQ(g.root.size(), 2u);
  EXPECT_EQ(g.nodes.size(), 6u);
  EXPECT_EQ(g.nodes[3].left, 4);
}

// A file without the DGFRRNK2 magic is refused.
TEST(GbmForestLoad, RejectsUnknownMagic) {
  const auto p1 = write_rrnk({kStump}, nullptr, "NOTAGBM!");
  try {
    dgf::GbmForest::load(p1);
    FAIL() << "a file with an unknown magic loaded";
  } catch (const std::runtime_error &e) {
    EXPECT_NE(std::string(e.what()).find("bad magic"), std::string::npos);
  }
}

TEST(GbmForestLoad, RejectsBackEdge) {
  // node 1 splits again and points back at the root: an endless descent
  Tree cyc{{0, 1, -1}, {1, 0, -1}, {2, 2, -1}};
  EXPECT_FALSE(rrnk_loads({cyc}));
  Tree self{{0, -1, -1}, {0, -1, -1}, {2, -1, -1}};
  EXPECT_FALSE(rrnk_loads({self}));
}

TEST(GbmForestLoad, RejectsChildInAnotherTree) {
  Tree escape{{0, -1, -1}, {1, -1, -1}, {4, -1, -1}}; // 4: the next tree
  EXPECT_FALSE(rrnk_loads({escape, kStump}));
}

TEST(GbmForestLoad, RejectsBadRoots) {
  const std::vector<int32_t> unsorted{3, 0};
  EXPECT_FALSE(rrnk_loads({kStump, kStump}, &unsorted));
  const std::vector<int32_t> not_zero{1};
  EXPECT_FALSE(rrnk_loads({kStump}, &not_zero));
}

namespace {
nlohmann::json partial_model(const std::vector<int> &left,
                             const std::vector<int> &right,
                             const std::vector<int> &is_leaf) {
  const size_t n = left.size();
  nlohmann::json t;
  t["feature"] = std::vector<int>(n, 0);
  t["threshold"] = std::vector<double>(n, 0.5);
  t["missing_left"] = std::vector<int>(n, 0);
  t["left"] = left;
  t["right"] = right;
  t["is_leaf"] = is_leaf;
  t["value"] = std::vector<double>(n, 1.0);
  nlohmann::json m;
  m["link"] = "sigmoid";
  m["baseline"] = 0.0;
  m["n_features"] = 1;
  m["trees"] = nlohmann::json::array({t});
  return m;
}
} // namespace

TEST(PartialForestLoad, AcceptsStumpRejectsBackEdge) {
  dgf::partial::Forest ok;
  const auto good = partial_model({1, -1, -1}, {2, -1, -1}, {0, 1, 1});
  EXPECT_NO_THROW(ok.load(&good, 1));
  dgf::partial::Forest bad;
  const auto cyc = partial_model({1, 0, -1}, {2, 2, -1}, {0, 0, 1});
  EXPECT_THROW(bad.load(&cyc, 1), std::runtime_error);
}
