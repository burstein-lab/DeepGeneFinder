// Coding-potential GBM re-ranker - GPU coding feature + device forest. Parity
// target: gene_finder/preprocess/coding_potential.py (validated bit-exact vs
// the Python reference).
//
// Device kernels (coding_reranker_kernels.cu) mirror the Python path: hexamer
// tracks (per position), background + coding histograms (the latter over the
// long ORFs that self-train each contig's coding table), and the per-survivor
// coding score + forest. The score kernel sums the in-frame hexamer log-ratios
// directly over each ORF's coding interval [start, stop-3) - the closed form of
// the Python "mean of per-frame prefix differences", so no strided
// cumsum/prefix arrays are needed on device. The batched driver
// (coding_reranker_batch.cu) handles many contigs per launch and reuses its
// device scratch (grow-only).

#include "coding_reranker_internal.cuh"

namespace dgf {

// ------------------------------------------------------------------ GbmForest
// ------

GbmForest GbmForest::load(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f)
    throw std::runtime_error("coding re-ranker: cannot open " + path);
  char magic[8] = {};
  f.read(magic, 8);
  // DGFRRNK2: f64 thresholds + leaf values (sklearn's own, bit-exact).
  if (std::strncmp(magic, "DGFRRNK2", 8) != 0)
    throw std::runtime_error("coding re-ranker: bad magic in " + path +
                             " (expected DGFRRNK2; re-create it with "
                             "gene-finder tune-reranker)");
  GbmForest g;
  int32_t n = 0, nt = 0;
  f.read(reinterpret_cast<char *>(&g.baseline), sizeof(double));
  f.read(reinterpret_cast<char *>(&n), sizeof(int32_t));
  f.read(reinterpret_cast<char *>(&nt), sizeof(int32_t));
  if (!f || n < 0 || nt < 0 || n > (1 << 26) || nt > n)
    throw std::runtime_error("coding re-ranker: bad header in " + path);
  std::vector<double> thr, value;
  std::vector<int32_t> feat, left, right;
  auto rd_f = [&](std::vector<double> &v, int m) {
    v.resize(m);
    f.read(reinterpret_cast<char *>(v.data()), (long)m * 8);
  };
  auto rd_i = [&](std::vector<int32_t> &v, int m) {
    v.resize(m);
    f.read(reinterpret_cast<char *>(v.data()), (long)m * 4);
  };
  rd_f(thr, n);
  rd_f(value, n);
  rd_i(feat, n);
  rd_i(left, n);
  rd_i(right, n);
  rd_i(g.root, nt);
  if (!f)
    throw std::runtime_error("coding re-ranker: truncated " + path);
  if (f.peek() != std::char_traits<char>::eof())
    throw std::runtime_error("coding re-ranker: trailing bytes in " + path);
  // Trees are stored back to back: tree t owns nodes [root[t], root[t + 1])
  // (the last one up to n), as Reranker.save_binary writes them.
  for (int32_t t = 0; t < nt; ++t)
    if (g.root[t] >= n ||
        (t == 0 ? g.root[0] != 0 : g.root[t] <= g.root[t - 1]))
      throw std::runtime_error("coding re-ranker: bad root in " + path);
  g.nodes.resize(n); // pack SoA -> AoS for cache-local descent
  for (int32_t t = 0; t < nt; ++t) {
    const int32_t end = t + 1 < nt ? g.root[t + 1] : n;
    for (int32_t i = g.root[t]; i < end; ++i) {
      if (feat[i] >= 6 ||
          (feat[i] >= 0 && !detail::gbm_children_ok(i, left[i], right[i], end)))
        throw std::runtime_error("coding re-ranker: bad node in " + path);
      g.nodes[i] = {thr[i], value[i], feat[i], left[i], right[i]};
    }
  }
  if (nt == 0 && n != 0)
    throw std::runtime_error("coding re-ranker: nodes without a tree in " +
                             path);
  return g;
}

// ------------------------------------------------------------------
// CodingReranker ----
// (the batched re-score: coding_reranker_batch.cu)

CodingReranker::CodingReranker() = default;
CodingReranker::CodingReranker(const std::string &bin_path)
    : forest_(GbmForest::load(bin_path)) {}
CodingReranker::~CodingReranker() = default;

} // namespace dgf
