// partial-gene post-processing, CPU reference implementation: codon sets,
// 3'-open enumeration and the assets (parameters, GBM forests, hexamer table,
// bundle loading and checks).
// Contract: the Python reference gene_finder.inference.post_processing.
// partial_genes and wiki/Partial-Genes.md; the section
// numbers in the comments are listed in include/dgf/partial_genes.hpp.

#include "partial_genes_internal.hpp"

#include "codon_index.cuh"
#include "gbm_common.hpp"

#include <exception>
#include <new>

namespace dgf {
namespace partial {

namespace {

const char *const kF5Names[kNumF5] = {
    "open_len",      "frame",      "frag_len", "llr",
    "llr_max_other", "llr_delta",  "llr_rank", "llr_mean_other",
    "gc_region",     "gc3_region", "gc_frag",  "n_starts",
    "m0_score",      "m0_relpos",  "m0_comp",  "m0_p3comp"};
const char *const kF3Names[kNumF3] = {"len",
                                      "frag_len",
                                      "fully_open",
                                      "start_from_edge",
                                      "start_from_upstop",
                                      "n_upstream_starts",
                                      "llr",
                                      "llr_max_other",
                                      "llr_delta",
                                      "llr_rank",
                                      "gc_frag",
                                      "m0_p3score"};
const char *const kFFNames[kNumFF] = {"len",           "frag_len",  "llr",
                                      "llr_max_other", "llr_delta", "llr_rank",
                                      "gc_frag",       "p3max"};

// ---------------------------------------------------------------------------
// SHA-256 (FIPS 180-4), for the bundle / hexamer-table integrity checks
// ---------------------------------------------------------------------------
class Sha256 {
public:
  Sha256() { reset(); }
  void update(const unsigned char *p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
      buf_[blen_++] = p[i];
      if (blen_ == 64) {
        block(buf_);
        bits_ += 512;
        blen_ = 0;
      }
    }
  }
  std::string hex() {
    uint64_t total = bits_ + (uint64_t)blen_ * 8;
    unsigned char pad = 0x80;
    update(&pad, 1);
    unsigned char z = 0;
    while (blen_ != 56)
      update(&z, 1);
    unsigned char len[8];
    for (int i = 0; i < 8; ++i)
      len[i] = (unsigned char)(total >> (56 - 8 * i));
    update(len, 8);
    static const char *d = "0123456789abcdef";
    std::string out;
    for (uint32_t v : h_)
      for (int s = 28; s >= 0; s -= 4)
        out += d[(v >> s) & 15];
    return out;
  }

private:
  static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
  void reset() {
    static const uint32_t h0[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372,
                                   0xa54ff53a, 0x510e527f, 0x9b05688c,
                                   0x1f83d9ab, 0x5be0cd19};
    std::memcpy(h_, h0, sizeof(h_));
    bits_ = 0;
    blen_ = 0;
  }
  void block(const unsigned char *p) {
    static const uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
        0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
        0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
        0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
        0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 |
             (uint32_t)p[4 * i + 2] << 8 | (uint32_t)p[4 * i + 3];
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5],
             g = h_[6], h = h_[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      uint32_t ch = (e & f) ^ (~e & g);
      uint32_t t1 = h + S1 + ch + k[i] + w[i];
      uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t t2 = S0 + mj;
      h = g;
      g = f;
      f = e;
      e = d + t1;
      d = c;
      c = b;
      b = a;
      a = t1 + t2;
    }
    h_[0] += a;
    h_[1] += b;
    h_[2] += c;
    h_[3] += d;
    h_[4] += e;
    h_[5] += f;
    h_[6] += g;
    h_[7] += h;
  }
  uint32_t h_[8];
  uint64_t bits_;
  unsigned char buf_[64];
  size_t blen_;
};

std::string read_file(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f)
    throw std::runtime_error("partial genes: cannot open " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

std::string sha256_bytes(const std::string &s) {
  Sha256 h;
  h.update(reinterpret_cast<const unsigned char *>(s.data()), s.size());
  return h.hex();
}

} // namespace

// ===========================================================================
// Codons + 3'-open enumeration
// ===========================================================================

CodonSets CodonSets::for_table(int table) {
  if (!supported(table))
    throw std::invalid_argument(
        "partial genes: unsupported genetic code " + std::to_string(table) +
        " (partial genes support tables 11, 4, 15 and 25)");
  const detail::CodonMasks m = detail::codon_masks(table);
  CodonSets c;
  for (int i = 0; i < 64; ++i) {
    c.start[i] = static_cast<uint8_t>((m.start >> i) & 1);
    c.stop[i] = static_cast<uint8_t>((m.stop >> i) & 1);
  }
  return c;
}

void enumerate_open3(const std::string &seq, const CodonSets &codons,
                     std::vector<Open3Candidate> &out) {
  const int n = static_cast<int>(seq.size());
  if (n < kMinLen)
    return;
  auto codon = [&](int st, int p) -> int {
    uint8_t a, b, c;
    if (st == 1) {
      a = base_code(seq[p]);
      b = base_code(seq[p + 1]);
      c = base_code(seq[p + 2]);
    } else {
      a = comp_code(base_code(seq[n - 1 - p]));
      b = comp_code(base_code(seq[n - 2 - p]));
      c = comp_code(base_code(seq[n - 3 - p]));
    }
    if ((a | b | c) & 4)
      return -1;
    return a << 4 | b << 2 | c;
  };
  for (int st : {1, -1}) {
    for (int f = 0; f < 3; ++f) {
      const int E = n - ((n - f) % 3); // frame-aligned oriented 3' end
      for (int p = E - 3; p >= f; p -= 3) {
        const int c = codon(st, p);
        if (c >= 0 && codons.stop[c])
          break;
        if (c >= 0 && codons.start[c] && E - p >= kMinLen) {
          if (st == 1)
            out.push_back({p, E, 1, static_cast<int8_t>(f)});
          else
            out.push_back({n - E, n - p, -1, static_cast<int8_t>(f)});
        }
      }
    }
  }
}

// ===========================================================================
// Assets
// ===========================================================================

void Params::set(const std::string &kv) {
  const auto eq = kv.find('=');
  if (eq == std::string::npos)
    throw std::invalid_argument(
        "partial genes: --partial-param expects key=value, got '" + kv + "'");
  const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
  auto bad = [&](const char *expect) {
    return std::invalid_argument("partial genes: --partial-param " + k +
                                 ": expected " + expect + ", got '" + v + "'");
  };
  // whole-string numeric parses (std::stod alone accepts "0.5abc" and throws a
  // bare "stod" on "abc")
  auto num = [&]() {
    size_t pos = 0;
    double x = 0;
    try {
      x = std::stod(v, &pos);
    } catch (const std::exception &) {
      throw bad("a number");
    }
    if (pos != v.size() || !std::isfinite(x))
      throw bad("a number");
    return x;
  };
  auto integer = [&](long long lo, long long hi) {
    size_t pos = 0;
    long long x = 0;
    try {
      x = std::stoll(v, &pos);
    } catch (const std::exception &) {
      throw bad("an integer");
    }
    if (pos != v.size())
      throw bad("an integer");
    if (x < lo || x > hi)
      throw bad(("an integer in [" + std::to_string(lo) + ", " +
                 std::to_string(hi) + "]")
                    .c_str());
    return x;
  };
  auto boolean = [&]() {
    if (v == "1" || v == "true" || v == "True" || v == "yes")
      return true;
    if (v == "0" || v == "false" || v == "False" || v == "no")
      return false;
    throw bad("1/0/true/false/yes/no");
  };
  auto backend = [&]() {
    if (v == "auto" || v == "-1")
      return -1;
    if (v == "cpu" || v == "0")
      return 0;
    if (v == "cuda" || v == "1")
      return 1;
    throw bad("auto, cpu or cuda");
  };
  if (k == "tp5")
    tp5 = num();
  else if (k == "s5")
    s5 = num();
  else if (k == "dc")
    dc = num();
  else if (k == "tp3")
    tp3 = num();
  else if (k == "use_p3")
    use_p3 = boolean();
  else if (k == "s53")
    s53 = num();
  else if (k == "t53")
    t53 = num();
  else if (k == "lock_min_len")
    lock_min_len = integer(0, std::numeric_limits<int64_t>::max());
  else if (k == "gbm_backend")
    gbm_backend = backend();
  else if (k == "open3_backend")
    open3_backend = backend();
  else if (k == "gbm_gpu_min_rows")
    gbm_gpu_min_rows =
        static_cast<long>(integer(0, std::numeric_limits<long>::max()));
  else if (k == "stream")
    stream = boolean() ? 1 : 0;
  else if (k == "stream_threads")
    stream_threads = static_cast<int>(integer(0, 4096));
  else if (k == "stream_rerank")
    stream_rerank = boolean() ? 1 : 0;
  else
    throw std::invalid_argument(
        "partial genes: unknown --partial-param '" + k +
        "' (tp5, s5, dc, tp3, use_p3, s53, t53, lock_min_len, gbm_backend, "
        "open3_backend, gbm_gpu_min_rows, stream, stream_threads, "
        "stream_rerank)");
}

void Forest::load(const void *jm, int expect_features) {
  const json &m = *static_cast<const json *>(jm);
  if (m.at("link").get<std::string>() != "sigmoid")
    throw std::runtime_error("partial genes: unsupported GBM link");
  baseline_ = m.at("baseline").get<double>();
  n_features_ = m.at("n_features").get<int>();
  if (n_features_ != expect_features)
    throw std::runtime_error("partial genes: GBM feature count mismatch");
  root_.clear();
  feature_.clear();
  left_.clear();
  right_.clear();
  threshold_.clear();
  value_.clear();
  missing_left_.clear();
  is_leaf_.clear();
  for (const auto &t : m.at("trees")) {
    const auto &fe = t.at("feature"), &th = t.at("threshold"),
               &ml = t.at("missing_left"), &le = t.at("left"),
               &ri = t.at("right"), &lf = t.at("is_leaf"), &va = t.at("value");
    const size_t nn = fe.size();
    if (nn == 0 || th.size() != nn || ml.size() != nn || le.size() != nn ||
        ri.size() != nn || lf.size() != nn || va.size() != nn)
      throw std::runtime_error("partial genes: malformed GBM tree");
    const int32_t off = static_cast<int32_t>(feature_.size());
    root_.push_back(off);
    for (size_t i = 0; i < nn; ++i) {
      const bool leaf = lf[i].get<int>() != 0;
      const int f = fe[i].get<int>(), l = le[i].get<int>(),
                r = ri[i].get<int>();
      if (!leaf && (f < 0 || f >= n_features_ ||
                    !detail::gbm_children_ok(static_cast<int64_t>(i), l, r,
                                             static_cast<int64_t>(nn))))
        throw std::runtime_error("partial genes: GBM node index out of range");
      feature_.push_back(f);
      left_.push_back(off + l);
      right_.push_back(off + r);
      threshold_.push_back(th[i].get<double>());
      value_.push_back(va[i].get<double>());
      missing_left_.push_back(ml[i].get<int>() != 0);
      is_leaf_.push_back(leaf);
    }
  }
  // exact uint8 binning for the GPU backend (Forest::bin_row)
  thr_sorted_.assign(n_features_, {});
  for (size_t i = 0; i < feature_.size(); ++i)
    if (!is_leaf_[i])
      thr_sorted_[feature_[i]].push_back(threshold_[i]);
  binnable_ = true;
  for (auto &t : thr_sorted_) {
    for (double v : t)
      binnable_ = binnable_ && !std::isnan(v);
    if (!binnable_)
      break;
    std::sort(t.begin(), t.end());
    t.erase(std::unique(t.begin(), t.end()), t.end());
    binnable_ = binnable_ && t.size() < kNanBin; // bins 0..m, m <= 254
  }
  thr_pad_.assign(static_cast<size_t>(n_features_) * 255,
                  std::numeric_limits<double>::infinity());
  for (int f = 0; f < n_features_ && binnable_; ++f)
    std::copy(thr_sorted_[f].begin(), thr_sorted_[f].end(),
              thr_pad_.begin() + static_cast<size_t>(f) * 255);
  thr_bin_.assign(feature_.size(), 0);
  for (size_t i = 0; i < feature_.size() && binnable_; ++i)
    if (!is_leaf_[i]) {
      const auto &t = thr_sorted_[feature_[i]];
      thr_bin_[i] = static_cast<uint8_t>(
          std::lower_bound(t.begin(), t.end(), threshold_[i]) - t.begin());
    }
}

void Forest::flatten(std::vector<BinNode> &nodes, std::vector<double> &values,
                     std::vector<int32_t> &roots) const {
  const int32_t base = static_cast<int32_t>(nodes.size());
  for (int32_t r : root_)
    roots.push_back(base + r);
  for (size_t i = 0; i < feature_.size(); ++i) {
    BinNode nd;
    if (is_leaf_[i]) {
      nd.f = -1;
      nd.tb = 0;
      nd.ml = 0;
      nd.l = nd.r = -1;
    } else {
      nd.f = static_cast<int16_t>(feature_[i]);
      nd.tb = thr_bin_[i];
      nd.ml = missing_left_[i] != 0;
      nd.l = base + left_[i];
      nd.r = base + right_[i];
    }
    nodes.push_back(nd);
    values.push_back(is_leaf_[i] ? value_[i] : 0.0);
  }
}

void Forest::bin_row(const double *x, uint8_t *out) const {
  // Branchless count of thresholds < v over the per-feature table padded to
  // 255 entries with +inf (pads are never < v, so the count is #{t_j < v}).
  for (int f = 0; f < n_features_; ++f) {
    const double v = x[f];
    const double *t = thr_pad_.data() + static_cast<size_t>(f) * 255;
    unsigned pos = 0;
    for (unsigned step = 128; step > 0; step >>= 1)
      pos += (t[pos + step - 1] < v) ? step : 0u;
    out[f] = std::isnan(v) ? kNanBin : static_cast<uint8_t>(pos);
  }
}

double Forest::raw(const double *x) const {
  double r = baseline_;
  const size_t nt = root_.size();
  for (size_t t = 0; t < nt; ++t) {
    int32_t i = root_[t];
    while (!is_leaf_[i]) {
      const double v = x[feature_[i]];
      const bool go_left =
          std::isnan(v) ? missing_left_[i] != 0 : v <= threshold_[i];
      i = go_left ? left_[i] : right_[i];
    }
    r += value_[i];
  }
  return r;
}

double Forest::proba(const double *x) const {
  return 1.0 / (1.0 + std::exp(-raw(x)));
}

void HexTable::load(const std::string &path) {
  const std::string b = read_file(path);
  if (b.size() < 24 || std::memcmp(b.data(), "DGFV3HEX", 8) != 0)
    throw std::runtime_error("partial genes: bad hexamer table magic: " + path);
  uint32_t ver, g, h;
  int32_t sc;
  std::memcpy(&ver, b.data() + 8, 4);
  std::memcpy(&g, b.data() + 12, 4);
  std::memcpy(&h, b.data() + 16, 4);
  std::memcpy(&sc, b.data() + 20, 4);
  if (ver != 1 || h != 4096 || sc != kHexScaleLog2 || g == 0 || g > 10000)
    throw std::runtime_error(
        "partial genes: unsupported hexamer table header: " + path);
  const size_t need = 24 + 8 * (size_t)g + 4 * (size_t)g * 4096;
  if (b.size() != need)
    throw std::runtime_error("partial genes: hexamer table size mismatch: " +
                             path);
  grid_.resize(g);
  q_.resize((size_t)g * 4096);
  std::memcpy(grid_.data(), b.data() + 24, 8 * (size_t)g);
  std::memcpy(q_.data(), b.data() + 24 + 8 * (size_t)g, 4 * q_.size());
}

int HexTable::row_for_gc(double gc) const {
  int best = 0;
  double bd = std::fabs(grid_[0] - gc);
  for (size_t g = 1; g < grid_.size(); ++g) {
    const double d = std::fabs(grid_[g] - gc);
    if (d < bd) {
      bd = d;
      best = static_cast<int>(g);
    }
  }
  return best;
}

std::string sha256_file(const std::string &path) {
  return sha256_bytes(read_file(path));
}

std::shared_ptr<Bundle> Bundle::load(const std::string &dir_in) {
  static_assert(sizeof(double) == 8, "IEEE double required");
  {
    const uint32_t one = 1;
    unsigned char c;
    std::memcpy(&c, &one, 1);
    if (c != 1)
      throw std::runtime_error("partial genes: assets are little-endian");
  }
  auto b = std::make_shared<Bundle>();
  std::string dir = dir_in;
  while (dir.size() > 1 && dir.back() == '/')
    dir.pop_back();
  b->dir = dir;
  const std::string jpath = dir + "/v3_bundle.json";
  const std::string text = read_file(jpath);
  b->sha256 = sha256_bytes(text);
  auto fail = [&](const std::string &what) {
    throw std::runtime_error("partial genes: " + jpath + ": " + what);
  };
  // malformed JSON / a missing or mistyped key: name the file
  try {
    const json d = json::parse(text);
    if (d.value("format", "") != "dgf-v3-bundle" || d.value("version", 0) != 1)
      fail("not a dgf-v3-bundle v1");
    b->base_model = d.value("base_model", "");

    const json &p = d.at("params");
    b->params.tp5 = p.at("tp5").get<double>();
    b->params.s5 = p.at("s5").get<double>();
    b->params.dc = p.at("dc").get<double>();
    b->params.tp3 = p.at("tp3").get<double>();
    b->params.use_p3 = p.at("use_p3").get<bool>();
    b->params.s53 = p.at("s53").get<double>();
    b->params.t53 = p.at("t53").get<double>();
    b->params.lock_min_len = p.at("lock_min_len").get<int64_t>();

    const auto &le = d.at("length_edges"), &lt = d.at("length_thresholds");
    if (le.size() != 5 || lt.size() != 5)
      fail("expected 5 length bins");
    for (int i = 0; i < 5; ++i) {
      b->len_edges[i] = le[i].get<int>();
      b->len_thr[i] = lt[i].get<double>();
    }
    if (b->len_edges[0] != 0)
      fail("length_edges must start at 0");

    const json &c = d.at("constants");
    if (c.at("MINLEN").get<int>() != kMinLen ||
        c.at("MIN_INSIDE").get<int>() != kMinInside ||
        c.at("OVL_COMP").get<int>() != kOvlComp ||
        c.at("WIS_BUDGET").get<int>() != kWisBudget ||
        c.at("N_START_MIN_DIST").get<int>() != kNStartMinDist ||
        c.at("NO_ROW_SCORE").get<double>() != kNoRowScore ||
        c.at("NO_ROW_RELPOS").get<double>() != kNoRowRelpos)
      fail("constants differ from the compiled ones");
    if (d.at("hexamer_scale_log2").get<int>() != kHexScaleLog2)
      fail("hexamer scale mismatch");

    const json &cod = d.at("codons");
    if (cod.at("starts") != json({"ATG", "GTG", "TTG"}) ||
        cod.at("stops").at("11") != json({"TAA", "TAG", "TGA"}) ||
        cod.at("stops").at("4") != json({"TAA", "TAG"}) ||
        cod.at("stops").at("25") != json({"TAA", "TAG"}))
      fail("codon sets differ from the compiled ones");

    const json &fe = d.at("features");
    auto check_names = [&](const char *key, const char *const *names, int nf) {
      const json &a = fe.at(key);
      if ((int)a.size() != nf)
        fail(std::string("feature count mismatch for ") + key);
      for (int i = 0; i < nf; ++i)
        if (a[i].get<std::string>() != names[i])
          fail(std::string("feature order mismatch for ") + key);
    };
    check_names("open5", kF5Names, kNumF5);
    check_names("open3", kF3Names, kNumF3);
    check_names("both_open", kFFNames, kNumFF);

    const json &mo = d.at("models");
    b->open5.load(&mo.at("open5"), kNumF5);
    b->open3.load(&mo.at("open3"), kNumF3);
    b->both_open.load(&mo.at("both_open"), kNumFF);

    const std::string hpath =
        dir + "/" + d.at("hexamer_table").get<std::string>();
    if (sha256_file(hpath) != d.at("hexamer_table_sha256").get<std::string>())
      fail("hexamer table sha256 mismatch (" + hpath + ")");
    b->hex.load(hpath);
  } catch (const json::exception &e) {
    fail(std::string("malformed bundle: ") + e.what());
  }
  return b;
}

double Bundle::threshold_for_length(int len) const {
  int i = 4;
  while (i > 0 && len < len_edges[i])
    --i;
  return len_thr[i];
}

void Bundle::check_engine_bins(const std::vector<LengthBin> &bins) const {
  bool ok = bins.size() == 5;
  for (int i = 0; ok && i < 5; ++i) {
    const int mx = i < 4 ? len_edges[i + 1] : std::numeric_limits<int>::max();
    ok = bins[i].max_length == mx &&
         bins[i].threshold == static_cast<float>(len_thr[i]);
  }
  if (!ok) {
    auto fmt_bins = [](const std::vector<std::pair<std::string, double>> &v) {
      std::string o = "[";
      char buf[64];
      for (size_t i = 0; i < v.size(); ++i) {
        std::snprintf(buf, sizeof buf, "%s[%s,%.6g]", i ? "," : "",
                      v[i].first.c_str(), v[i].second);
        o += buf;
      }
      return o + "]";
    };
    std::vector<std::pair<std::string, double>> mine, eng;
    for (int i = 0; i < 5; ++i)
      mine.emplace_back(i < 4 ? std::to_string(len_edges[i + 1]) : "null",
                        len_thr[i]);
    for (const auto &x : bins)
      eng.emplace_back(x.max_length == std::numeric_limits<int>::max()
                           ? std::string("null")
                           : std::to_string(x.max_length),
                       static_cast<double>(x.threshold));
    throw std::invalid_argument(
        "--partial-genes: the engine's base length-threshold bins " +
        fmt_bins(eng) + " differ from the bins the partial-gene assets (" +
        dir + ", base_model '" + base_model + "') were fitted under " +
        fmt_bins(mine) +
        "; use the engine of that model and do not override --length-bins");
  }
}

void check_engine_config(const PostProcessConfig &cfg, const Bundle &b) {
  if (!cfg.wis_enabled || !cfg.wis_cross_strand ||
      cfg.wis_weight_fn != "score_x_length" ||
      cfg.wis_overlap_budget != kWisBudget)
    throw std::invalid_argument(
        "--partial-genes requires the default WIS (cross-strand, "
        "score_x_length, --overlap-budget " +
        std::to_string(kWisBudget) + ")");
  if (!cfg.length_threshold_enabled)
    throw std::invalid_argument(
        "--partial-genes requires the length-conditional thresholds");
  b.check_engine_bins(cfg.length_threshold_bins);
}

Prepared prepare(
    const PipelineConfig &cfg, const std::string &engine_path,
    const std::string &assets_dir, bool verify_sidecar_sha,
    const std::vector<std::string> &overrides,
    const std::function<std::shared_ptr<Bundle>(const std::string &)> &load) {
  Prepared p;
  p.assets_dir =
      !assets_dir.empty()
          ? assets_dir
          : PipelineConfig::default_partial_assets_dir(cfg, engine_path);
  if (p.assets_dir.empty())
    throw std::invalid_argument(
        "--partial-genes: no partial-gene assets for this engine (deploy "
        "the checkpoint with its <ckpt-stem>.partial/ assets, or pass "
        "--partial-assets <dir>)");
  if (!load)
    for (const char *file : {"/v3_bundle.json", "/v3_hexamer.bin"})
      if (!std::ifstream(p.assets_dir + file).good())
        throw std::invalid_argument("--partial-genes: cannot open " +
                                    p.assets_dir + file);
  try {
    p.bundle = load ? load(p.assets_dir) : Bundle::load(p.assets_dir);
  } catch (const std::bad_alloc &) {
    throw;
  } catch (const std::exception &e) { // damaged: unavailable, as if missing
    throw std::invalid_argument("--partial-genes: cannot use the assets in " +
                                p.assets_dir + ": " + e.what());
  }
  // Assets recorded in the sidecar by `gene-finder deploy` must be the ones
  // deployed (a hand-edited / replaced bundle is refused).
  if (verify_sidecar_sha && !cfg.partial_assets_sha256.empty() &&
      p.assets_dir == cfg.partial_assets_sidecar_dir &&
      p.bundle->sha256 != cfg.partial_assets_sha256)
    throw std::invalid_argument(
        "--partial-genes: " + p.assets_dir +
        "/v3_bundle.json does not match the sha256 recorded in the "
        "sidecar (redeploy, or pass --partial-assets explicitly)");
  p.params = p.bundle->params;
  for (const auto &kv : overrides)
    p.params.set(kv);
  check_engine_config(cfg.post_process, *p.bundle);
  check_orf_length_window(cfg.min_orf_len, cfg.max_orf_len,
                          PipelineConfig().max_orf_len);
  // (a re-ranker keeps the per-stop argmax on whatever the flag: Impl::Impl)
  const bool reranker =
      cfg.gbm_reranker_enabled && !cfg.gbm_reranker_path.empty();
  if (!(cfg.keep_argmax_with_wis || reranker) || cfg.save_all_orfs ||
      cfg.top_k_per_stop_frame > 0)
    throw std::invalid_argument(
        "--partial-genes needs the per-stop argmax (no "
        "--no-keep-argmax-with-wis), no --all-orfs and no "
        "--top-k-per-stop-frame");
  if (!engine_path.empty() &&
      engine_path.find(p.bundle->base_model) == std::string::npos)
    detail::log_warn(
        "the partial-gene assets were fitted to the raw scores of '",
        p.bundle->base_model, "'; engine ", engine_path,
        " does not look like it");
  return p;
}

std::vector<GenePrediction>
run(const Prepared &prep, const std::vector<GenePrediction> &preds,
    const std::vector<std::string> &contigs, int table,
    const PostProcessConfig &cfg, int device, Stats *stats, DumpWriter *dump,
    const std::vector<std::string> *names,
    const std::vector<std::uint8_t> &contig_tables) {
  Params prm = prep.params;
  prm.gbm_device = device;
  return apply_partial_genes(preds, contigs, table, cfg, *prep.bundle, prm,
                             stats, dump, names, contig_tables);
}

void check_orf_length_window(int min_len, int max_len, int default_max_len) {
  if (min_len != kMinLen || max_len < default_max_len)
    throw std::invalid_argument(
        "--partial-genes: the partial-gene assets were fitted with the ORF "
        "length window -m/--min-orf " +
        std::to_string(kMinLen) + " (the assets' MINLEN) and -M/--max-orf " +
        std::to_string(default_max_len) +
        " (the default; a larger -M is accepted); got -m " +
        std::to_string(min_len) + " -M " + std::to_string(max_len) +
        " (drop -m, and give -M >= " + std::to_string(default_max_len) +
        " or drop it)");
}

} // namespace partial
} // namespace dgf
