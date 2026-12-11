// partial-gene post-processing, CPU reference implementation: one contig
// (sections 3-8: sequence context, features, GBM scoring, calling).
// Contract: the Python reference gene_finder.inference.post_processing.
// partial_genes. "Section N" in the comments: the numbered list in
// include/dgf/partial_genes.hpp.

#include "partial_genes_internal.hpp"

namespace dgf {
namespace partial {

namespace {

constexpr double kHexScale = 1.0 / 16777216.0; // 2^-24, exact

// ---------------------------------------------------------------------------
// Per-contig sequence context (section 3)
// ---------------------------------------------------------------------------
// Base-code lookup tables: f = base_code(byte), r = comp_code(base_code(byte)).
struct CodeLut {
  uint8_t f[256], r[256];
  CodeLut() {
    for (int i = 0; i < 256; ++i) {
      f[i] = base_code(static_cast<char>(i));
      r[i] = comp_code(f[i]);
    }
  }
};
const CodeLut kLut;

// Count of C/G bytes (any case) == count of base codes 1/2. Vectorizes.
int64_t count_gc(const unsigned char *s, int n) {
  int64_t g = 0;
  for (int i = 0; i < n; ++i) {
    const unsigned char c = s[i] | 0x20;
    g += (c == 'c') | (c == 'g');
  }
  return g;
}

// Lazy context: oriented base codes are read from the sequence through a LUT
// (no full forward / revcomp code arrays -- long contigs only touch their
// edges), the GC is one vectorized pass.
struct Ctx {
  int n = 0;
  const unsigned char *s = nullptr;
  double gc = 0.0;
  const int32_t *tab = nullptr; // hexamer row for this contig's GC
  const CodonSets *cs = nullptr;

  void init(const std::string &seq, const HexTable &hex,
            const CodonSets &codons) {
    n = static_cast<int>(seq.size());
    s = reinterpret_cast<const unsigned char *>(seq.data());
    cs = &codons;
    const int64_t g = count_gc(s, n);
    gc = static_cast<double>(g) / static_cast<double>(std::max(1, n));
    tab = hex.row(hex.row_for_gc(gc));
  }
  uint8_t at(int st, int p) const {
    return st == 1 ? kLut.f[s[p]] : kLut.r[s[n - 1 - p]];
  }
  // 6-bit codon index at oriented p, -1 if any byte is not A/C/G/T.
  int codon(int st, int p) const {
    uint8_t a, b, c;
    if (st == 1) {
      a = kLut.f[s[p]];
      b = kLut.f[s[p + 1]];
      c = kLut.f[s[p + 2]];
    } else {
      a = kLut.r[s[n - 1 - p]];
      b = kLut.r[s[n - 2 - p]];
      c = kLut.r[s[n - 3 - p]];
    }
    if ((a | b | c) & 4)
      return -1;
    return a << 4 | b << 2 | c;
  }
  bool is_stop(int st, int p) const {
    const int c = codon(st, p);
    return c >= 0 && cs->stop[c];
  }
  bool is_start(int st, int p) const {
    const int c = codon(st, p);
    return c >= 0 && cs->start[c];
  }
  // meanLLR(st, lo, hi): codon-aligned hexamers at lo, lo+3, ... with
  // p + 6 <= hi and p < n - 5; invalid hexamers skipped; exact int64 sum.
  // Hexamer at p = codon(p) << 6 | codon(p + 3): each codon decoded once.
  double mean_llr(int st, int lo, int hi) const {
    const int m = n - 5;
    const int top = std::min(hi - 5, m);
    if (lo >= top)
      return 0.0;
    int64_t sum = 0, cnt = 0;
    int c0 = codon(st, lo);
    for (int p = lo; p < top; p += 3) {
      const int c1 = codon(st, p + 3);
      if ((c0 | c1) >= 0) {
        sum += tab[c0 << 6 | c1];
        cnt += 1;
      }
      c0 = c1;
    }
    if (cnt == 0)
      return 0.0;
    return (static_cast<double>(sum) / static_cast<double>(cnt)) * kHexScale;
  }
  // llr6 (section 3) -> llr block [this, max_other, delta, rank, mean_other].
  void llr_block(int st, int lo, int hi, double out[5]) const {
    const double th = mean_llr(st, lo, hi);
    double oth[5];
    oth[0] = mean_llr(st, lo + 1, hi);
    oth[1] = mean_llr(st, lo + 2, hi);
    const int olo = n - hi, ohi = n - lo;
    for (int k = 0; k < 3; ++k)
      oth[2 + k] = mean_llr(-st, olo + k, ohi);
    double mx = oth[0];
    for (int k = 1; k < 5; ++k)
      if (oth[k] > mx)
        mx = oth[k];
    int rank = 1;
    for (int k = 0; k < 5; ++k)
      rank += oth[k] > th;
    double sm = 0.0;
    for (int k = 0; k < 5; ++k)
      sm += oth[k];
    out[0] = th;
    out[1] = mx;
    out[2] = th - mx;
    out[3] = static_cast<double>(rank);
    out[4] = sm / 5.0;
  }
};

inline int stop_key(const RawRow &r) {
  return r.strand == 1 ? r.stop : r.start;
}

// Index of the C row with (strand, biological stop) == (st, key), or -1. The
// argmax leaves one row per key; the last match wins like the reference dict.
int find_row(const std::vector<RawRow> &C, int st, int key) {
  int found = -1;
  for (size_t i = 0; i < C.size(); ++i)
    if (C[i].strand == st && stop_key(C[i]) == key)
      found = static_cast<int>(i);
  return found;
}

} // namespace

// ===========================================================================
// One contig (sections 4-8)
// ===========================================================================

namespace {
// Per-thread calling scratch (no per-contig allocation).
struct CallScratch {
  std::vector<double> w, prob;
  std::vector<int32_t> a, b;
  std::vector<int8_t> st;
  std::vector<uint8_t> kind, emit, keep;
  WisScratch wis;
};
thread_local CallScratch sc;

} // namespace

void run_contig(const Bundle &bundle, const Params &prm, const ContigInput &in,
                ContigResult &out, bool keep_features, ContigTimes *times) {
  ContigTimes local;
  ContigTimes &tm = times ? *times : local;
  run_contig_features(bundle, prm, in, out, tm);
  {
    auto t0 = std::chrono::steady_clock::now();
    const size_t nG = out.groups.size(), nP = in.P3->size(),
                 nF = out.full.size();
    out.p5.resize(nG);
    out.p3.resize(nP);
    out.pfull.resize(nF);
    for (size_t g = 0; g < nG; ++g)
      out.p5[g] = bundle.open5.proba(out.X5.data() + g * kNumF5);
    for (size_t k = 0; k < nP; ++k)
      out.p3[k] = bundle.open3.proba(out.X3.data() + k * kNumF3);
    for (size_t k = 0; k < nF; ++k)
      out.pfull[k] = bundle.both_open.proba(out.XF.data() + k * kNumFF);
    tm.gbm += ms_since(t0);
  }
  run_contig_call(bundle, prm, in, out, keep_features, tm);
}

void run_contig_features(const Bundle &bundle, const Params &prm,
                         const ContigInput &in, ContigResult &out,
                         ContigTimes &tm) {
  using clk = std::chrono::steady_clock;
  const std::string &seq = *in.seq;
  const std::vector<RawRow> &C = *in.C;
  const std::vector<RawRow> &P3 = *in.P3;
  const int n = static_cast<int>(seq.size());
  const int nC = static_cast<int>(C.size());
  // Reuse the result's and this thread's buffers (no per-contig allocation).
  out.groups.clear();
  out.p5.clear();
  out.p3.clear();
  out.pfull.clear();
  out.full.clear();
  out.X5.clear();
  out.X3.clear();
  out.XF.clear();
  out.calls.clear();
  out.changed = false;
  out.lock = in.reranked || static_cast<int64_t>(n) >= prm.lock_min_len;

  // ---- sequence context, groups, full frames (sections 3, 4, 6) ----------
  // Every partial-gene object needs >= 90 bp, so shorter contigs skip the
  // features (output == base there, section 10).
  Ctx ctx;
  const CodonSets codons = CodonSets::for_table(in.table);
  const bool features = n >= kMinLen;
  if (features || prm.dc != 0.0) {
    auto t0 = clk::now();
    ctx.init(seq, bundle.hex, codons);
    tm.prep += ms_since(t0);
  }
  if (features) {
    auto t0 = clk::now();
    for (int st : {1, -1}) {
      for (int f = 0; f < 3; ++f) {
        int p = f;
        while (p + 3 <= n && !ctx.is_stop(st, p))
          p += 3;
        if (p + 3 > n)
          continue; // fully open frame (section 6)
        const int end = p + 3;
        if (end < kMinInside)
          continue;
        if (st == 1)
          out.groups.push_back({1, f, end, f, end});
        else
          out.groups.push_back({-1, f, end, n - end, n - f});
      }
    }
    for (int st : {1, -1}) {
      for (int f = 0; f < 3; ++f) {
        if (n - f < kMinLen)
          continue;
        const int end = f + 3 * ((n - f) / 3);
        bool open = true;
        for (int p = f; p <= end - 3; p += 3)
          if (ctx.is_stop(st, p)) {
            open = false;
            break;
          }
        if (!open)
          continue;
        if (st == 1)
          out.full.push_back({f, end, 1});
        else
          out.full.push_back({n - end, n - f, -1});
      }
    }
    tm.groups += ms_since(t0);
  }

  // ---- open5 features + p5 (section 4) ------------------------------------
  const size_t nG = out.groups.size();
  std::vector<double> &X5 = out.X5;
  X5.assign(nG * kNumF5, 0.0);
  std::vector<int> &grow = out.grow;
  grow.assign(nG, -1); // matching C row per group
  {
    auto t0 = clk::now();
    for (size_t g = 0; g < nG; ++g) {
      const Group5 &G = out.groups[g];
      const int st = G.strand, f = G.frame, end = G.end;
      double *x = X5.data() + g * kNumF5;
      const int olen = end - f;
      x[0] = olen;
      x[1] = f;
      x[2] = n;
      ctx.llr_block(st, f, end - 3, x + 3);
      int gcr = 0, gc3 = 0, n3 = 0;
      for (int q = f; q < end - 3; ++q) {
        const uint8_t c = ctx.at(st, q);
        gcr += (c == 1 || c == 2);
      }
      for (int q = f + 2; q < end - 3; q += 3) {
        const uint8_t c = ctx.at(st, q);
        gc3 += (c == 1 || c == 2);
        n3 += 1;
      }
      x[8] = static_cast<double>(gcr) /
             static_cast<double>(std::max(1, end - 3 - f));
      x[9] = static_cast<double>(gc3) / static_cast<double>(std::max(1, n3));
      x[10] = ctx.gc;
      int ns = 0;
      for (int q = end - kNStartMinDist; q >= f; q -= 3)
        ns += ctx.is_start(st, q);
      x[11] = ns;
      const int i = find_row(C, st, st == 1 ? G.hi : G.lo);
      grow[g] = i;
      if (i < 0) {
        x[12] = kNoRowScore;
        x[13] = kNoRowRelpos;
      } else {
        const int start_o = st == 1 ? C[i].start : n - C[i].stop;
        x[12] = static_cast<double>(C[i].score);
        x[13] = static_cast<double>(start_o - f) /
                static_cast<double>(std::max(1, olen));
      }
      double comp = 0.0;
      for (int j = 0; j < nC; ++j) {
        if (j == i)
          continue;
        const double sj = static_cast<double>(C[j].score);
        if (std::min(C[j].stop, G.hi) - std::max(C[j].start, G.lo) >=
                kOvlComp &&
            sj > comp)
          comp = sj;
      }
      double p3c = 0.0;
      for (const RawRow &r : P3) {
        const double sr = static_cast<double>(r.score);
        if (std::min(r.stop, G.hi) - std::max(r.start, G.lo) >= kOvlComp &&
            sr > p3c)
          p3c = sr;
      }
      x[14] = comp;
      x[15] = p3c;
    }
    tm.feat5 += ms_since(t0);
  }

  // ---- open3 features (section 5) -----------------------------------------
  const size_t nP = P3.size();
  std::vector<double> &X3 = out.X3;
  X3.assign(nP * kNumF3, 0.0);
  {
    auto t0 = clk::now();
    for (size_t k = 0; k < nP; ++k) {
      const RawRow &r = P3[k];
      const int st = r.strand;
      const int start_o = st == 1 ? r.start : n - r.stop;
      const int end_o = st == 1 ? r.stop : n - r.start;
      const int f = start_o % 3;
      double fully = 1.0;
      for (int p = f; p + 3 <= start_o; p += 3)
        if (ctx.is_stop(st, p)) {
          fully = 0.0;
          break;
        }
      int p = start_o - 3;
      while (p >= 0 && !ctx.is_stop(st, p))
        p -= 3;
      const int up_lo = p >= 0 ? p + 3 : f;
      int nst = 0;
      for (int q = up_lo; q < start_o; q += 3)
        nst += ctx.is_start(st, q);
      double blk[5];
      ctx.llr_block(st, start_o, end_o, blk);
      double *x = X3.data() + k * kNumF3;
      x[0] = end_o - start_o;
      x[1] = n;
      x[2] = fully;
      x[3] = start_o;
      x[4] = start_o - up_lo;
      x[5] = nst;
      x[6] = blk[0];
      x[7] = blk[1];
      x[8] = blk[2];
      x[9] = blk[3];
      x[10] = ctx.gc;
      x[11] = static_cast<double>(r.score);
    }
    tm.feat3 += ms_since(t0);
  }

  // ---- both-open features (section 6) -------------------------------------
  const size_t nF = out.full.size();
  std::vector<double> &XF = out.XF;
  XF.assign(nF * kNumFF, 0.0);
  {
    auto t0 = clk::now();
    for (size_t k = 0; k < nF; ++k) {
      const FullFrame &F = out.full[k];
      const int st = F.strand;
      const int f = st == 1 ? F.lo : n - F.hi;
      const int end = st == 1 ? F.hi : n - F.lo;
      double blk[5];
      ctx.llr_block(st, f, end, blk);
      bool have = false;
      double p3max = kNoRowScore;
      for (const RawRow &r : P3) {
        if (r.strand != st)
          continue;
        const int so = st == 1 ? r.start : n - r.stop;
        if (so % 3 != f)
          continue;
        const double v = static_cast<double>(r.score);
        if (!have || v > p3max) {
          p3max = v;
          have = true;
        }
      }
      double *x = XF.data() + k * kNumFF;
      x[0] = end - f;
      x[1] = n;
      x[2] = blk[0];
      x[3] = blk[1];
      x[4] = blk[2];
      x[5] = blk[3];
      x[6] = ctx.gc;
      x[7] = p3max;
    }
    tm.full += ms_since(t0);
  }

  // open5 flags of the C rows for the dc threshold shift (the calling stage
  // has no sequence context).
  if (prm.dc != 0.0) {
    auto t0 = clk::now();
    out.c_open5.assign(nC, 0);
    for (int i = 0; i < nC; ++i) {
      // open5 flag: no stop between the oriented 5' edge and the start
      bool open = true;
      const int so = C[i].strand == 1 ? C[i].start : n - C[i].stop;
      for (int p = so - 3; p >= 0; p -= 3)
        if (ctx.is_stop(C[i].strand, p)) {
          open = false;
          break;
        }
      out.c_open5[i] = open;
    }
    tm.call += ms_since(t0);
  }
}

void run_contig_call(const Bundle &bundle, const Params &prm,
                     const ContigInput &in, ContigResult &out,
                     bool keep_features, ContigTimes &tm) {
  using clk = std::chrono::steady_clock;
  const std::vector<RawRow> &C = *in.C;
  const std::vector<RawRow> &P3 = *in.P3;
  const int nC = static_cast<int>(C.size());
  const size_t nG = out.groups.size(), nP = P3.size(), nF = out.full.size();
  const std::vector<int> &grow = out.grow;
  // ---- calling (section 8) -------------------------------------------------
  auto t0 = clk::now();
  std::vector<int32_t> &a = sc.a, &b = sc.b;
  std::vector<int8_t> &st = sc.st;
  std::vector<double> &w = sc.w, &prob = sc.prob;
  std::vector<uint8_t> &kind = sc.kind, &emit = sc.emit;
  a.assign(nC, 0);
  b.assign(nC, 0);
  st.assign(nC, 0);
  w.assign(nC, 0.0);
  prob.assign(nC, 0.0);
  kind.assign(nC, kComplete);
  emit.assign(nC, 0);
  for (int i = 0; i < nC; ++i) {
    a[i] = C[i].start;
    b[i] = C[i].stop;
    st[i] = C[i].strand;
    w[i] = static_cast<double>(C[i].score) *
           static_cast<double>(C[i].stop - C[i].start);
    double thr = bundle.threshold_for_length(C[i].stop - C[i].start);
    if (prm.dc != 0.0 && out.c_open5[i])
      thr = thr + prm.dc;
    emit[i] = C[i].score >= static_cast<float>(thr);
  }
  bool changed = false;
  for (size_t g = 0; g < nG; ++g) {
    const Group5 &G = out.groups[g];
    const int i = grow[g];
    const double pr = out.p5[g];
    if (i >= 0 && emit[i])
      continue; // strong complete row stays complete
    if (!(pr >= prm.tp5))
      continue;
    changed = true;
    const double wg = (prm.s5 * pr) * static_cast<double>(G.hi - G.lo);
    if (i >= 0) { // replace the weak row in place
      a[i] = G.lo;
      b[i] = G.hi;
      w[i] = wg;
      kind[i] = kOpen5;
      emit[i] = 1;
      prob[i] = pr;
    } else {
      a.push_back(G.lo);
      b.push_back(G.hi);
      st.push_back(G.strand);
      w.push_back(wg);
      kind.push_back(kOpen5);
      emit.push_back(1);
      prob.push_back(pr);
    }
  }
  for (size_t k = 0; k < nP; ++k) {
    const double v = prm.use_p3 ? out.p3[k] : static_cast<double>(P3[k].score);
    if (v >= prm.tp3) {
      a.push_back(P3[k].start);
      b.push_back(P3[k].stop);
      st.push_back(P3[k].strand);
      w.push_back(v * static_cast<double>(P3[k].stop - P3[k].start));
      kind.push_back(kOpen3);
      emit.push_back(1);
      prob.push_back(v);
      changed = true;
    }
  }
  if (prm.s53 > 0) {
    for (size_t k = 0; k < nF; ++k) {
      const double v = out.pfull[k];
      if (v >= prm.t53) {
        const FullFrame &F = out.full[k];
        a.push_back(F.lo);
        b.push_back(F.hi);
        st.push_back(F.strand);
        w.push_back((prm.s53 * v) * static_cast<double>(F.hi - F.lo));
        kind.push_back(kOpenBoth);
        emit.push_back(1);
        prob.push_back(v);
        changed = true;
      }
    }
  }
  out.changed = changed;
  const int nr = static_cast<int>(a.size());
  if (nr > 0) {
    if (changed)
      wis_keep_stable_into(a, b, w, kWisBudget, sc.wis, sc.keep);
    const std::vector<uint8_t> &keep = changed ? sc.keep : *in.keep0;
    if (!out.lock) {
      for (int i = 0; i < nr; ++i)
        if (keep[i] && emit[i])
          out.calls.push_back({a[i], b[i], st[i], kind[i], i,
                               kind[i] == kComplete
                                   ? static_cast<double>(C[i].score)
                                   : prob[i]});
    } else {
      // complete-call lock (section 8.4): the engine's complete calls stay;
      // a partial WIS survivor is added only if it overlaps none of them by
      // more than 60 bp.
      const std::vector<RawRow> &E = *in.engine_calls;
      for (size_t e = 0; e < E.size(); ++e)
        out.calls.push_back({E[e].start, E[e].stop, E[e].strand, kComplete,
                             static_cast<int32_t>(e),
                             static_cast<double>(E[e].score)});
      for (int i = 0; i < nr; ++i) {
        if (!(keep[i] && emit[i]) || kind[i] == kComplete)
          continue;
        bool ok = true;
        for (const RawRow &x : E)
          if (std::min(b[i], x.stop) - std::max(a[i], x.start) > kWisBudget) {
            ok = false;
            break;
          }
        if (ok)
          out.calls.push_back({a[i], b[i], st[i], kind[i], i, prob[i]});
      }
    }
  }
  tm.call += ms_since(t0);

  if (!keep_features) {
    out.X5.clear();
    out.X3.clear();
    out.XF.clear();
  }
}

} // namespace partial
} // namespace dgf
