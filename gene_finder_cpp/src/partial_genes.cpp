// partial-gene post-processing, CPU reference implementation: the WIS of
// section 8.3, the parity dump and the driver (ContigProcessor,
// apply_partial_genes).
// Contract: the Python reference gene_finder.inference.post_processing.
// partial_genes. "Section N" in the comments: the numbered list in
// include/dgf/partial_genes.hpp.

#include "partial_genes_internal.hpp"
#include "wis_core.hpp"

namespace dgf {
namespace partial {

// ===========================================================================
// WIS (section 8.3)
// ===========================================================================

namespace {
// The section 8.3 stable sort by (hi, lo), which is also the engine's apply_wis
// order (both break (hi, lo) ties by input index, like numpy's stable
// lexsort), so keep0 reproduces the engine's WIS exactly. The order only
// matters among rows with equal (hi, lo), i.e. the same interval, and there
// only at an exact weight tie.
void wis_keep_impl(const std::vector<int32_t> &lo,
                   const std::vector<int32_t> &hi, const std::vector<double> &w,
                   int budget, WisScratch &sc, std::vector<uint8_t> &keep) {
  const int m = static_cast<int>(lo.size());
  keep.assign(m, 0);
  if (m == 0)
    return;
  std::vector<int> &order = sc.order;
  order.resize(m);
  std::iota(order.begin(), order.end(), 0);
  auto cmp = [&](int a, int b) {
    if (hi[a] != hi[b])
      return hi[a] < hi[b];
    if (lo[a] != lo[b])
      return lo[a] < lo[b];
    return a < b; // == std::stable_sort
  };
  std::sort(order.begin(), order.end(), cmp);
  std::vector<int> &gmin = sc.gmin, &gmax = sc.gmax;
  std::vector<double> &ww = sc.ww;
  gmin.resize(m);
  gmax.resize(m);
  ww.resize(m);
  for (int i = 0; i < m; ++i) {
    gmin[i] = lo[order[i]];
    gmax[i] = hi[order[i]];
    ww[i] = w[order[i]];
  }
  // the engine's WIS dynamic program (wis_core.hpp)
  detail::wis_dp_sorted(gmin, gmax, ww, budget, sc.j_arr, sc.dp, sc.take,
                        [&](int i) { keep[order[i]] = 1; });
}

} // namespace

void wis_keep_stable_into(const std::vector<int32_t> &lo,
                          const std::vector<int32_t> &hi,
                          const std::vector<double> &w, int budget,
                          WisScratch &sc, std::vector<uint8_t> &keep) {
  wis_keep_impl(lo, hi, w, budget, sc, keep);
}

std::vector<uint8_t> wis_keep_stable(const std::vector<int32_t> &lo,
                                     const std::vector<int32_t> &hi,
                                     const std::vector<double> &w, int budget) {
  WisScratch sc;
  std::vector<uint8_t> keep;
  wis_keep_stable_into(lo, hi, w, budget, sc, keep);
  return keep;
}

// ===========================================================================
// Dump
// ===========================================================================

DumpWriter::DumpWriter(const std::string &path, int level,
                       const std::string &bundle_sha, const std::string &corpus)
    : level_(level) {
  const bool gz =
      path.size() > 3 && path.compare(path.size() - 3, 3, ".gz") == 0;
  if (gz) {
#ifdef DGF_WITH_ZLIB
    gz_ = gzopen(path.c_str(), "wb6");
    if (!gz_)
      throw std::runtime_error("partial genes: cannot open dump " + path);
#else
    throw std::runtime_error(
        "partial genes: built without zlib; use a .jsonl dump path");
#endif
  } else {
    fp_ = FileHandle(std::fopen(path.c_str(), "wb"));
    if (!fp_)
      throw std::runtime_error("partial genes: cannot open dump " + path);
  }
  json h = {{"format", "dgf-v3-dump"},
            {"version", 1},
            {"producer", "dgf_infer (C++ engine, --partial-genes)"},
            {"bundle_sha256", bundle_sha},
            {"level", level},
            {"corpus", corpus}};
  write_raw(h.dump() + "\n");
}

DumpWriter::~DumpWriter() { (void)close_quiet(); }

void DumpWriter::write_raw(const std::string &s) {
#ifdef DGF_WITH_ZLIB
  if (gz_) {
    if (gzwrite(static_cast<gzFile>(gz_), s.data(), (unsigned)s.size()) !=
        (int)s.size())
      throw std::runtime_error("partial genes: dump write failed");
    return;
  }
#endif
  if (fp_ && std::fwrite(s.data(), 1, s.size(), fp_.get()) != s.size())
    throw std::runtime_error("partial genes: dump write failed");
}

void DumpWriter::write_lines(const std::vector<std::string> &lines) {
  std::lock_guard<std::mutex> lk(mu_);
  for (const auto &l : lines)
    if (!l.empty())
      write_raw(l);
}

bool DumpWriter::close_quiet() {
  std::lock_guard<std::mutex> lk(mu_);
  bool ok = true;
#ifdef DGF_WITH_ZLIB
  if (gz_) {
    ok = gzclose(static_cast<gzFile>(gz_)) == Z_OK && ok;
    gz_ = nullptr;
  }
#endif
  return fp_.close_quiet() && ok;
}

void DumpWriter::close() {
  if (!close_quiet())
    throw std::runtime_error(
        "partial genes: dump write failed on close (disk full or "
        "I/O error)");
}

namespace {

const char *kind_name(uint8_t k) {
  switch (k) {
  case kOpen5:
    return "p5";
  case kOpen3:
    return "p3";
  case kOpenBoth:
    return "p53";
  default:
    return "c";
  }
}

json rows_json(const std::vector<RawRow> &R) {
  json a = json::array();
  for (const auto &r : R)
    a.push_back({r.start, r.stop, (int)r.strand, static_cast<double>(r.score)});
  return a;
}

json matrix_json(const std::vector<double> &X, int nf) {
  json a = json::array();
  for (size_t i = 0; i + nf <= X.size(); i += nf)
    a.push_back(std::vector<double>(X.begin() + i, X.begin() + i + nf));
  return a;
}

} // namespace

// ===========================================================================
// Driver
// ===========================================================================

void Stats::add(const Stats &o) {
  engine_base += o.engine_base;
  split += o.split;
  contigs += o.contigs;
  feat_wall += o.feat_wall;
  gbm_wall += o.gbm_wall;
  gbm_bin_wall += o.gbm_bin_wall;
  call_wall += o.call_wall;
  n_gbm_gpu_rows += o.n_gbm_gpu_rows;
  cpu.prep += o.cpu.prep;
  cpu.groups += o.cpu.groups;
  cpu.feat5 += o.cpu.feat5;
  cpu.feat3 += o.cpu.feat3;
  cpu.full += o.cpu.full;
  cpu.gbm += o.cpu.gbm;
  cpu.call += o.cpu.call;
  cpu.base += o.cpu.base;
  assemble += o.assemble;
  dump += o.dump;
  total += o.total;
  n_contigs += o.n_contigs;
  n_lock += o.n_lock;
  n_changed += o.n_changed;
  n_reranked += o.n_reranked;
  n_groups += o.n_groups;
  n_p3_rows += o.n_p3_rows;
  n_full += o.n_full;
  for (int k = 0; k < 4; ++k)
    n_calls[k] += o.n_calls[k];
  base_mismatch += o.base_mismatch;
  n_dc_held += o.n_dc_held;
}

void Stats::print(std::FILE *f, const char *pf) const {
  std::fprintf(f, "%s engine_v0_ms %.3f\n", pf, engine_base);
  std::fprintf(f, "%s split_ms %.3f\n", pf, split);
  std::fprintf(f, "%s contigs_wall_ms %.3f\n", pf, contigs);
  std::fprintf(f, "%s feat_wall_ms %.3f\n", pf, feat_wall);
  std::fprintf(f, "%s gbm_wall_ms %.3f\n", pf, gbm_wall);
  std::fprintf(f, "%s gbm_bin_wall_ms %.3f\n", pf, gbm_bin_wall);
  std::fprintf(f, "%s call_wall_ms %.3f\n", pf, call_wall);
  std::fprintf(f, "%s gbm_gpu_rows %zu\n", pf, n_gbm_gpu_rows);
  std::fprintf(f, "%s cpu_prep_ms %.3f\n", pf, cpu.prep);
  std::fprintf(f, "%s cpu_groups_ms %.3f\n", pf, cpu.groups);
  std::fprintf(f, "%s cpu_feat5_ms %.3f\n", pf, cpu.feat5);
  std::fprintf(f, "%s cpu_feat3_ms %.3f\n", pf, cpu.feat3);
  std::fprintf(f, "%s cpu_full_ms %.3f\n", pf, cpu.full);
  std::fprintf(f, "%s cpu_gbm_ms %.3f\n", pf, cpu.gbm);
  std::fprintf(f, "%s cpu_call_ms %.3f\n", pf, cpu.call);
  std::fprintf(f, "%s cpu_base_ms %.3f\n", pf, cpu.base);
  std::fprintf(f, "%s assemble_ms %.3f\n", pf, assemble);
  std::fprintf(f, "%s dump_ms %.3f\n", pf, dump);
  std::fprintf(f, "%s total_ms %.3f\n", pf, total);
  std::fprintf(f,
               "%s counts contigs=%zu lock=%zu changed=%zu reranked=%zu "
               "groups=%zu p3_rows=%zu full=%zu calls_c=%zu calls_p5=%zu "
               "calls_p3=%zu calls_p53=%zu base_mismatch=%zu dc_held=%zu\n",
               pf, n_contigs, n_lock, n_changed, n_reranked, n_groups,
               n_p3_rows, n_full, n_calls[0], n_calls[1], n_calls[2],
               n_calls[3], base_mismatch, n_dc_held);
}

ContigProcessor::ContigProcessor(const Bundle &bundle, const Params &prm,
                                 const PostProcessConfig &cfg, int table,
                                 size_t n_contigs, int dump_level,
                                 const std::vector<std::string> *names,
                                 int nthreads)
    : bundle_(&bundle), prm_(prm), cfg_(cfg), table_(table),
      level_(dump_level < 0 ? 0 : dump_level), dump_on_(dump_level >= 0),
      nthreads_(nthreads), names_(names), n_(n_contigs), out_of_(n_contigs),
      lines_(dump_level >= 0 ? n_contigs : 0), done_(n_contigs, 0),
      slot_(n_contigs, -1) {
  if (nthreads_ <= 0)
    nthreads_ = omp_budget();
}

// Largest-contig-first visiting order for both per-contig passes of
// ContigProcessor::process (results land in per-contig slots, so the order
// only affects load balance): long contigs (>= kBigContig bp) sorted by
// length, longest first, then the rest in input order. run() visits the big
// contigs one per dynamic chunk (longest first) and the many short ones in
// chunks of 16 (scheduling overhead).
class LargestFirst {
public:
  template <class Len> LargestFirst(long K, Len klen) : K_(K) {
    constexpr size_t kBigContig = 50000;
    std::vector<int32_t> &ord = ord_; // subset indices k (contig cids[k])
    ord.reserve(K);
    {
      for (long k = 0; k < K; ++k)
        if (klen(k) >= kBigContig)
          ord.push_back(static_cast<int32_t>(k));
      std::stable_sort(ord.begin(), ord.end(),
                       [&](int32_t a, int32_t b) { return klen(a) > klen(b); });
      for (long k = 0; k < K; ++k)
        if (klen(k) < kBigContig)
          ord.push_back(static_cast<int32_t>(k));
    }
    while (nbig_ < K && klen(ord[nbig_]) >= kBigContig)
      ++nbig_;
  }
  template <class Fn> void run(int nthr, Fn &&fn) const {
    const std::vector<int32_t> &ord = ord_;
    const long nbig = nbig_, K = K_;
#ifdef DGF_WITH_OPENMP
#pragma omp parallel num_threads(nthr)
#endif
    {
#ifdef DGF_WITH_OPENMP
#pragma omp for schedule(dynamic, 1) nowait
#endif
      for (long oi = 0; oi < nbig; ++oi)
        fn(static_cast<long>(ord[oi]));
#ifdef DGF_WITH_OPENMP
#pragma omp for schedule(dynamic, 16)
#endif
      for (long oi = nbig; oi < K; ++oi)
        fn(static_cast<long>(ord[oi]));
    }
    (void)nthr;
  }

private:
  std::vector<int32_t> ord_;
  long nbig_ = 0, K_;
};

// process()'s state for one call: the contigs' rows (CSR, preds order), the
// engine base configuration, per-contig work, per-thread stats and the batched
// GBM's row offsets / raw scores.
struct ContigProcessor::Job {
  const std::vector<int32_t> &cids;
  const std::vector<GenePrediction> &preds;
  const std::vector<const std::string *> &seq_by_id;
  int nthr;
  long K;
  std::vector<int32_t> c_off, p_off, c_rows, p_rows;
  const std::vector<LengthBin> *bins0 = nullptr, *bins_gbm = nullptr;
  int wis_budget = 0;
  bool need_raw_keep0 = false;
  struct Work {
    std::vector<RawRow> C, P3, E;
    std::vector<int32_t> e_idx;
    std::vector<uint8_t> k0;
    bool rr = false;
    ContigResult res;
  };
  std::vector<Work> work;
  std::vector<Stats> tstats;
  std::vector<size_t> o5, o3, oF;
  size_t n5 = 0, n3 = 0, nF = 0;
  bool use_gpu = false;
  const double *raw = nullptr; // [n5 | n3 | nF] raw scores (GPU backend)

  Job(const std::vector<int32_t> &cids_,
      const std::vector<GenePrediction> &preds_,
      const std::vector<const std::string *> &seq_by_id_, int nthr_, long K_)
      : cids(cids_), preds(preds_), seq_by_id(seq_by_id_), nthr(nthr_), K(K_) {}

  ContigInput make_input(long k, int table) const {
    const Work &w = work[k];
    ContigInput in;
    in.seq = seq_by_id[cids[k]];
    in.C = &w.C;
    in.P3 = &w.P3;
    in.keep0 = &w.k0;
    in.engine_calls = &w.E;
    in.reranked = w.rr;
    in.table = table;
    return in;
  }
};

// Rows per contig (CSR, preds order) and the engine base configuration.
void ContigProcessor::build_csr(Job &j) {
  const std::vector<int32_t> &cids = j.cids;
  const std::vector<GenePrediction> &preds = j.preds;
  const PostProcessConfig &cfg = cfg_;
  const size_t N = n_;
  const long K = static_cast<long>(cids.size());
  // slot_ marks this call's contigs; cleared on every exit (a throw below
  // must not leave them set, or the next call reports them as repeated)
  struct SlotReset {
    std::vector<int32_t> &slot;
    const std::vector<int32_t> &cids;
    ~SlotReset() {
      for (size_t k = 0; k < cids.size(); ++k) {
        const int32_t ci = cids[k];
        if (ci >= 0 && static_cast<size_t>(ci) < slot.size() &&
            slot[ci] == static_cast<int32_t>(k))
          slot[ci] = -1;
      }
    }
  } slot_reset{slot_, cids};
  for (long k = 0; k < K; ++k) {
    const int32_t ci = cids[k];
    if (ci < 0 || static_cast<size_t>(ci) >= N || done_[ci] || slot_[ci] >= 0)
      throw std::runtime_error(
          "partial genes: bad / repeated contig id in process()");
    slot_[ci] = static_cast<int32_t>(k);
  }
  std::vector<int32_t> c_off(K + 1, 0), p_off(K + 1, 0);
  for (const auto &p : preds) {
    const int32_t sid = p.sequence_id;
    if (sid < 0 || static_cast<size_t>(sid) >= N || slot_[sid] < 0)
      throw std::runtime_error(
          p.open3_row ? "partial genes: 3'-open row for an unknown contig"
                      : "partial genes: prediction for an unknown contig");
    (p.open3_row ? p_off : c_off)[slot_[sid] + 1]++;
  }
  for (long k = 0; k < K; ++k) {
    c_off[k + 1] += c_off[k];
    p_off[k + 1] += p_off[k];
  }
  std::vector<int32_t> c_rows(c_off[K]), p_rows(p_off[K]);
  {
    std::vector<int32_t> cc(c_off.begin(), c_off.end() - 1),
        pc(p_off.begin(), p_off.end() - 1);
    for (size_t i = 0; i < preds.size(); ++i) {
      const int32_t k = slot_[preds[i].sequence_id];
      if (preds[i].open3_row)
        p_rows[pc[k]++] = static_cast<int32_t>(i);
      else
        c_rows[cc[k]++] = static_cast<int32_t>(i);
    }
  }
  for (long k = 0; k < K; ++k)
    slot_[cids[k]] = -1;
  j.c_off = std::move(c_off);
  j.p_off = std::move(p_off);
  j.c_rows = std::move(c_rows);
  j.p_rows = std::move(p_rows);
  j.bins0 = &cfg.length_threshold_bins;
  j.bins_gbm = cfg.length_threshold_bins_gbm.empty()
                   ? &cfg.length_threshold_bins
                   : &cfg.length_threshold_bins_gbm;
  j.wis_budget = cfg.wis_overlap_budget;
  j.need_raw_keep0 = dump_on_ && level_ >= 1;
}

// Feature pass, one contig: engine base (post_processing_keep_mask), the C /
// P3 / engine-call rows and the GBM feature rows.
void ContigProcessor::feature_contig(Job &j, const long k) {
  const Bundle &bundle = *bundle_;
  const Params &prm = prm_;
  const std::vector<GenePrediction> &preds = j.preds;
  const std::vector<int32_t> &c_rows = j.c_rows, &p_rows = j.p_rows,
                             &c_off = j.c_off, &p_off = j.p_off;
  const std::vector<LengthBin> &bins0 = *j.bins0, &bins_gbm = *j.bins_gbm;
  const int wis_budget = j.wis_budget;
  const bool need_raw_keep0 = j.need_raw_keep0;
  std::vector<Stats> &tstats = j.tstats;
  std::vector<Job::Work> &work = j.work;
  using Work = Job::Work;
  using clk = std::chrono::steady_clock;
  auto make_input = [&](long kk) {
    return j.make_input(kk, table_of(j.cids[kk]));
  };
  Stats &ts = tstats[omp_thread()];
  Work &w = work[k];
  const int32_t *ck = c_rows.data() + c_off[k];
  const int m = c_off[k + 1] - c_off[k];
  // -- engine base for this contig (post_processing_keep_mask) --
  const auto tv = clk::now();
  struct BaseScratch {
    std::vector<int32_t> vlo, vhi;
    std::vector<double> vw;
    std::vector<uint8_t> wk, ek;
    WisScratch wsc;
  };
  static thread_local BaseScratch vs;
  std::vector<int32_t> &vlo = vs.vlo, &vhi = vs.vhi;
  std::vector<double> &vw = vs.vw;
  std::vector<uint8_t> &wk = vs.wk, &ek = vs.ek;
  bool rr = false, raw_eq = true;
  vlo.resize(m);
  vhi.resize(m);
  vw.resize(m);
  for (int j = 0; j < m; ++j) {
    const GenePrediction &p = preds[ck[j]];
    int s0 = p.start, e0 = p.stop;
    if (e0 < s0)
      std::swap(s0, e0);
    vlo[j] = s0;
    vhi[j] = e0;
    vw[j] = static_cast<double>(p.score) * static_cast<double>(e0 - s0);
    rr = rr || p.reranked;
    raw_eq = raw_eq && std::memcmp(&p.score, &p.raw_score, sizeof(float)) == 0;
  }
  wis_keep_impl(vlo, vhi, vw, wis_budget, vs.wsc, wk);
  ek.resize(m);
  for (int j = 0; j < m; ++j) {
    const GenePrediction &p = preds[ck[j]];
    const std::vector<LengthBin> &bins = p.reranked ? bins_gbm : bins0;
    ek[j] =
        wk[j] && (p.score >= bins[length_bin(bins, vhi[j] - vlo[j])].threshold);
  }
  // keep0 = WIS over the RAW scores. Equal to the engine WIS when the
  // scores are the raw ones; on re-ranked (always locked) contigs it is
  // unused by the calling, so it is only computed for the dump.
  if (!raw_eq && (!rr || need_raw_keep0)) {
    for (int j = 0; j < m; ++j) {
      const GenePrediction &p = preds[ck[j]];
      vw[j] = static_cast<double>(p.raw_score) *
              static_cast<double>(vhi[j] - vlo[j]);
    }
    wis_keep_impl(vlo, vhi, vw, wis_budget, vs.wsc, w.k0);
  } else {
    w.k0 = wk;
  }
  ts.cpu.base += ms_since(tv);

  w.rr = rr;
  // C rows in engine order: the per-stop argmax keys in first-seen order
  // over the canonically sorted candidates (strand, stop, start), whereas
  // the Python reference sorts the winners themselves by (strand, stop,
  // start). Two rows can only come out in a different relative order when
  // both are - strand (key = forward start, sort = forward stop) and one
  // winner's forward stop lies beyond the other's while its key was seen
  // first; then the two intervals overlap by >= 90 bp (each key's
  // shortest candidate is >= 90 bp, the -m window partial genes require),
  // more than the 60 bp WIS budget, so they can never both survive
  // WIS. The WIS keep-set does not depend on the row order (it sorts by
  // (hi, lo); see wis_keep_impl), and every output list -- free-mode
  // calls, the engine calls E -- keeps only WIS survivors in row order,
  // so the outputs are identical.
  w.C.reserve(m);
  for (int j = 0; j < m; ++j) {
    const int32_t r = ck[j];
    const GenePrediction &p = preds[r];
    w.C.push_back({p.start, p.stop, p.strand, p.raw_score});
    if (ek[j]) {
      w.E.push_back({p.start, p.stop, p.strand, p.score});
      w.e_idx.push_back(r);
    }
  }
  w.P3.reserve(p_off[k + 1] - p_off[k]);
  for (int32_t q = p_off[k]; q < p_off[k + 1]; ++q) {
    const int32_t i = p_rows[q];
    w.P3.push_back(
        {preds[i].start, preds[i].stop, preds[i].strand, preds[i].raw_score});
  }
  run_contig_features(bundle, prm, make_input(k), w.res, ts.cpu);
}

// GBM: the three forests over every feature row of the job (CUDA backend: one
// launch, raw scores in j.raw; CPU backend: per contig in call_contig).
void ContigProcessor::gbm_pass(Job &j, Stats &st) {
  using clk = std::chrono::steady_clock;
  const Bundle &bundle = *bundle_;
  const Params &prm = prm_;
  const long K = j.K;
  const int nthr = j.nthr;
  const std::vector<Job::Work> &work = j.work;
  auto tg = clk::now();
  std::vector<size_t> o5(K + 1, 0), o3(K + 1, 0), oF(K + 1, 0);
  for (long k = 0; k < K; ++k) {
    o5[k + 1] = o5[k] + work[k].res.groups.size();
    o3[k + 1] = o3[k] + work[k].P3.size();
    oF[k + 1] = oF[k] + work[k].res.full.size();
  }
  const size_t n5 = o5[K], n3 = o3[K], nF = oF[K], nrows = n5 + n3 + nF;
  static const bool cuda_ok = gbm_cuda_available();
  const bool use_gpu = cuda_ok && nrows > 0 && bundle.open5.binnable() &&
                       bundle.open3.binnable() && bundle.both_open.binnable() &&
                       (prm.gbm_backend == 1 ||
                        (prm.gbm_backend < 0 &&
                         static_cast<long>(nrows) >= prm.gbm_gpu_min_rows));
  const double *raw = nullptr; // [n5 | n3 | nF] raw scores (GPU backend)
  if (use_gpu) {
    DGF_NVTX_RANGE("partial_gbm_cuda");
    // exact uint8 binning (Forest::bin_row) straight into the staging buffer
    const size_t nbytes = n5 * kNumF5 + n3 * kNumF3 + nF * kNumFF;
    uint8_t *stage = gbm_cuda_stage(nbytes);
    uint8_t *s5 = stage, *s3 = stage + n5 * kNumF5, *sF = s3 + n3 * kNumF3;
#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(dynamic, 64) num_threads(nthr)
#endif
    for (long k = 0; k < K; ++k) {
      const ContigResult &r = work[k].res;
      const size_t g5 = r.groups.size(), g3 = work[k].P3.size(),
                   gF = r.full.size();
      for (size_t q = 0; q < g5; ++q)
        bundle.open5.bin_row(r.X5.data() + q * kNumF5,
                             s5 + (o5[k] + q) * kNumF5);
      for (size_t q = 0; q < g3; ++q)
        bundle.open3.bin_row(r.X3.data() + q * kNumF3,
                             s3 + (o3[k] + q) * kNumF3);
      for (size_t q = 0; q < gF; ++q)
        bundle.both_open.bin_row(r.XF.data() + q * kNumFF,
                                 sF + (oF[k] + q) * kNumFF);
    }
    st.gbm_bin_wall = ms_since(tg);
    raw = gbm_cuda_raw(bundle, n5, n3, nF, prm.gbm_device);
    st.n_gbm_gpu_rows = nrows;
  }
  st.gbm_wall = ms_since(tg);
  j.o5 = std::move(o5);
  j.o3 = std::move(o3);
  j.oF = std::move(oF);
  j.n5 = n5;
  j.n3 = n3;
  j.nF = nF;
  j.use_gpu = use_gpu;
  j.raw = raw;
}

// Calling + output, one contig: the GBM probabilities, the calls, the output
// rows, the per-thread counters and the dump line.
void ContigProcessor::call_contig(Job &j, const long k) {
  const Bundle &bundle = *bundle_;
  const Params &prm = prm_;
  const int table = table_of(j.cids[k]);
  const int level = level_;
  const std::vector<std::string> *names = names_;
  const std::vector<int32_t> &cids = j.cids;
  const std::vector<GenePrediction> &preds = j.preds;
  const std::vector<const std::string *> &seq_by_id = j.seq_by_id;
  const std::vector<int32_t> &c_rows = j.c_rows, &c_off = j.c_off;
  const std::vector<size_t> &o5 = j.o5, &o3 = j.o3, &oF = j.oF;
  const size_t n5 = j.n5, n3 = j.n3;
  const bool use_gpu = j.use_gpu;
  const double *raw = j.raw;
  std::vector<Stats> &tstats = j.tstats;
  std::vector<Job::Work> &work = j.work;
  using Work = Job::Work;
  using clk = std::chrono::steady_clock;
  auto make_input = [&](long kk) { return j.make_input(kk, table); };
  const long ci = cids[k];
  Stats &ts = tstats[omp_thread()];
  Work &w = work[k];
  ContigResult &res = w.res;
  const std::vector<RawRow> &C = w.C, &P3 = w.P3, &E = w.E;
  const std::vector<int32_t> &e_idx = w.e_idx;
  const std::vector<uint8_t> &k0 = w.k0;
  const bool rr = w.rr;
  const int32_t *ck = c_rows.data() + c_off[k];
  {
    auto t1 = clk::now();
    const size_t nG = res.groups.size(), nP = P3.size(), nFF = res.full.size();
    res.p5.resize(nG);
    res.p3.resize(nP);
    res.pfull.resize(nFF);
    if (use_gpu) {
      const double *r5 = raw + o5[k], *r3 = raw + n5 + o3[k],
                   *rF = raw + n5 + n3 + oF[k];
      // == Forest::proba of the same raw score
      for (size_t g = 0; g < nG; ++g)
        res.p5[g] = 1.0 / (1.0 + std::exp(-r5[g]));
      for (size_t q = 0; q < nP; ++q)
        res.p3[q] = 1.0 / (1.0 + std::exp(-r3[q]));
      for (size_t q = 0; q < nFF; ++q)
        res.pfull[q] = 1.0 / (1.0 + std::exp(-rF[q]));
    } else {
      for (size_t g = 0; g < nG; ++g)
        res.p5[g] = bundle.open5.proba(res.X5.data() + g * kNumF5);
      for (size_t q = 0; q < nP; ++q)
        res.p3[q] = bundle.open3.proba(res.X3.data() + q * kNumF3);
      for (size_t q = 0; q < nFF; ++q)
        res.pfull[q] = bundle.both_open.proba(res.XF.data() + q * kNumFF);
    }
    ts.cpu.gbm += ms_since(t1);
  }
  run_contig_call(bundle, prm, make_input(k), res, level >= 2, ts.cpu);

  const int n = static_cast<int>(seq_by_id[ci]->size());
  std::vector<GenePrediction> &o = out_of_[ci];
  o.reserve(res.calls.size());
  for (const Call &c : res.calls) {
    if (c.kind == kComplete) {
      // free mode: c.row indexes C; lock mode: the engine call list
      o.push_back(preds[res.lock ? e_idx[c.row] : ck[c.row]]);
      continue;
    }
    GenePrediction g;
    g.sequence_id = static_cast<int32_t>(ci);
    g.start = c.lo;
    g.stop = c.hi;
    g.strand = c.strand;
    g.frame = static_cast<int8_t>(c.strand == 1 ? c.lo % 3 : (n - c.hi) % 3);
    g.score = static_cast<float>(c.score);
    g.raw_score = g.score;
    g.partial = c.kind;
    o.push_back(g);
  }
  // Invariant (section 8.3): on a free contig with nothing eligible, the
  // step's base rows (keep0 and the length threshold, in C order) are the
  // engine's calls, and the output is those less the open-5' rows the dc
  // shift holds back (score in [thr, thr + dc): counted, not a mismatch).
  if (!res.changed && !res.lock) {
    size_t e = 0, held = 0;
    bool same = true;
    for (size_t i = 0; same && i < C.size(); ++i) {
      if (!k0[i])
        continue;
      const double thr = bundle.threshold_for_length(C[i].stop - C[i].start);
      if (!(C[i].score >= static_cast<float>(thr)))
        continue;
      same = e < e_idx.size() && C[i].start == preds[e_idx[e]].start &&
             C[i].stop == preds[e_idx[e]].stop &&
             C[i].strand == preds[e_idx[e]].strand;
      ++e;
      held += prm.dc != 0.0 && res.c_open5[i] &&
              !(C[i].score >= static_cast<float>(thr + prm.dc));
    }
    same = same && e == e_idx.size() && o.size() + held == e_idx.size();
    ts.base_mismatch += !same;
    ts.n_dc_held += held;
  }
  ts.n_contigs++;
  ts.n_lock += res.lock;
  ts.n_changed += res.changed;
  ts.n_reranked += rr;
  ts.n_groups += res.groups.size();
  ts.n_p3_rows += P3.size();
  ts.n_full += res.full.size();
  for (const Call &c : res.calls)
    ts.n_calls[c.kind & 3]++;

  if (dump_on_) {
    auto td = clk::now();
    json r;
    r["id"] = names && static_cast<size_t>(ci) < names->size()
                  ? (*names)[ci]
                  : std::to_string(ci);
    r["len"] = n;
    r["table"] = table;
    r["reranked"] = rr;
    r["C"] = rows_json(C);
    r["P3"] = rows_json(P3);
    json ec = json::array();
    for (const auto &x : E)
      ec.push_back({x.start, x.stop, (int)x.strand});
    r["complete"] = ec;
    json calls = json::array();
    for (const Call &c : res.calls)
      calls.push_back({c.lo, c.hi, (int)c.strand, kind_name(c.kind), c.score});
    r["calls"] = calls;
    if (level >= 1) {
      json kk = json::array();
      for (size_t j = 0; j < k0.size(); ++j)
        if (k0[j])
          kk.push_back(j);
      r["keep0"] = kk;
      json gg = json::array();
      for (const auto &g : res.groups)
        gg.push_back({(int)g.strand, g.frame, g.end, g.lo, g.hi});
      r["groups"] = gg;
      r["p5"] = res.p5;
      r["p3"] = res.p3;
      json ff = json::array();
      for (const auto &f : res.full)
        ff.push_back({f.lo, f.hi, (int)f.strand});
      r["full"] = ff;
      r["pfull"] = res.pfull;
      r["lock"] = res.lock;
      r["changed"] = res.changed;
    }
    if (level >= 2) {
      r["X5"] = matrix_json(res.X5, kNumF5);
      r["X3"] = matrix_json(res.X3, kNumF3);
      r["XF"] = matrix_json(res.XF, kNumFF);
    }
    lines_[ci] = r.dump(-1, ' ', false, json::error_handler_t::replace);
    lines_[ci] += '\n';
    ts.dump += ms_since(td);
  }
  w = Work(); // release this contig's rows early
}

void ContigProcessor::process(const std::vector<int32_t> &cids,
                              const std::vector<GenePrediction> &preds,
                              const std::vector<const std::string *> &seq_by_id,
                              int nthreads_override) {
  using clk = std::chrono::steady_clock;
  const auto t_total = clk::now();
  Stats st;
  // OpenMP team of the per-contig passes (the per-thread stats slots)
  const int nthr = nthreads_override > 0 ? nthreads_override : nthreads_;

  // ---- rows per contig (CSR, preds order) ----------------------------------
  // The engine base decisions (exactly post_processing_keep_mask: one WIS group
  // per contig under the required cross-strand WIS, then the per-row length
  // threshold) are computed per contig inside the parallel region below.
  DGF_NVTX_RANGE("partial_engine_v0");
  auto t0 = clk::now();
  const long K = static_cast<long>(cids.size());
  Job j(cids, preds, seq_by_id, nthr, K);
  build_csr(j);
  st.split = ms_since(t0);
  st.engine_base = 0.0;

  // ---- per contig -----------------------------------------------------------
  // Two parallel passes around one batched GBM stage: features per contig,
  // the three forests over every feature row of the job (CUDA backend: one
  // launch; CPU backend: per contig inside the second pass, as run_contig),
  // then calling + output per contig.
  t0 = clk::now();
  std::vector<Stats> &tstats = j.tstats;
  j.work.resize(K);
  tstats.resize(nthr);
  const LargestFirst order(K,
                           [&](long k) { return seq_by_id[cids[k]]->size(); });
  {
    DGF_NVTX_RANGE("partial_features");
    order.run(nthr, [&](const long k) { feature_contig(j, k); });
  }
  st.feat_wall = ms_since(t0);

  // ---- GBM ------------------------------------------------------------------
  gbm_pass(j, st);

  // ---- calling + output -----------------------------------------------------
  auto tc = clk::now();
  {
    DGF_NVTX_RANGE("partial_contigs");
    order.run(nthr, [&](const long k) { call_contig(j, k); });
  }
  st.call_wall = ms_since(tc);

  st.contigs = ms_since(t0);
  double dump_cpu = 0;
  for (const Stats &ts : tstats) {
    st.cpu.prep += ts.cpu.prep;
    st.cpu.groups += ts.cpu.groups;
    st.cpu.feat5 += ts.cpu.feat5;
    st.cpu.feat3 += ts.cpu.feat3;
    st.cpu.full += ts.cpu.full;
    st.cpu.gbm += ts.cpu.gbm;
    st.cpu.call += ts.cpu.call;
    st.cpu.base += ts.cpu.base;
    dump_cpu += ts.dump;
    st.n_contigs += ts.n_contigs;
    st.n_lock += ts.n_lock;
    st.n_changed += ts.n_changed;
    st.n_reranked += ts.n_reranked;
    st.n_groups += ts.n_groups;
    st.n_p3_rows += ts.n_p3_rows;
    st.n_full += ts.n_full;
    for (int k = 0; k < 4; ++k)
      st.n_calls[k] += ts.n_calls[k];
    st.base_mismatch += ts.base_mismatch;
    st.n_dc_held += ts.n_dc_held;
  }

  st.dump = dump_cpu;
  for (long k = 0; k < K; ++k)
    done_[cids[k]] = 1;
  st.total = ms_since(t_total);
  st_.add(st);
}

std::vector<GenePrediction> ContigProcessor::finish(DumpWriter *dump,
                                                    Stats *stats_out) {
  using clk = std::chrono::steady_clock;
  const auto t_total = clk::now();
  for (size_t ci = 0; ci < n_; ++ci)
    if (!done_[ci])
      throw std::runtime_error("partial genes: contig never processed");
  // ---- output (contig order == the engine's sequence order) ---------------
  auto t0 = clk::now();
  size_t total = 0;
  for (const auto &v : out_of_)
    total += v.size();
  std::vector<GenePrediction> result;
  result.reserve(total);
  for (auto &v : out_of_)
    result.insert(result.end(), v.begin(), v.end());
  out_of_.clear();
  st_.assemble += ms_since(t0);

  if (dump) {
    DGF_NVTX_RANGE("partial_dump_write");
    t0 = clk::now();
    dump->write_lines(lines_);
    st_.dump += ms_since(t0);
  }
  lines_.clear();
  st_.total += ms_since(t_total);
  if (st_.base_mismatch)
    std::fprintf(
        stderr,
        "[partial] WARNING: %zu unchanged contigs differ from the engine's "
        "base calls (internal inconsistency)\n",
        st_.base_mismatch);
  if (stats_out)
    stats_out->add(st_);
  return result;
}

std::vector<GenePrediction>
apply_partial_genes(const std::vector<GenePrediction> &preds,
                    const std::vector<std::string> &contigs, int table,
                    const PostProcessConfig &cfg, const Bundle &bundle,
                    const Params &prm, Stats *stats_out, DumpWriter *dump,
                    const std::vector<std::string> *names,
                    const std::vector<std::uint8_t> &contig_tables) {
  if (!CodonSets::supported(table)) {
    // Partial genes are defined for tables 11 / 4 / 25 only: engine output
    // unchanged.
    return apply_post_processing(preds, cfg);
  }
  const size_t N = contigs.size();
  ContigProcessor proc(bundle, prm, cfg, table, N, dump ? dump->level() : -1,
                       names, 0);
  proc.set_contig_tables(contig_tables);
  std::vector<int32_t> cids(N);
  std::vector<const std::string *> seq_by_id(N);
  for (size_t ci = 0; ci < N; ++ci) {
    cids[ci] = static_cast<int32_t>(ci);
    seq_by_id[ci] = &contigs[ci];
  }
  proc.process(cids, preds, seq_by_id);
  return proc.finish(dump, stats_out);
}

} // namespace partial
} // namespace dgf
