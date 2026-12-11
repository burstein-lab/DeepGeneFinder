// InferencePipeline single-pass backend: per-unit scoring through
// SinglePassScorer.
#include "codon_index.cuh"
#include "pipeline_internal.hpp"

#include <cstring>
#include <deque>
#include <fstream>
#include <limits>

namespace dgf {

namespace {

// (contig, strand) groups in key order (key = seq_id << 1 | strand < 0, the
// non-empty ones): a group's candidate indices, ascending, are the
// concatenation of its index ranges. (The candidates are contig-sorted, so
// a group is one or two ranges; per-group index vectors would be built
// serially with the GPU idle.)
struct GroupList {
  std::vector<int64_t> key;
  std::vector<size_t> count; // candidates per group
  std::vector<size_t> rbeg;  // group g's ranges: [rbeg[g], rbeg[g + 1])
  std::vector<std::pair<size_t, size_t>> ranges;
  size_t size() const { return key.size(); }
  template <class F> void for_each(size_t g, F &&f) const {
    for (size_t r = rbeg[g]; r < rbeg[g + 1]; ++r)
      for (size_t i = ranges[r].first; i < ranges[r].second; ++i)
        f(i);
  }
};

GroupList group_by_contig_strand(const std::vector<std::string> &sequences,
                                 const ORFBatch &orfs) {
  // Group ORF indices by (sequence, strand): key = seq_id<<1 | (strand<0),
  // each group's indices ascending, groups in key order.
  const size_t n_orfs = orfs.size();
  const int32_t *o_sid = orfs.seq_ids.data();
  const int8_t *o_str = orfs.strands.data();
  const int32_t nseq32 = static_cast<int32_t>(sequences.size());
  GroupList gl;
  gl.rbeg.push_back(0);
  // Contig-sorted candidates (the canonical sort's order; with --partial-genes
  // the 3'-open rows follow as a second contig-sorted run; every id valid):
  // each contig is one index range per run, split into same-strand ranges per
  // contig in parallel. Same groups, same ascending indices (runs are visited
  // in index order), same group order.
  // run starts (descents of the id sequence) + id validity, in parallel
  constexpr size_t kMaxRuns = 4;
  std::vector<size_t> run_lo{0};
  // (few contigs -- a genome -- gain nothing from it: the counting sort)
  bool ids_ok = n_orfs > 0 && sequences.size() >= 64;
  if (ids_ok) {
    int64_t bad = 0, nbreak = 0;
    const int64_t nn = static_cast<int64_t>(n_orfs);
#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(static) reduction(+ : bad, nbreak)
#endif
    for (int64_t i = 0; i < nn; ++i) {
      bad += o_sid[i] < 0 || o_sid[i] >= nseq32;
      nbreak += i > 0 && o_sid[i - 1] > o_sid[i];
    }
    ids_ok = bad == 0 && static_cast<size_t>(nbreak) < kMaxRuns;
    if (ids_ok && nbreak > 0)
      for (size_t i = 1; i < n_orfs; ++i)
        if (o_sid[i - 1] > o_sid[i])
          run_lo.push_back(i);
  }
  run_lo.push_back(n_orfs);
  const size_t nruns = run_lo.size() - 1;
  if (ids_ok) {
    const size_t nseq = sequences.size();
    const int64_t ns = static_cast<int64_t>(nseq);
    // cb[r][l] .. cb[r][l + 1]: contig l's candidates in run r (each run is
    // id-sorted: binary search per contig)
    std::vector<std::vector<size_t>> cb(nruns, std::vector<size_t>(nseq + 1));
    for (size_t r = 0; r < nruns; ++r) {
      const int32_t *b = o_sid + run_lo[r], *e = o_sid + run_lo[r + 1];
      std::vector<size_t> &c = cb[r];
#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(static)
#endif
      for (int64_t l = 0; l <= ns; ++l)
        c[l] = static_cast<size_t>(
            std::lower_bound(b, e, static_cast<int32_t>(l)) - o_sid);
    }
    // the same-strand ranges of contig l (strand 0 fwd / 1 rev), in index
    // order; emit(strand, lo, hi)
    auto scan = [&](int64_t l, auto &&emit) {
      for (size_t r = 0; r < nruns; ++r) {
        size_t i = cb[r][l];
        const size_t e = cb[r][l + 1];
        while (i < e) {
          const bool rev = o_str[i] < 0;
          size_t j = i + 1;
          while (j < e && (o_str[j] < 0) == rev)
            ++j;
          emit(rev ? 1 : 0, i, j);
          i = j;
        }
      }
    };
    // pass 1: candidates and ranges per (contig, strand)
    std::vector<size_t> n_c(2 * nseq, 0), n_r(2 * nseq, 0);
#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(dynamic, 256)
#endif
    for (int64_t l = 0; l < ns; ++l)
      scan(l, [&](int s, size_t lo, size_t hi) {
        n_c[2 * l + s] += hi - lo;
        ++n_r[2 * l + s];
      });
    // group slots (non-empty keys, key order) and range offsets
    std::vector<size_t> gslot(2 * nseq), roff(2 * nseq);
    size_t ng = 0, nr = 0;
    for (size_t k = 0; k < 2 * nseq; ++k) {
      gslot[k] = ng;
      roff[k] = nr;
      if (n_c[k]) {
        ++ng;
        nr += n_r[k];
      }
    }
    gl.key.resize(ng);
    gl.count.resize(ng);
    gl.rbeg.resize(ng + 1);
    gl.ranges.resize(nr);
    for (size_t k = 0; k < 2 * nseq; ++k)
      if (n_c[k]) {
        gl.key[gslot[k]] = static_cast<int64_t>(k);
        gl.count[gslot[k]] = n_c[k];
        gl.rbeg[gslot[k]] = roff[k];
      }
    gl.rbeg[ng] = nr;
    // pass 2: the ranges
#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(dynamic, 256)
#endif
    for (int64_t l = 0; l < ns; ++l) {
      size_t at[2] = {roff[2 * l], roff[2 * l + 1]};
      scan(l, [&](int s, size_t lo, size_t hi) {
        gl.ranges[at[s]++] = {lo, hi};
      });
    }
  } else {
    // Counting sort over the dense key range, then each group's indices as
    // maximal consecutive ranges.
    const size_t nkeys = 2 * sequences.size();
    std::vector<uint32_t> kcnt(nkeys, 0u);
    for (size_t i = 0; i < n_orfs; ++i) {
      const int32_t sid = o_sid[i];
      if (sid < 0 || sid >= nseq32)
        continue;
      kcnt[(static_cast<size_t>(sid) << 1) | (o_str[i] < 0 ? 1u : 0u)]++;
    }
    std::vector<std::vector<size_t>> idx;
    for (size_t k = 0; k < nkeys; ++k) {
      if (!kcnt[k])
        continue;
      const uint32_t c = kcnt[k];
      kcnt[k] = static_cast<uint32_t>(idx.size()); // key -> group slot
      gl.key.push_back(static_cast<int64_t>(k));
      gl.count.push_back(c);
      idx.emplace_back();
      idx.back().reserve(c);
    }
    for (size_t i = 0; i < n_orfs; ++i) {
      const int32_t sid = o_sid[i];
      if (sid < 0 || sid >= nseq32)
        continue;
      idx[kcnt[(static_cast<size_t>(sid) << 1) | (o_str[i] < 0 ? 1u : 0u)]]
          .push_back(i);
    }
    for (const auto &v : idx) {
      for (size_t a = 0; a < v.size();) {
        size_t b = a + 1;
        while (b < v.size() && v[b] == v[b - 1] + 1)
          ++b;
        gl.ranges.push_back({v[a], v[b - 1] + 1});
        a = b;
      }
      gl.rbeg.push_back(gl.ranges.size());
    }
  }
  return gl;
}

// Pack consecutive (contig, strand) groups (group_list is in key order) into
// scoring units of up to pack_bp bases (0: one unit per group).
std::vector<std::vector<size_t>>
pack_units(const GroupList &group_list,
           const std::vector<std::string> &sequences, long pack_bp) {
  std::vector<std::vector<size_t>> units;
  UnitPacker packer(pack_bp);
  for (size_t gi = 0; gi < group_list.size(); ++gi) {
    const long len = static_cast<long>(
        sequences[static_cast<int32_t>(group_list.key[gi] >> 1)].size());
    if (packer.starts_unit(len))
      units.push_back({});
    units.back().push_back(gi);
  }
  return units;
}

// Strand token array of one contig (matches
// gene_finder.preprocess.encode_sequence): forward = per-base k=1 tokens;
// reverse = reverse-complement tokens.
void encode_strand_tokens(const std::string &seq, bool fwd, int8_t *tk) {
  NucleotideEncoder enc;
  const int L = static_cast<int>(seq.size());
#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(static) if (L > (1 << 16))
#endif
  for (int q = 0; q < L; ++q)
    tk[q] = static_cast<int8_t>(
        fwd ? enc.encode_base(seq[q])
            : enc.encode_base(detail::complement_base(seq[L - 1 - q])));
}

// Per-group host prep (strand token array + per-ORF coords + codon-GC
// features) of one scoring unit.
struct Prepped {
  std::vector<size_t> idxs;      // global ORF index per packed ORF
  std::vector<int> coffs;        // packed contig offsets [k+1]
  std::vector<int32_t> clo, chi; // per-ORF own-contig bounds (packed)
  std::vector<int8_t> tokens;    // int8 (values 0..vocab): 1 byte/base upload,
                                 // widened on-device to the encoder's token
                                 // type
  std::vector<int32_t> starts, stops;
  std::vector<float> fv;
  std::vector<int> order; // start-sorted (computed on the prep thread)
  // set instead of `tokens` when the GPU builds them (DeviceTokens)
  DeviceTokens dtok;
};

// One unit's prep (a pure function of the unit: runs on a prep lane).
// dev_feat: the GPU computes the codon-GC features (none on the host).
// dtok: build the tokens on the GPU from this 2-bit sequence (p.dtok, no
// host tokens).
Prepped prep_unit(const std::vector<size_t> &unit, const GroupList &group_list,
                  const std::vector<std::string> &sequences,
                  const std::vector<int64_t> &offsets, const ORFBatch &orfs,
                  int nf, bool dev_feat, EarlyTokens *early,
                  const DeviceTokens *dtok) {
  Prepped p;
  p.coffs.push_back(0);
  size_t n_tot = 0;
  for (size_t gi : unit)
    n_tot += group_list.count[gi];
  p.idxs.reserve(n_tot);
  p.starts.reserve(n_tot);
  p.stops.reserve(n_tot);
  p.clo.reserve(n_tot);
  p.chi.reserve(n_tot);
  if (dtok) {
    p.dtok.seq2bit = dtok->seq2bit;
    p.dtok.n_mask = dtok->n_mask;
  }
  int n_tok = 0; // packed length so far
  for (size_t gi : unit) {
    const int64_t key = group_list.key[gi];
    const size_t n_g = group_list.count[gi];
    const int32_t sid = static_cast<int32_t>(key >> 1);
    const int8_t strand = (key & 1) ? REVERSE_STRAND : FORWARD_STRAND;
    const std::string &seq = sequences[sid];
    const int L = static_cast<int>(seq.size());
    const int64_t base = offsets[sid];
    const int off = n_tok; // packed offset
    n_tok += L;
    const bool fwd = strand == FORWARD_STRAND;
    // the strand's tokens: taken from the early build when there is one (a
    // one-group unit takes the array itself)
    std::vector<int8_t> *pre =
        early ? &(fwd ? early->fwd : early->rev)[static_cast<size_t>(sid)]
              : nullptr;
    if (pre && pre->size() != static_cast<size_t>(L))
      pre = nullptr;
    if (dtok) {
      p.dtok.base.push_back(base);
      p.dtok.len.push_back(L);
      p.dtok.fwd.push_back(fwd ? 1 : 0);
    } else if (pre && unit.size() == 1) {
      p.tokens = std::move(*pre);
    } else {
      p.tokens.resize((size_t)off + L);
      if (pre)
        std::memcpy(p.tokens.data() + off, pre->data(), (size_t)L);
      else
        encode_strand_tokens(seq, fwd, p.tokens.data() + off);
    }
    p.coffs.push_back(off + L);
    const size_t m0 = p.starts.size();
    p.starts.resize(m0 + n_g);
    p.stops.resize(m0 + n_g);
    p.clo.resize(m0 + n_g, off);
    p.chi.resize(m0 + n_g, off + L);
    p.fv.resize(dev_feat ? 0 : (m0 + n_g) * nf, 0.0f);
    size_t m = 0;
    group_list.for_each(gi, [&](size_t i) {
      p.idxs.push_back(i);
      int ls = static_cast<int>(orfs.starts[i] - base);
      int le = static_cast<int>(orfs.stops[i] - base);
      // Map to the strand token array's frame (reverse: s = L - stop,
      // e = L - start), then shift into the packed array.
      if (strand == FORWARD_STRAND) {
        p.starts[m0 + m] = off + ls;
        p.stops[m0 + m] = off + le;
      } else {
        p.starts[m0 + m] = off + L - le;
        p.stops[m0 + m] = off + L - ls;
      }
      // Codon-GC features use forward coords + strand (strand-aware
      // internally); skipped when the GPU computes them (dev_feat).
      if (!dev_feat && nf > 0)
        codon_gc_features(seq, ls, le, strand, p.fv.data() + (m0 + m) * nf);
      ++m;
    });
  }
  p.order = SinglePassScorer::sort_by_start(p.starts);
  return p;
}

// Pinned unit staging sized once for the largest unit (no regrowth -- a
// device-synchronizing cudaFreeHost -- while units are in flight).
void reserve_unit_staging(SinglePassScorer &sp,
                          const std::vector<std::vector<size_t>> &units,
                          const GroupList &group_list,
                          const std::vector<std::string> &sequences) {
  size_t max_tok = 0, max_n = 0;
  bool packed = false;
  for (const auto &u : units) {
    packed |= u.size() > 1;
    size_t tok = 0, n = 0;
    for (size_t gi : u) {
      tok += sequences[static_cast<int32_t>(group_list.key[gi] >> 1)].size();
      n += group_list.count[gi];
    }
    max_tok = std::max(max_tok, tok);
    max_n = std::max(max_n, n);
  }
  // pinned staging pays off only with units to overlap (a whole genome is
  // 1-2 units; pinning costs more than it saves there)
  sp.reserve_units(max_tok, max_n, units.size() > 2, packed);
}

// Debug: DGF_DUMP_SCORES=<file> appends every candidate's (seq_id, start,
// stop, strand, score as hexfloat) for exact A/B checks.
void dump_scores(const char *dump, const ORFBatch &orfs,
                 const std::vector<float> &all_scores) {
  std::ofstream f(dump, std::ios::app);
  for (size_t i = 0; i < orfs.size(); ++i)
    f << orfs.seq_ids[i] << ' ' << orfs.starts[i] << ' ' << orfs.stops[i] << ' '
      << int(orfs.strands[i]) << ' ' << std::hexfloat << all_scores[i]
      << std::defaultfloat << '\n';
}

} // namespace

// Unit-prep lanes (and prefetch depth) of the single-pass scorer:
// DGF_PREP_LANES, default 6 with a thread budget of >= 24, else 4 (fast
// towers score a unit faster than one lane preps it; with --partial-genes
// the lanes share the cores with the streaming worker).
static int prep_lane_count() {
  static const int n = static_cast<int>(
      env_int64("DGF_PREP_LANES", omp_budget() >= 24 ? 6 : 4, 1, 64));
  return n;
}

void InferencePipeline::Impl::start_early_tokens(
    const std::vector<std::string> &sequences) {
  drop_early_tokens();
  // genome-sized batches only (a metagenome's many small contigs pack into
  // units; their tokens stay with the unit preps)
  constexpr size_t kMaxContigs = 64;
  if (!single_pass_scorer_ || sequences.empty() ||
      sequences.size() > kMaxContigs)
    return;
  if (!prep_lanes_)
    prep_lanes_ = std::make_unique<HelperLanes>(prep_lane_count());
  const int budget = omp_budget();
  early_tok_ = prep_lanes_->submit(0, [&sequences, budget] {
    omp_adopt(budget);
    EarlyTokens t;
    t.fwd.resize(sequences.size());
    t.rev.resize(sequences.size());
    for (size_t i = 0; i < sequences.size(); ++i) {
      const std::string &seq = sequences[i];
      t.fwd[i].resize(seq.size());
      encode_strand_tokens(seq, true, t.fwd[i].data());
      t.rev[i].resize(seq.size());
      encode_strand_tokens(seq, false, t.rev[i].data());
    }
    return t;
  });
  early_tok_seqs_ = &sequences;
}

void InferencePipeline::Impl::drop_early_tokens() noexcept {
  if (early_tok_.valid()) {
    early_tok_.wait();
    early_tok_ = {};
  }
  early_tok_seqs_ = nullptr;
}

void InferencePipeline::Impl::score_single_pass(
    const std::vector<std::string> &sequences,
    const std::vector<int64_t> &offsets, const ORFBatch &orfs,
    std::vector<float> &all_scores,
    const std::function<void(size_t)> *on_unit) {
  const int nf = sp_geo_.n_features;
  // When the GPU computes the fv (gpu_features), the host prep
  // skips codon_gc_features entirely - the dominant host cost for small models.
  // The scorer (upload_unit: codon_gc_features_prefix) fills d_fv_full_
  // on-device instead.
  const bool dev_feat = nf > 0 && sp_geo_.gpu_features != 0;

  double _wr_grp = now_ms();
  const GroupList group_list = group_by_contig_strand(sequences, orfs);

  // Per-unit host prep (strand tokens, per-ORF coords, codon-GC features)
  // runs on the prep lanes while the GPU scores earlier units;
  // codon_gc_features is thread-safe and each prep uses its own encoder.
  // Consecutive (contig, strand) groups (group_list is in key order) pack
  // into scoring units of up to DGF_PACK_BP bases (default 4 Mbp; 0 = one
  // unit per group). A unit with several contigs is scored in one enqueue
  // (one upload, full fusion batches, one D2H + sync) instead of one call
  // each - the dominant cost on fragmented / metagenomic assemblies.
  wr_stage("sp_grouping", _wr_grp);
  const std::vector<std::vector<size_t>> units =
      pack_units(group_list, sequences, pack_bp_limit(*single_pass_scorer_));

  // the early strand tokens of this batch, if built (waited for here: the
  // preps read them)
  EarlyTokens early;
  EarlyTokens *early_ptr = nullptr;
  if (early_tok_.valid()) {
    if (early_tok_seqs_ == &sequences) {
      early = early_tok_.get();
      early_ptr = early.fwd.size() == sequences.size() ? &early : nullptr;
    } else {
      drop_early_tokens();
    }
  }
  early_tok_seqs_ = nullptr;
  // Strand tokens built on the GPU from the batch's 2-bit sequence (already
  // there for the ORF scan): the unit preps skip the host token build and
  // the units their token upload. Not for batches with early host tokens
  // (whole genomes: built under the ORF scan, unit 0 pre-encoded).
  DeviceTokens dtok_src;
  const bool gpu_tok = !early_ptr && seq_dev_seqs_ == &sequences &&
                       &offsets == &scratch_offsets_;
  if (DGF_ENV_ON_CACHED("DGF_STAGE_PROFILE"))
    std::cerr << "[stage] sp_tokens " << (gpu_tok ? "gpu" : "host") << "\n";
  if (gpu_tok) {
    CHECK_CUDA(cudaEventSynchronize(seq_h2d_ev_)); // (long done: the scan)
    dtok_src.seq2bit = d_seq2bit_.data();
    dtok_src.n_mask = seq_dev_masked_ ? d_n_mask_.data() : nullptr;
  }
  auto prep = [&](size_t ui) -> Prepped {
    return prep_unit(units[ui], group_list, sequences, offsets, orfs, nf,
                     dev_feat, early_ptr, gpu_tok ? &dtok_src : nullptr);
  };
  if (units.empty())
    return;
  const int prep_budget = omp_budget();
  auto prep_t = [&prep, prep_budget](size_t ui) {
    omp_adopt(prep_budget);
    return prep(ui);
  };
  // Prefetch depth = the prep lanes (prep_lane_count): a small unit followed
  // by a large one does not expose the large one's prep, and the preps keep
  // up with the fast towers' GPU time. Each prep is a pure function of its
  // unit, so the order of completion does not matter. Preps run on the
  // pipeline's persistent lanes (unit ui on lane ui % lanes). A lane's future
  // does not wait in its destructor, so every queued prep is waited for
  // before this frame (whose locals it reads) unwinds.
  const size_t depth = static_cast<size_t>(prep_lane_count());
  if (!prep_lanes_)
    prep_lanes_ = std::make_unique<HelperLanes>(static_cast<int>(depth));
  auto launch_prep = [&](size_t ui) {
    return prep_lanes_->submit(ui, [&prep_t, ui] { return prep_t(ui); });
  };
  struct PrepQueue : std::deque<std::future<Prepped>> {
    ~PrepQueue() {
      for (auto &f : *this)
        if (f.valid())
          f.wait();
    }
  } next;
  // Unit 0 is one contig strand with early tokens: its prep takes that very
  // array (moved, same storage), so the scorer can upload and encode it now,
  // under the unit preps (read before they start: the prep moves the vector).
  const int8_t *pre_tok = nullptr;
  int pre_sid = -1;
  bool pre_fwd = true;
  if (early_ptr && units[0].size() == 1) {
    const int64_t key = group_list.key[units[0][0]];
    pre_sid = static_cast<int>(key >> 1);
    pre_fwd = (key & 1) == 0;
    const std::vector<int8_t> &v =
        (pre_fwd ? early.fwd : early.rev)[static_cast<size_t>(pre_sid)];
    if (v.size() == sequences[pre_sid].size() && !v.empty())
      pre_tok = v.data();
  }
  for (size_t ui = 0; ui < std::min(depth, units.size()); ++ui)
    next.push_back(launch_prep(ui));
  // (the preps above start before the staging below is pinned: they overlap)
  reserve_unit_staging(*single_pass_scorer_, units, group_list, sequences);
  struct PreEncodeGuard {
    SinglePassScorer &sp;
    ~PreEncodeGuard() { sp.clear_pre_encode(); }
  } pre_guard{*single_pass_scorer_};
  if (pre_tok) {
    // unit 0's strand-frame footprint (prep_unit's coordinate mapping)
    const size_t g0 = units[0][0];
    const int64_t base = offsets[pre_sid];
    const int L = static_cast<int>(sequences[pre_sid].size());
    int lo = std::numeric_limits<int>::max(),
        hi = std::numeric_limits<int>::min();
    group_list.for_each(g0, [&](size_t i) {
      const int ls = static_cast<int>(orfs.starts[i] - base);
      const int le = static_cast<int>(orfs.stops[i] - base);
      lo = std::min(lo, pre_fwd ? ls : L - le);
      hi = std::max(hi, pre_fwd ? le : L - ls);
    });
    if (group_list.count[g0] > 0)
      single_pass_scorer_->pre_encode(pre_tok, L, lo, hi);
  }
  double _wr_wait = 0, _wr_score = 0;
  // Unit ui is queued on the GPU before unit ui-1 is collected, so the GPU
  // works on ui while the host scatters ui-1's scores, runs the per-unit
  // callback and stages ui+1 (no GPU idle across that turnaround).
  std::deque<std::pair<size_t, Prepped>> queued; // <= 2, oldest first
  auto collect_oldest = [&]() {
    double _c0 = now_ms();
    // collect() reads the queued unit's order: pop only afterwards
    const std::vector<float> sc = single_pass_scorer_->collect();
    const size_t ui = queued.front().first;
    const std::vector<size_t> &idxs = queued.front().second.idxs;
    for (size_t m = 0; m < idxs.size(); ++m)
      all_scores[idxs[m]] = sc[m];
    queued.pop_front();
    _wr_score += now_ms() - _c0;
    if (on_unit) {
      // groups are sorted by key = sid<<1|strand and units are consecutive,
      // so every contig below the next unit's first contig is fully scored.
      (*on_unit)(
          ui + 1 < units.size()
              ? static_cast<size_t>(group_list.key[units[ui + 1][0]] >> 1)
              : sequences.size());
    }
  };
  try {
    for (size_t ui = 0; ui < units.size(); ++ui) {
      double _w0 = now_ms();
      Prepped cur = [&] {
        DGF_NVTX_RANGE("sp_prep_wait");
        return next.front().get();
      }();
      next.pop_front();
      _wr_wait += now_ms() - _w0;
      _w0 = now_ms();
      if (ui + depth < units.size())
        next.push_back(launch_prep(ui + depth));
      // Prepped is moved into `queued` before the enqueue: the queued unit
      // keeps &order (vector storage does not move with the Prepped).
      queued.emplace_back(ui, std::move(cur));
      Prepped &q = queued.back().second;
      const DeviceTokens *dt = q.dtok.base.empty() ? nullptr : &q.dtok;
      if (q.coffs.size() == 2)
        single_pass_scorer_->enqueue(q.tokens, q.starts, q.stops, q.fv,
                                     &q.order, nullptr, nullptr, nullptr, dt);
      else
        single_pass_scorer_->enqueue(q.tokens, q.starts, q.stops, q.fv,
                                     &q.order, &q.coffs, &q.clo, &q.chi, dt);
      _wr_score += now_ms() - _w0;
      while (queued.size() > 1u)
        collect_oldest();
    }
    while (!queued.empty())
      collect_oldest();
  } catch (...) {
    // drain the scorer so its staging is not left referencing dead units
    // (`queued`, which owns their orders, is about to go)
    single_pass_scorer_->discard_inflight();
    throw;
  }
  if (DGF_ENV_ON_CACHED("DGF_STAGE_PROFILE"))
    std::cerr << "[stage+] sp_prep_wait " << _wr_wait << " ms  sp_score "
              << _wr_score << " ms  (" << units.size() << " units)\n";
  if (const char *dump = std::getenv("DGF_DUMP_SCORES"))
    dump_scores(dump, orfs, all_scores);
}

} // namespace dgf
