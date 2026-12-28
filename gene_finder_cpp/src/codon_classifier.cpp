// C++ port of gene_finder.codon_table.classifier: the 6-frame scan
// (classify_scan / classify_fasta, as Python classify_genome; the inference
// path), the set-B ORF path (classify_from_set_b_orfs) and the TGA read-through
// test.
//
// classify_from_set_b_orfs walks each set-B ORF (stops = {TAA, TAG}) once,
// updating both stop-set statistics in lockstep and recovering set-A
// (table-11) sub-spans by splitting at internal TGAs. Decision rule and
// thresholds mirror the Python implementation byte-for-byte; parity is
// enforced by tests in ``tests/codon_table/`` (Python) and
// ``tests/test_codon_classifier.cpp`` (C++).

#include "dgf/codon_classifier.hpp"

#include "dgf/fasta_reader.hpp"

#include "codon_index.cuh"
#include "codon_scan_core.hpp"
#include "omp_budget.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

namespace dgf {

namespace {

// Table-11 stop index of TGA (detail::t11_stop: 0 = TAA, 1 = TAG, 2 = TGA).
constexpr int kStopTGA = 2;

// Upper-cased reverse complement. Any byte but ACGT (after upper-casing)
// becomes N: like Python's revcomp, which keeps it, it then matches no stop
// or start codon (U included, so RNA input is not read as T here).
std::string revcomp_upper(std::string_view src) {
  std::string out;
  out.resize(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) {
    char c = src[src.size() - 1 - i];
    if (c >= 'a' && c <= 'z')
      c = static_cast<char>(c - 32);
    out[i] = detail::complement(c);
  }
  return out;
}

std::string upper_copy(std::string_view src) {
  std::string out;
  out.resize(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) {
    char c = src[i];
    if (c >= 'a' && c <= 'z')
      c = static_cast<char>(c - 32);
    out[i] = c;
  }
  return out;
}

// Walk one set-B ORF (codon-aligned, terminating at its set-B stop).
// Returns set-A (rel_start, rel_stop) sub-spans; updates t11/t425 stats.
std::vector<std::pair<int, int>> walk_set_b_orf(const std::string &orf_seq,
                                                int long_threshold,
                                                StopSetStats &t11,
                                                StopSetStats &t425) {
  std::vector<std::pair<int, int>> sub_spans;
  const int n = static_cast<int>(orf_seq.size());
  if (n < 6)
    return sub_spans;

  const char term0 = orf_seq[n - 3];
  const char term1 = orf_seq[n - 2];
  const char term2 = orf_seq[n - 1];
  const int term_idx = detail::t11_stop(term0, term1, term2);

  int a_start = 0; // ORF starts with a start codon by construction
  int b_tga_internal = 0;

  // Walk codons strictly between the start codon and the terminal stop.
  for (int i = 3; i + 3 <= n - 3; i += 3) {
    const char c0 = orf_seq[i];
    const char c1 = orf_seq[i + 1];
    const char c2 = orf_seq[i + 2];
    const bool is_tga = (c0 == 'T' && c1 == 'G' && c2 == 'A');
    if (is_tga) {
      if (a_start >= 0) {
        detail::add_orf_stats(t11, (i - a_start) / 3, long_threshold, kStopTGA);
        sub_spans.emplace_back(a_start, i + 3);
      }
      a_start = -1;
      ++b_tga_internal;
    } else if (a_start < 0 && detail::common_start(c0, c1, c2)) {
      a_start = i;
    }
  }

  // The terminal set-B stop also closes the active set-A ORF.
  if (a_start >= 0) {
    detail::add_orf_stats(t11, (n - 3 - a_start) / 3, long_threshold, term_idx);
    sub_spans.emplace_back(a_start, n);
  }

  // The set-B ORF itself, with its internal TGAs.
  detail::add_orf_stats(t425, (n - 3) / 3, long_threshold, term_idx,
                        b_tga_internal);

  return sub_spans;
}

ClassifierResult decide(const StopSetStats &t11, const StopSetStats &t425,
                        std::int64_t nt_scanned, int long_threshold) {
  ClassifierResult r;
  r.t11_stats = t11;
  r.t4_25_stats = t425;
  r.n_long_t11_set = t11.n_long;
  r.n_long_t4_25_set = t425.n_long;
  r.nt_scanned = nt_scanned;
  r.long_threshold_codons = long_threshold;

  const double n_a = static_cast<double>(t11.n_long);
  const double n_b = static_cast<double>(t425.n_long);
  if (n_b > 0.0) {
    r.long_ratio = n_a / n_b;
  } else {
    r.long_ratio = (n_a == 0.0) ? 1.0 : std::numeric_limits<double>::infinity();
  }

  const double long_total_b = static_cast<double>(t425.long_total_codons);
  r.in_frame_tga_rate =
      (long_total_b > 0.0)
          ? static_cast<double>(t425.in_frame_tga_count_in_long) / long_total_b
          : 0.0;

  // Mirrors the Python decision rule in
  // gene_finder/codon_table/classifier.py::_decide. The a_max override
  // comes first: a TGA-free in-frame stretch >= 5x long_threshold can only
  // exist if TGA is a stop. Without this gate, high-GC T11 organisms whose
  // tga_rate drifts above 0.012 (because more CDSs end in TGA) get
  // misclassified as T25. It is suppressed when the genome carries a clear
  // table-4 signature (low long_ratio AND tga_rate below high-GC-T11 levels):
  // a Mollicute can hold one long TGA-free ORF.
  const std::int64_t a_max = t11.max_codons;
  const std::int64_t long_cds_codons =
      static_cast<std::int64_t>(kCodonClassifierLongCdsMult) * long_threshold;
  const bool t4_signature =
      r.long_ratio < kCodonClassifierRatioT4SigMax &&
      r.in_frame_tga_rate < kCodonClassifierTgaRateT4SigMax;
  if (a_max >= long_cds_codons && !t4_signature) {
    r.best_table = 11;
    r.confidence =
        std::min(1.0, static_cast<double>(a_max) /
                          (2.0 * static_cast<double>(long_cds_codons)));
  } else if (r.in_frame_tga_rate >= kCodonClassifierGlyTgaRate) {
    r.best_table = 25;
    r.confidence = std::min(1.0, 1.0 - r.long_ratio);
  } else if (r.in_frame_tga_rate < kCodonClassifierTgaRateT11Max) {
    r.best_table = 11;
    r.confidence = std::min(1.0, r.long_ratio);
  } else if (r.long_ratio < kCodonClassifierRatioT11Hi) {
    r.best_table = 4;
    r.confidence = std::min(1.0, 1.0 - r.long_ratio);
  } else {
    r.best_table = 11;
    r.confidence = std::min(1.0, r.long_ratio);
  }
  r.rule_table = r.best_table;
  return r;
}

// ---------------------------------------------------------------------------
// TGA read-through test (mirrors the Python section of the same name)
// ---------------------------------------------------------------------------

inline bool is_rt_stop(int c) {
  return c == detail::kTAA || c == detail::kTAG || c == detail::kTGA;
}

// (7 x 65) quantised log-probability tables (Python _quantized_log_tables):
// rows 0-2 sense offsets, 3-5 antisense, 6 pooled noncoding; stops and N = 0.
void quantised_log_tables(const std::int64_t counts[3][64],
                          std::int64_t q[7][65]) {
  std::int64_t six[6][64];
  for (int k = 0; k < 3; ++k)
    for (int x = 0; x < 64; ++x) {
      six[k][x] = counts[k][x];
      six[k + 3][x] = counts[k][detail::rc_codon_idx(x)];
    }
  std::int64_t pooled[64];
  for (int x = 0; x < 64; ++x) {
    pooled[x] = 0;
    for (int k = 0; k < 6; ++k)
      pooled[x] += six[k][x];
  }
  for (int row = 0; row < 7; ++row) {
    const std::int64_t *cnt = (row < 6) ? six[row] : pooled;
    const std::int64_t pseudo = (row < 6) ? 1 : 6;
    std::int64_t tot = pseudo * 61;
    for (int x = 0; x < 64; ++x)
      if (!is_rt_stop(x))
        tot += cnt[x];
    for (int x = 0; x < 65; ++x) {
      if (x == 64 || is_rt_stop(x)) {
        q[row][x] = 0;
        continue;
      }
      const double p =
          static_cast<double>(cnt[x] + pseudo) / static_cast<double>(tot);
      q[row][x] = static_cast<std::int64_t>(
          std::nearbyint(kReadthroughScale * std::log(p)));
    }
  }
}

// Threads for the read-through test: it handles about kReadthroughMaxOrfs
// ORFs (hash-sampled; not a hard cap), so a few threads suffice (and do not
// oversubscribe dgf_infer's concurrent pipelines); small inputs stay
// single-threaded.
inline int readthrough_threads(long n_orfs) {
  if (n_orfs < 64)
    return 1;
  return std::max(1, std::min(8, omp_budget()));
}

std::vector<std::string> oriented_orf_seqs(const std::vector<std::string> &seqs,
                                           const std::vector<OrfSpan> &spans) {
  // An out-of-range span (never produced by the collectors) becomes an empty
  // string, which readthrough_test skips.
  std::vector<std::string> out(spans.size());
  const long n = static_cast<long>(spans.size());
#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(static) num_threads(readthrough_threads(n))
#endif
  for (long i = 0; i < n; ++i) {
    const OrfSpan &sp = spans[i];
    const std::string &seq = seqs[sp.seq_idx];
    if (sp.start < 0 || sp.stop > static_cast<int>(seq.size()) ||
        sp.stop <= sp.start)
      continue;
    const std::string_view fwd = std::string_view(seq).substr(
        static_cast<std::size_t>(sp.start),
        static_cast<std::size_t>(sp.stop - sp.start));
    out[i] = sp.strand == 1 ? upper_copy(fwd) : revcomp_upper(fwd);
  }
  return out;
}

// What the decision tree would pick without the a_max override (Python
// _table_without_long_orf_override).
inline int table_without_long_orf_override(const ClassifierResult &r) {
  if (r.in_frame_tga_rate >= kCodonClassifierGlyTgaRate)
    return 25;
  if (r.in_frame_tga_rate < kCodonClassifierTgaRateT11Max)
    return 11;
  return r.long_ratio < kCodonClassifierRatioT11Hi ? 4 : 11;
}

// Second stage of the decision (Python _readthrough_gate/_apply_readthrough):
// the rule picked 4/25, or picked 11 only through the a_max override while the
// TGA statistics point to 4/25.
inline bool readthrough_gate(const ClassifierResult &r) {
  if (r.best_table == 4 || r.best_table == 25)
    return true;
  return r.t11_stats.max_codons >=
             static_cast<std::int64_t>(kCodonClassifierLongCdsMult) *
                 r.long_threshold_codons &&
         table_without_long_orf_override(r) != 11;
}

void apply_readthrough(ClassifierResult &r,
                       const std::vector<std::string> &orf_seqs) {
  const auto nk = readthrough_test(orf_seqs);
  const std::int64_t n = nk.first, k = nk.second;
  const double llr = readthrough_llr(n, k);
  r.readthrough = true;
  r.readthrough_sites = n;
  r.readthrough_continued = k;
  r.readthrough_llr = llr;
  if (llr >= kReadthroughMinLlr) {
    if (r.best_table == 11) // a_max override overruled: TGA reads as sense
      r.best_table = table_without_long_orf_override(r);
  } else if (llr <= kReadthroughStopLlr) {
    r.best_table = 11;
  } else if (r.n_long_t4_25_set < kReadthroughMinRuleLongOrfs) {
    r.best_table = 11; // inconclusive and the rule rests on < 2 long ORFs
  }                    // else inconclusive: the rule's pick stands
  r.confidence = readthrough_confidence(llr, r.best_table != 11);
}

// Longest ORF per (contig, strand, stop codon) - the scan's set-B ORF. The
// stop sits at `stop` on the + strand and at `start` on the - strand.
std::vector<char> longest_per_stop_mask(const std::vector<OrfSpan> &orfs) {
  auto stop_of = [&](std::size_t i) {
    return orfs[i].strand == 1 ? orfs[i].stop : orfs[i].start;
  };
  std::vector<std::size_t> order(orfs.size());
  for (std::size_t i = 0; i < order.size(); ++i)
    order[i] = i;
  std::sort(order.begin(), order.end(), [&](std::size_t x, std::size_t y) {
    const OrfSpan &a = orfs[x], &b = orfs[y];
    if (a.seq_idx != b.seq_idx)
      return a.seq_idx < b.seq_idx;
    if (a.strand != b.strand)
      return a.strand < b.strand;
    if (stop_of(x) != stop_of(y))
      return stop_of(x) < stop_of(y);
    if (a.stop - a.start != b.stop - b.start)
      return a.stop - a.start > b.stop - b.start;
    return x < y;
  });
  std::vector<char> mask(orfs.size(), 0);
  for (std::size_t k = 0; k < order.size(); ++k) {
    const std::size_t i = order[k];
    if (k == 0) {
      mask[i] = 1;
      continue;
    }
    const std::size_t j = order[k - 1];
    if (orfs[i].seq_idx != orfs[j].seq_idx ||
        orfs[i].strand != orfs[j].strand || stop_of(i) != stop_of(j))
      mask[i] = 1;
  }
  return mask;
}

void process_orf_into(const std::vector<std::string> &sequences,
                      const OrfSpan &orf, int long_threshold, StopSetStats &t11,
                      StopSetStats &t425, std::vector<OrfSpan> *set_a_out) {
  const std::string &seq = sequences[orf.seq_idx];
  const int start = orf.start;
  const int stop = orf.stop;
  if (start < 0 || stop > static_cast<int>(seq.size()) || stop <= start) {
    return;
  }
  std::string forward = upper_copy(std::string_view(seq).substr(
      static_cast<std::size_t>(start), static_cast<std::size_t>(stop - start)));
  std::string oriented = (orf.strand == 1) ? forward : revcomp_upper(forward);
  const auto sub_spans = walk_set_b_orf(oriented, long_threshold, t11, t425);
  if (set_a_out == nullptr)
    return;

  const int L = stop - start;
  for (const auto &rs_re : sub_spans) {
    const int rs = rs_re.first;
    const int re = rs_re.second;
    OrfSpan sub;
    sub.seq_idx = orf.seq_idx;
    sub.strand = orf.strand;
    if (orf.strand == 1) {
      sub.start = start + rs;
      sub.stop = start + re;
    } else {
      sub.start = start + (L - re);
      sub.stop = start + (L - rs);
    }
    set_a_out->push_back(sub);
  }
}

} // namespace

ClassifierResult
classify_from_set_b_orfs(const std::vector<std::string> &sequences,
                         const std::vector<OrfSpan> &orfs,
                         std::vector<OrfSpan> &set_a_orfs, int long_threshold,
                         std::int64_t nt_scanned) {
  StopSetStats t11;
  StopSetStats t425;
  set_a_orfs.clear();
  set_a_orfs.reserve(orfs.size());

  // An ORF list may hold every in-frame start per stop; the scan path counts
  // one set-B ORF per stop (the longest), so only those feed the statistics
  // (Python classify_from_set_b_orfs). Nested ones still yield set-A spans.
  const std::vector<char> primary = longest_per_stop_mask(orfs);
  StopSetStats scratch11, scratch425;
  for (std::size_t i = 0; i < orfs.size(); ++i) {
    if (primary[i])
      process_orf_into(sequences, orfs[i], long_threshold, t11, t425,
                       &set_a_orfs);
    else
      process_orf_into(sequences, orfs[i], long_threshold, scratch11,
                       scratch425, &set_a_orfs);
  }

  if (nt_scanned <= 0) {
    std::int64_t total = 0;
    for (const auto &s : sequences)
      total += static_cast<std::int64_t>(s.size());
    nt_scanned = 2 * total;
  }

  ClassifierResult r = decide(t11, t425, nt_scanned, long_threshold);
  if (readthrough_gate(r)) {
    // Long set-B ORFs from the list (Python _sample_long_set_b_orfs).
    std::vector<OrfSpan> long_orfs;
    for (std::size_t i = 0; i < orfs.size(); ++i)
      if (primary[i] &&
          (orfs[i].stop - orfs[i].start - 3) / 3 >= long_threshold)
        long_orfs.push_back(orfs[i]);
    const std::int64_t stride =
        readthrough_stride(static_cast<std::int64_t>(long_orfs.size()));
    if (stride > 1) {
      std::vector<OrfSpan> kept;
      for (const auto &orf : long_orfs)
        if ((readthrough_orf_hash(orf.seq_idx, orf.start, orf.strand) &
             static_cast<std::uint64_t>(stride - 1)) == 0)
          kept.push_back(orf);
      long_orfs.swap(kept);
    }
    apply_readthrough(r, oriented_orf_seqs(sequences, long_orfs));
  }
  return r;
}

namespace {

// The interior codons (index 1 .. m-2) of every usable ORF (length >= 9, a
// multiple of 3), back to back: ORF r's are cid0[first[r] .. first[r+1]),
// codon ids at nt offset 0 (64 = a non-ACGT base).
struct InteriorCodons {
  std::vector<std::size_t> orf_idx; // index into orf_seqs
  std::vector<std::int64_t> first{0};
  std::vector<std::uint8_t> cid0;
  int nthr = 1; // threads for both passes (readthrough_threads)
};

// Pass 1: codon counts at nt offsets 0/+1/+2 of every interior codon (the
// three frame tables) into counts; the offset-0 ids are kept for pass 2.
// Integer sums only, so the thread count cannot change the result.
InteriorCodons interior_codon_counts(const std::vector<std::string> &orf_seqs,
                                     std::int64_t counts[3][64]) {
  static const auto lut = [] {
    std::array<std::uint8_t, 256> t{};
    t.fill(4);
    t['A'] = t['a'] = 0;
    t['C'] = t['c'] = 1;
    t['G'] = t['g'] = 2;
    t['T'] = t['t'] = 3;
    return t;
  }();
  InteriorCodons ic;
  for (std::size_t r = 0; r < orf_seqs.size(); ++r) {
    const std::int64_t n = static_cast<std::int64_t>(orf_seqs[r].size());
    if (n < 9 || n % 3 != 0)
      continue;
    ic.orf_idx.push_back(r);
    ic.first.push_back(ic.first.back() + n / 3 - 2);
  }
  const long n_orfs = static_cast<long>(ic.orf_idx.size());
  ic.cid0.resize(static_cast<std::size_t>(ic.first.back()));
  ic.nthr = readthrough_threads(n_orfs);
  std::int64_t cnt[192] = {}; // [offset * 64 + codon]
#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(dynamic, 8) num_threads(ic.nthr)             \
    reduction(+ : cnt[ : 192])
#endif
  for (long r = 0; r < n_orfs; ++r) {
    const std::string &s = orf_seqs[ic.orf_idx[r]];
    const std::int64_t m = static_cast<std::int64_t>(s.size()) / 3;
    std::uint8_t *out = ic.cid0.data() + ic.first[r];
    auto nt = [&](std::int64_t p) -> int {
      return lut[static_cast<unsigned char>(s[p])];
    };
    for (std::int64_t i = 1; i < m - 1; ++i) {
      const std::int64_t p = 3 * i;
      const int b0 = nt(p), b1 = nt(p + 1), b2 = nt(p + 2), b3 = nt(p + 3),
                b4 = nt(p + 4);
      const int c0 = (b0 | b1 | b2) > 3 ? 64 : detail::codon_idx(b0, b1, b2);
      const int c1 = (b1 | b2 | b3) > 3 ? 64 : detail::codon_idx(b1, b2, b3);
      const int c2 = (b2 | b3 | b4) > 3 ? 64 : detail::codon_idx(b2, b3, b4);
      if (c0 < 64)
        ++cnt[c0];
      if (c1 < 64)
        ++cnt[64 + c1];
      if (c2 < 64)
        ++cnt[128 + c2];
      out[i - 1] = static_cast<std::uint8_t>(c0);
    }
  }
  for (int k = 0; k < 3; ++k)
    for (int x = 0; x < 64; ++x)
      counts[k][x] = cnt[k * 64 + x];
  return ic;
}

// Pass 2 for one ORF (interior codon ids c[0 .. cn)): every interior TGA is a
// site (n_sites); it continues (n_cont) when the frame-0 model beats the six
// others on the `window` codons before it and on those after it. Prefix sums
// of the 7 models cover only the span the windows can touch ([first TGA - W,
// last TGA + W], clipped to the interior); cs is the caller's scratch.
// `site` is the codon under test (TGA, or TAG for table 15).
void count_sites(const std::uint8_t *c, std::int64_t cn, int site,
                 const std::int64_t q[7][65], int window,
                 std::vector<std::int64_t> &cs, std::int64_t &n_sites,
                 std::int64_t &n_cont) {
  std::int64_t j_first = -1, j_last = -1;
  for (std::int64_t j = 0; j < cn; ++j)
    if (c[j] == site) {
      if (j_first < 0)
        j_first = j;
      j_last = j;
    }
  if (j_first < 0)
    return;
  const std::int64_t lo = std::max<std::int64_t>(0, j_first - window);
  const std::int64_t hi = std::min<std::int64_t>(cn, j_last + 1 + window);
  const std::int64_t len = hi - lo; // prefix x <-> codon j = lo + x
  cs.assign(7 * static_cast<std::size_t>(len + 1), 0);
  for (int k = 0; k < 7; ++k) {
    std::int64_t *p = cs.data() + k * (len + 1);
    const std::int64_t *qk = q[k];
    for (std::int64_t x = 0; x < len; ++x)
      p[x + 1] = p[x] + qk[c[lo + x]];
  }
  // window over codon indices [a, b) (interior j = codon index - 1)
  auto frame0_wins = [&](std::int64_t a, std::int64_t b) {
    if (b <= a)
      return false;
    const std::int64_t xa = a - 1 - lo, xb = b - 1 - lo;
    const std::int64_t s0 = cs[xb] - cs[xa];
    for (int k = 1; k < 7; ++k) {
      const std::int64_t *p = cs.data() + k * (len + 1);
      if (p[xb] - p[xa] >= s0)
        return false;
    }
    return true;
  };
  const std::int64_t m = cn + 2;
  for (std::int64_t j = j_first; j <= j_last; ++j) {
    if (c[j] != site)
      continue;
    const std::int64_t t = j + 1;
    ++n_sites;
    if (frame0_wins(std::max<std::int64_t>(1, t - window), t) &&
        frame0_wins(t + 1, std::min<std::int64_t>(m - 1, t + 1 + window)))
      ++n_cont;
  }
}

} // namespace

std::pair<std::int64_t, std::int64_t>
readthrough_test(const std::vector<std::string> &orf_seqs, int window,
                 bool tag_sense) {
  std::int64_t counts[3][64];
  const InteriorCodons ic = interior_codon_counts(orf_seqs, counts);
  std::int64_t q[7][65];
  quantised_log_tables(counts, q);
  const long n_orfs = static_cast<long>(ic.orf_idx.size());
  std::int64_t n_sites = 0, n_cont = 0;
#ifdef DGF_WITH_OPENMP
#pragma omp parallel num_threads(ic.nthr) reduction(+ : n_sites, n_cont)
#endif
  {
    std::vector<std::int64_t> cs;
#ifdef DGF_WITH_OPENMP
#pragma omp for schedule(dynamic, 8)
#endif
    for (long r = 0; r < n_orfs; ++r)
      count_sites(ic.cid0.data() + ic.first[r], ic.first[r + 1] - ic.first[r],
                  tag_sense ? detail::kTAG : detail::kTGA, q, window, cs,
                  n_sites, n_cont);
  }
  return {n_sites, n_cont};
}

double readthrough_llr(std::int64_t n_sites, std::int64_t n_continued) {
  const double a = std::log(kReadthroughPSense / kReadthroughPStop);
  const double b =
      std::log((1.0 - kReadthroughPSense) / (1.0 - kReadthroughPStop));
  return static_cast<double>(n_continued) * a +
         static_cast<double>(n_sites - n_continued) * b;
}

double readthrough_confidence(double llr, bool sense) {
  const double x = sense ? llr : -llr;
  if (x >= 0.0)
    return 1.0 / (1.0 + std::exp(-x));
  const double e = std::exp(x);
  return e / (1.0 + e);
}

std::uint64_t readthrough_orf_hash(std::int64_t contig, std::int64_t fwd_start,
                                   int strand) {
  return detail::readthrough_hash(contig, fwd_start, strand);
}

std::int64_t readthrough_stride(std::int64_t n_long, int max_orfs) {
  std::int64_t s = 1;
  while (n_long > static_cast<std::int64_t>(max_orfs) * s)
    s *= 2;
  return s;
}

std::vector<OrfSpan>
collect_long_set_b_orfs_cpu(const std::vector<std::string> &sequences,
                            int long_threshold, std::int64_t stride,
                            bool tag_sense) {
  // Set-B state machine of detail::scan_frame (first start after the previous
  // TAA/TAG -> next TAA/TAG), emitting the long, hash-selected ORFs.
  std::vector<OrfSpan> out;
  const std::uint64_t mask = static_cast<std::uint64_t>(stride - 1);
  for (std::size_t ci = 0; ci < sequences.size(); ++ci) {
    const char *p = sequences[ci].data();
    const int n = static_cast<int>(sequences[ci].size());
    for (int strand = 1; strand >= -1; strand -= 2)
      for (int frame = 0; frame < 3; ++frame) {
        int b_start = -1;
        for (int i = frame; i + 3 <= n; i += 3) {
          const char c0 = detail::base_at(p, n, strand, i);
          const char c1 = detail::base_at(p, n, strand, i + 1);
          const char c2 = detail::base_at(p, n, strand, i + 2);
          const int st = detail::t11_stop(c0, c1, c2, tag_sense);
          if (st == 0 || st == 1) {
            if (b_start >= 0 && (i - b_start) / 3 >= long_threshold) {
              const int fwd_start = strand > 0 ? b_start : n - (i + 3);
              if ((detail::readthrough_hash(static_cast<std::int64_t>(ci),
                                            fwd_start, strand) &
                   mask) == 0) {
                OrfSpan sp;
                sp.seq_idx = static_cast<int>(ci);
                sp.start = fwd_start;
                sp.stop = fwd_start + (i + 3 - b_start);
                sp.strand = static_cast<int8_t>(strand);
                out.push_back(sp);
              }
            }
            b_start = -1;
          } else if (b_start < 0 && detail::common_start(c0, c1, c2)) {
            b_start = i;
          }
        }
      }
  }
  return out;
}

namespace {

// One contig's 6 frames (both strands) into t11/t425 via the shared core.
inline void scan_one(const std::string &seq, int long_threshold,
                     StopSetStats &t11, StopSetStats &t425) {
  const char *p = seq.data();
  const int n = static_cast<int>(seq.size());
  for (int strand = 1; strand >= -1; strand -= 2)
    for (int frame = 0; frame < 3; ++frame)
      detail::scan_frame(p, n, strand, frame, long_threshold, t11, t425);
}

void scan_all_serial(const std::vector<std::string> &seqs, int long_threshold,
                     StopSetStats &t11, StopSetStats &t425) {
  for (const auto &s : seqs)
    scan_one(s, long_threshold, t11, t425);
}

// classify_scan_gpu callback: stride for the read-through span collector
// when readthrough_gate fires for these stats, else 0 (no collection).
std::int64_t readthrough_gate_stride(const StopSetStats &t11,
                                     const StopSetStats &t425,
                                     int long_threshold) {
  const ClassifierResult r = decide(t11, t425, 0, long_threshold);
  return readthrough_gate(r) ? readthrough_stride(t425.n_long) : 0;
}

} // namespace

void gather_contigs(const std::vector<std::string> &sequences,
                    const std::vector<long long> &offsets, long long lo,
                    long long hi, char *dst) {
  constexpr long long kBlock = 1LL << 20;
  const long long nblk = (hi - lo + kBlock - 1) / kBlock;
#ifdef DGF_WITH_OPENMP
  // at most 8 copy threads, within the calling thread's (pipeline's) budget
  const int nthr = std::max(1, std::min(8, omp_get_max_threads()));
#pragma omp parallel for schedule(static) num_threads(nthr)
#endif
  for (long long b = 0; b < nblk; ++b) {
    const long long blo = lo + b * kBlock, bhi = std::min(hi, blo + kBlock);
    // last contig starting at or before blo
    std::size_t c = static_cast<std::size_t>(
        std::upper_bound(offsets.begin(), offsets.end(), blo) -
        offsets.begin() - 1);
    for (long long pos = blo; pos < bhi; ++c) {
      const long long cend = std::min(bhi, offsets[c + 1]);
      if (cend > pos)
        std::memcpy(dst + pos, sequences[c].data() + (pos - offsets[c]),
                    static_cast<std::size_t>(cend - pos));
      pos = std::max(pos, cend);
    }
  }
}

namespace {

// The spans whose sampling hash is a multiple of `stride` (a power of two).
std::vector<OrfSpan> hash_sample(const std::vector<OrfSpan> &spans,
                                 std::int64_t stride) {
  const std::uint64_t mask = static_cast<std::uint64_t>(stride - 1);
  std::vector<OrfSpan> kept;
  for (const auto &sp : spans)
    if ((readthrough_orf_hash(sp.seq_idx, sp.start, sp.strand) & mask) == 0)
      kept.push_back(sp);
  return kept;
}

// classify_scan_gpu callback: every long set-B ORF, whatever the decision.
std::int64_t every_span(const StopSetStats &, const StopSetStats &, int) {
  return 1;
}

// classify_scan; with `all_spans` it also returns every long set-B ORF span
// (the read-through input of classify_contigs) from the same scan, and in
// `tag_spans` the long ORFs of the stops TAA / TGA (table 15).
ClassifierResult scan_and_decide(const std::vector<std::string> &sequences,
                                 ClassifyBackend backend, int long_threshold,
                                 const ClassifyStaging *staging,
                                 std::vector<OrfSpan> *all_spans,
                                 std::vector<OrfSpan> *tag_spans) {
  // The GPU scan folds lower case on the device and the read-through test
  // input is upper-cased per ORF (oriented_orf_seqs), so an upper-cased copy
  // (the scan compares raw chars; mirrors upper_copy in the span path) is only
  // made for the CPU scan / CPU span collector.
  std::vector<std::string> upper_store;
  bool have_upper = false;
  auto upper = [&]() -> const std::vector<std::string> & {
    if (!have_upper) {
      upper_store = sequences;
      for (auto &s : upper_store)
        for (auto &ch : s)
          if (ch >= 'a' && ch <= 'z')
            ch = static_cast<char>(ch - 32);
      have_upper = true;
    }
    return upper_store;
  };

  StopSetStats t11{};
  StopSetStats t425{};
  std::vector<OrfSpan> spans;
  bool spans_ok = false;
  bool done = false, tag_ok = false;
  if (backend == ClassifyBackend::GPU)
    done = classify_scan_gpu(sequences, long_threshold, t11, t425,
                             all_spans ? &every_span : &readthrough_gate_stride,
                             &spans, &spans_ok, staging, tag_spans,
                             &tag_ok); // false => no device, CPU fallback
  if (!done)
    scan_all_serial(upper(), long_threshold, t11, t425);

  std::int64_t nt_scanned = 0;
  for (const auto &s : sequences)
    nt_scanned += 2 * static_cast<std::int64_t>(s.size());
  ClassifierResult r = decide(t11, t425, nt_scanned, long_threshold);
  if (all_spans) {
    if (!(done && spans_ok))
      spans = collect_long_set_b_orfs_cpu(upper(), long_threshold, 1);
    if (!(done && tag_ok))
      *tag_spans = collect_long_set_b_orfs_cpu(upper(), long_threshold, 1,
                                               /*tag_sense=*/true);
    if (readthrough_gate(r))
      apply_readthrough(
          r,
          oriented_orf_seqs(
              sequences, hash_sample(spans, readthrough_stride(t425.n_long))));
    *all_spans = std::move(spans);
  } else if (readthrough_gate(r)) {
    // Long set-B ORFs: from the GPU scan kernel when it ran, else (CPU
    // backend / no device / span buffer unavailable) the serial collector.
    if (!(done && spans_ok))
      spans = collect_long_set_b_orfs_cpu(upper(), long_threshold,
                                          readthrough_stride(t425.n_long));
    apply_readthrough(r, oriented_orf_seqs(sequences, spans));
  }
  return r;
}

// G + C at most half of the contig's bases (any other byte counts as not GC).
bool low_gc(const std::string &seq) {
  std::int64_t gc = 0;
  for (const char ch : seq) {
    const char c = static_cast<char>(ch & 0xDF);
    gc += (c == 'G') | (c == 'C');
  }
  return 2 * gc <= static_cast<std::int64_t>(seq.size());
}

} // namespace

ClassifierResult classify_scan(const std::vector<std::string> &sequences,
                               ClassifyBackend backend, int long_threshold,
                               const ClassifyStaging *staging) {
  return scan_and_decide(sequences, backend, long_threshold, staging, nullptr,
                         nullptr);
}

int contig_table(int file_table, bool low_gc, const ReadthroughEvidence &tga,
                 const ReadthroughEvidence &tag) {
  const auto enough = [](const ReadthroughEvidence &e) {
    return e.long_codons >= kContigMinLongCodons;
  };
  const bool tga_sense = enough(tga) && tga.llr >= kContigMinLlr;
  // the stronger of the two tests decides, whatever the file's table
  if (low_gc && enough(tag) && tag.llr >= kContigMinLlr &&
      (!tga_sense || tag.llr > tga.llr))
    return 15;
  if (file_table != 11)
    return enough(tga) && tga.llr <= -kContigMinLlr ? 11 : file_table;
  return low_gc && tga_sense ? 4 : 11;
}

bool two_table_switch(double sum_11, double sum_4) {
  const double gain = sum_4 - sum_11;
  return gain >= kTwoTableMinBases &&
         gain >= kTwoTableMinGain * std::max(sum_11, kTwoTableMinSum);
}

TableChoice table_choice(int file_table, std::vector<std::uint8_t> tables) {
  if (tables.empty())
    return {file_table, {}};
  if (std::all_of(tables.begin(), tables.end(),
                  [&](std::uint8_t t) { return t == tables[0]; }))
    return {tables[0], {}};
  return {file_table, std::move(tables)};
}

namespace {

// Spans grouped by contig, with each contig's codons in them.
struct ContigSpans {
  std::vector<OrfSpan> spans;
  std::vector<std::size_t> first; // contig i: spans[first[i] .. first[i + 1])
  std::vector<std::int64_t> codons;

  ContigSpans(const std::vector<OrfSpan> &all, std::size_t n)
      : spans(all.size()), first(n + 1, 0), codons(n, 0) {
    for (const auto &sp : all) {
      ++first[sp.seq_idx + 1];
      codons[sp.seq_idx] += (sp.stop - sp.start) / 3 - 1; // without the stop
    }
    for (std::size_t i = 0; i < n; ++i)
      first[i + 1] += first[i];
    std::vector<std::size_t> at(first.begin(), first.end() - 1);
    for (const auto &sp : all)
      spans[at[sp.seq_idx]++] = sp;
  }

  // The read-through test over contig i alone.
  ReadthroughEvidence evidence(const std::vector<std::string> &sequences,
                               std::size_t i, bool tag_sense) const {
    std::vector<OrfSpan> own(spans.begin() + first[i],
                             spans.begin() + first[i + 1]);
    // sampled as if the contig were a file of its own (contig index 0)
    const std::int64_t stride =
        readthrough_stride(static_cast<std::int64_t>(own.size()));
    if (stride > 1) {
      for (auto &sp : own)
        sp.seq_idx = 0;
      own = hash_sample(own, stride);
      for (auto &sp : own)
        sp.seq_idx = static_cast<int>(i);
    }
    const auto nk = readthrough_test(oriented_orf_seqs(sequences, own),
                                     kReadthroughWindowCodons, tag_sense);
    return {codons[i], readthrough_llr(nk.first, nk.second)};
  }
};

} // namespace

TableChoice classify_contigs(const std::vector<std::string> &sequences,
                             ClassifyBackend backend, int long_threshold,
                             const ClassifyStaging *staging,
                             std::vector<std::size_t> *unclear) {
  std::vector<OrfSpan> tga_spans, tag_spans;
  const ClassifierResult file = scan_and_decide(
      sequences, backend, long_threshold, staging, &tga_spans, &tag_spans);
  const int file_table = file.best_table;
  const bool from_11 = file_table == 11;
  // two-table scoring goes from table 11 to a recoded one only
  const bool screen = unclear && from_11;

  const std::size_t n = sequences.size();
  const ContigSpans tga(tga_spans, n), tag(tag_spans, n);
  std::vector<std::size_t> tested;
  for (std::size_t i = 0; i < n; ++i)
    if (tga.codons[i] >= (screen ? 1 : kContigMinLongCodons) ||
        tag.codons[i] >= kContigMinLongCodons)
      tested.push_back(i);

  std::vector<std::uint8_t> tables(n, static_cast<std::uint8_t>(file_table));
  std::vector<std::uint8_t> leans(screen ? n : 0, 0);
  const long n_tested = static_cast<long>(tested.size());
  // Many contigs: one per thread. A few: the test's own threads.
#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(dynamic, 4)                                  \
    num_threads(omp_budget()) if (n_tested >= 8)
#endif
  for (long k = 0; k < n_tested; ++k) {
    const std::size_t i = tested[k];
    const bool gc_ok = low_gc(sequences[i]);
    if (from_11 && !gc_ok)
      continue; // stays 11 whatever the test says
    ReadthroughEvidence on_tga, on_tag;
    if (tga.codons[i] > 0)
      on_tga = tga.evidence(sequences, i, false);
    if (gc_ok && tag.codons[i] >= kContigMinLongCodons)
      on_tag = tag.evidence(sequences, i, true);
    tables[i] = static_cast<std::uint8_t>(
        contig_table(file_table, gc_ok, on_tga, on_tag));
    if (screen)
      leans[i] =
          tables[i] == 11 && tga.codons[i] > 0 && on_tga.llr >= kTwoTableMinLlr;
  }
  if (unclear) {
    unclear->clear();
    for (std::size_t i = 0; i < leans.size(); ++i)
      if (leans[i])
        unclear->push_back(i);
  }
  return table_choice(file_table, std::move(tables));
}

ClassifierResult classify_fasta(const std::string &path, int long_threshold,
                                ClassifyBackend backend) {
  FastaReader reader(path);
  std::vector<std::string> sequences;
  reader.for_each([&](const FastaReader::Sequence &rec) {
    sequences.push_back(rec.clean_sequence());
  });
  return classify_scan(sequences, backend, long_threshold);
}

} // namespace dgf
