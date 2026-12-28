#ifndef DGF_CODON_SCAN_CORE_HPP
#define DGF_CODON_SCAN_CORE_HPP

// Shared, backend-agnostic core of the genetic-code classifier's 6-frame scan.
// A single per-frame two-state-machine walk (stop set A = {TAA,TAG,TGA}, stop
// set B = {TAA,TAG}) - a line-for-line port of
// gene_finder.codon_table.classifier._scan_strand. Compiled by both the CPU
// backend (.cpp, serial) and the GPU backend (.cu), so the two run identical
// logic and produce identical stats.

#include <cstdint>

#include "dgf/codon_classifier.hpp" // StopSetStats

#if defined(__CUDACC__)
#define DGF_HD __host__ __device__
#else
#define DGF_HD
#endif

namespace dgf {
namespace detail {

// Count one ORF of L codons ending at stop `term` (0 TAA / 1 TAG / 2 TGA; -1:
// not counted) with `tga` in-frame TGAs: every ORF adds to n_orfs, sum and
// max; a long one (L >= long_threshold) also to n_long, long_total, its
// terminal stop and the in-frame TGA count.
DGF_HD inline void add_orf_stats(StopSetStats &s, std::int64_t L,
                                 int long_threshold, int term,
                                 std::int64_t tga = 0) {
  ++s.n_orfs;
  s.sum_codons += L;
  if (L > s.max_codons)
    s.max_codons = L;
  if (L >= long_threshold) {
    ++s.n_long;
    s.long_total_codons += L;
    if (term >= 0)
      ++s.terminal_stop_counts[term];
    s.in_frame_tga_count_in_long += tga;
  }
}

DGF_HD inline char complement(char b) {
  switch (b) {
  case 'A':
    return 'T';
  case 'T':
    return 'A';
  case 'C':
    return 'G';
  case 'G':
    return 'C';
  default:
    return 'N';
  }
}

// Base at logical position p on the requested strand, read from the forward
// (uppercased) buffer. strand<0 reads the reverse complement without
// materializing it (revcomp[p] == complement(fwd[n-1-p])).
DGF_HD inline char base_at(const char *s, int n, int strand, int p) {
  return strand > 0 ? s[p] : complement(s[n - 1 - p]);
}

// -1 if not a T11 stop, else 0=TAA, 1=TAG, 2=TGA. With `tag_sense` TAG and TGA
// trade places: stop set B is then {TAA, TGA} (table 15), and the scan counts
// and spans what TAG = sense reads through.
DGF_HD inline int t11_stop(char a, char b, char c, bool tag_sense = false) {
  if (a != 'T')
    return -1;
  if (b == 'A')
    return (c == 'A') ? 0 : (c == 'G') ? (tag_sense ? 2 : 1) : -1;
  return (b == 'G' && c == 'A') ? (tag_sense ? 1 : 2) : -1;
}

// ATG, GTG, TTG.
DGF_HD inline bool common_start(char a, char b, char c) {
  return c == 'G' && b == 'T' && (a == 'A' || a == 'G' || a == 'T');
}

// Sampling hash of a long set-B ORF for the TGA read-through test (Python
// classifier._orf_hash): splitmix64 of (contig << 40) ^ (fwd_start << 1) ^
// (strand < 0). Depends only on the ORF, never on scan order, so every backend
// samples the same ORFs.
DGF_HD inline std::uint64_t
readthrough_hash(std::int64_t contig, std::int64_t fwd_start, int strand) {
  std::uint64_t x = (static_cast<std::uint64_t>(contig) << 40) ^
                    (static_cast<std::uint64_t>(fwd_start) << 1) ^
                    static_cast<std::uint64_t>(strand < 0 ? 1 : 0);
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

// Scan one frame of one (sequence, strand), accumulating into local t11/t425
// stats. Exact port of _scan_strand's per-frame body (two independent state
// machines). No allocation, no atomics - one caller owns each (seq, strand,
// frame). The CPU scan calls it per frame; the GPU kernel runs the same state
// machines per chunk (codon_classifier_gpu.cu).
DGF_HD inline void scan_frame(const char *s, int n, int strand, int frame,
                              int long_threshold, StopSetStats &t11,
                              StopSetStats &t425) {
  int a_start = -1, b_start = -1;
  std::int64_t b_tga = 0;
  for (int i = frame; i + 3 <= n; i += 3) {
    const char c0 = base_at(s, n, strand, i);
    const char c1 = base_at(s, n, strand, i + 1);
    const char c2 = base_at(s, n, strand, i + 2);
    const int st = t11_stop(c0, c1, c2); // -1 / 0 / 1 / 2

    // Stop set A (TGA is a stop): close the open t11 ORF on any TAA/TAG/TGA.
    if (st >= 0) {
      if (a_start >= 0)
        add_orf_stats(t11, (i - a_start) / 3, long_threshold, st);
      a_start = -1;
    } else if (a_start < 0 && common_start(c0, c1, c2)) {
      a_start = i;
    }

    // Stop set B (TGA is sense): close the open t425 ORF only on TAA/TAG; count
    // in-frame TGAs meanwhile.
    if (st == 0 || st == 1) {
      if (b_start >= 0)
        add_orf_stats(t425, (i - b_start) / 3, long_threshold, st, b_tga);
      b_start = -1;
      b_tga = 0;
    } else if (b_start < 0) {
      if (common_start(c0, c1, c2)) {
        b_start = i;
        b_tga = 0;
      }
    } else if (st == 2) { // internal TGA inside an open set-B ORF
      ++b_tga;
    }
  }
}

// ---- Chunked scan carry (GPU backend) -------------------------------------
// The GPU backend scans each frame in chunks of codons. The state a chunk
// starts from -- the open set-A ORF start, the open set-B start and the
// in-frame TGAs since it (-1: none open) -- is what scan_frame's state
// machines hold at that codon. A run of codons acts on that state as a
// transfer function, summarized by ScanSummary; summaries compose
// associatively, so every chunk's carry-in is a segmented prefix scan over the
// chunk summaries (linear), not a walk back to the previous stop (quadratic
// over long stop-free stretches).
struct ScanSummary {
  // Run entered with nothing open: the set-A / set-B starts still open at its
  // end (-1: none) and the TGAs after that set-B start. With has_a / has_b
  // clear (no stop of that set in the run) a / b is the run's first start.
  std::int32_t a = -1;
  std::int32_t b = -1;
  std::int32_t b_tga = 0;
  std::int32_t n_tga = 0; // TGAs in the run
  std::uint8_t has_a = 0; // the run holds a set-A stop (TAA / TAG / TGA)
  std::uint8_t has_b = 0; // the run holds a set-B stop (TAA / TAG)
  std::uint8_t head = 0;  // first chunk of a (contig, strand, frame)
};

// Advance summary r over codon i (stop type st as t11_stop, is_start as
// common_start): scan_frame's state machines from the empty state.
DGF_HD inline void summary_step(ScanSummary &r, int i, int st, bool is_start) {
  if (st >= 0) {
    r.has_a = 1;
    r.a = -1;
  } else if (r.a < 0 && is_start) {
    r.a = i;
  }
  if (st == 0 || st == 1) {
    r.has_b = 1;
    r.b = -1;
    r.b_tga = 0;
  } else if (r.b < 0) {
    if (is_start) {
      r.b = i;
      r.b_tga = 0;
    }
  } else if (st == 2) {
    ++r.b_tga;
  }
  if (st == 2)
    ++r.n_tga;
}

// Summary of codons i = i0, i0 + 3, ... < i_end.
DGF_HD inline ScanSummary summarize_run(const char *s, int n, int strand,
                                        int i0, int i_end) {
  ScanSummary r;
  for (int i = i0; i < i_end; i += 3) {
    const char c0 = base_at(s, n, strand, i);
    const char c1 = base_at(s, n, strand, i + 1);
    const char c2 = base_at(s, n, strand, i + 2);
    summary_step(r, i, t11_stop(c0, c1, c2), common_start(c0, c1, c2));
  }
  return r;
}

// Summary of run x followed by run y.
DGF_HD inline ScanSummary summary_compose(const ScanSummary &x,
                                          const ScanSummary &y) {
  ScanSummary r;
  r.has_a = x.has_a | y.has_a;
  r.a = y.has_a ? y.a : (x.a >= 0 ? x.a : y.a);
  r.has_b = x.has_b | y.has_b;
  if (y.has_b || x.b < 0) {
    r.b = y.b;
    r.b_tga = y.b_tga;
  } else {
    r.b = x.b;
    r.b_tga = x.b_tga + y.n_tga;
  }
  r.n_tga = x.n_tga + y.n_tga;
  r.head = x.head;
  return r;
}

// Segmented composition (restarts at every head chunk): the scan operator.
struct SegmentedCompose {
  DGF_HD ScanSummary operator()(const ScanSummary &x,
                                const ScanSummary &y) const {
    if (y.head)
      return y;
    ScanSummary r = summary_compose(x, y);
    r.head = x.head;
    return r;
  }
};

} // namespace detail
} // namespace dgf

#endif // DGF_CODON_SCAN_CORE_HPP
