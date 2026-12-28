// The one 2-bit codon definition (host and device): bases A=0 C=1 G=2 T=3,
// codon index = b0 << 4 | b1 << 2 | b2 (0..63). Used by the ORF finder, the
// GPU 3'-open enumeration, the partial-gene codon sets and the codon-table
// classifier's read-through test; plus the base complement of the context
// windows (U as T, like Python's bioenc). The classifier's scan core keeps its
// own character complement (codon_scan_core.hpp: only ACGT, U -> N), which
// its statistics are defined with.
#ifndef DGF_SRC_CODON_INDEX_CUH
#define DGF_SRC_CODON_INDEX_CUH

#include <array>
#include <cstdint>

#ifndef DGF_HD
#if defined(__CUDACC__)
#define DGF_HD __host__ __device__
#else
#define DGF_HD
#endif
#endif

namespace dgf {
namespace detail {

DGF_HD constexpr int codon_idx(int b0, int b1, int b2) {
  return b0 << 4 | b1 << 2 | b2;
}
// Index of the reverse complement of codon c.
DGF_HD constexpr int rc_codon_idx(int c) {
  return codon_idx(3 - (c & 3), 3 - ((c >> 2) & 3), 3 - (c >> 4));
}

constexpr int kATG = codon_idx(0, 3, 2); // 14
constexpr int kGTG = codon_idx(2, 3, 2); // 46
constexpr int kTTG = codon_idx(3, 3, 2); // 62
constexpr int kTAA = codon_idx(3, 0, 0); // 48
constexpr int kTAG = codon_idx(3, 0, 2); // 50
constexpr int kTGA = codon_idx(3, 2, 0); // 56

// Base at position pos (>= 0) of a 2-bit packed array (4 bases per byte, the
// first in the high bits).
DGF_HD inline int base2(const uint8_t *s2b, int64_t pos) {
  return (s2b[pos >> 2] >> ((3 - (pos & 3)) * 2)) & 3;
}
// Codon at pos..pos+2 of a packed array, and the reverse-complement codon read
// from the reverse strand over the same three bases.
DGF_HD inline int codon_at(const uint8_t *s2b, int64_t pos) {
  return codon_idx(base2(s2b, pos), base2(s2b, pos + 1), base2(s2b, pos + 2));
}
DGF_HD inline int rc_codon_at(const uint8_t *s2b, int64_t pos) {
  return codon_idx(3 - base2(s2b, pos + 2), 3 - base2(s2b, pos + 1),
                   3 - base2(s2b, pos));
}

// The start / stop codons of an NCBI table as 64-bit masks (bit = codon
// index): starts ATG / GTG / TTG; stops TAA, TAG (sense in table 15) and TGA
// (sense in tables 4 and 25).
struct CodonMasks {
  uint64_t start = 0, stop = 0;
};
constexpr CodonMasks codon_masks(int table) {
  CodonMasks m;
  m.start = 1ull << kATG | 1ull << kGTG | 1ull << kTTG;
  m.stop = 1ull << kTAA;
  if (table != 15)
    m.stop |= 1ull << kTAG;
  if (table != 4 && table != 25)
    m.stop |= 1ull << kTGA;
  return m;
}

// Complement of a base byte (either case; U as T), 'N' for every other byte.
inline char complement_base(char c) {
  static constexpr std::array<char, 256> kTable = [] {
    std::array<char, 256> t{};
    for (auto &x : t)
      x = 'N';
    t['A'] = 'T';
    t['a'] = 'T';
    t['C'] = 'G';
    t['c'] = 'G';
    t['G'] = 'C';
    t['g'] = 'C';
    t['T'] = 'A';
    t['t'] = 'A';
    t['U'] = 'A';
    t['u'] = 'A';
    return t;
  }();
  return kTable[static_cast<unsigned char>(c)];
}

} // namespace detail
} // namespace dgf

#endif // DGF_SRC_CODON_INDEX_CUH
