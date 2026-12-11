#ifndef DGF_TYPES_HPP
#define DGF_TYPES_HPP

#include <cassert>
#include <cstdint>
#include <string>
#include <vector>

namespace dgf {

/**
 * Represents a single gene prediction with genomic coordinates and score.
 */
struct GenePrediction {
  int32_t sequence_id = 0; // Index into the input sequence list
  int32_t start = 0;       // 0-based start position (inclusive)
  int32_t stop = 0;   // 0-based stop position (exclusive, includes stop codon)
  int8_t strand = 0;  // +1 for forward, -1 for reverse
  int8_t frame = 0;   // Reading frame: 0, 1, or 2
  float score = 0.0f; // Prediction confidence [0, 1]
  // 1 when the GBM re-ranker re-scored this call (its contig was re-ranked);
  // post-processing then gates it with the GBM-tuned length thresholds.
  uint8_t reranked = 0;
  // partial-gene calls (--partial-genes), biological orientation: bit 0 =
  // the 5' end is open (the call starts at the frame-aligned contig edge, no
  // start codon), bit 1 = the 3' end is open (it runs to the frame-aligned
  // contig edge, no stop codon). 0 = complete call. See PartialKind.
  uint8_t partial = 0;
  // Internal pipeline -> partial-gene hand-off only (never written): 1 marks a
  // 3'-open candidate row (best start per (strand, frame-aligned 3' edge), raw
  // score), not a call. Standard post-processing drops such rows.
  uint8_t open3_row = 0;
  // Network score before the GBM re-ranker overwrote `score` (== score on
  // contigs the re-ranker skipped). Partial-gene features always use this raw
  // score.
  float raw_score = 0.0f;

  // Length of the ORF in nucleotides
  int32_t length() const {
    assert(stop >= start && "Invalid ORF: stop < start");
    return stop - start;
  }

  // Length in amino acids (excluding stop codon)
  int32_t aa_length() const {
    int32_t len = length();
    assert(len >= 3 && "ORF too short for amino acid calculation");
    return (len - 3) / 3;
  }
};

/// GenePrediction::partial values (partial-gene calls).
enum PartialKind : uint8_t {
  kComplete = 0, // start codon .. stop codon
  kOpen5 = 1,    // contig edge .. stop codon (5'-partial, "p5")
  kOpen3 = 2,    // start codon .. contig edge (3'-partial, "p3")
  kOpenBoth = 3, // edge .. edge, no stop in frame ("p53")
};

/// Prodigal-style `partial=XY` code of a call in FORWARD coordinates: X = the
/// left (low-coordinate) end is open, Y = the right end is open. On the +
/// strand the 5' end is the left end, on the - strand the right end.
inline const char *partial_code(uint8_t partial, int8_t strand) {
  const bool open5 = (partial & kOpen5) != 0, open3 = (partial & kOpen3) != 0;
  const bool left = strand == 1 ? open5 : open3;
  const bool right = strand == 1 ? open3 : open5;
  return left ? (right ? "11" : "10") : (right ? "01" : "00");
}

/**
 * Container for ORF finder results (host vectors, struct-of-arrays).
 */
struct ORFBatch {
  std::vector<int32_t> starts;
  std::vector<int32_t> stops;
  std::vector<int32_t> seq_ids;
  std::vector<int8_t> strands;
  std::vector<int8_t> frames;

  size_t size() const { return starts.size(); }

  void clear() {
    starts.clear();
    stops.clear();
    seq_ids.clear();
    strands.clear();
    frames.clear();
  }

  void reserve(size_t n) {
    starts.reserve(n);
    stops.reserve(n);
    seq_ids.reserve(n);
    strands.reserve(n);
    frames.reserve(n);
  }
};

// Strand constants
constexpr int8_t FORWARD_STRAND = 1;
constexpr int8_t REVERSE_STRAND = -1;

} // namespace dgf

#endif // DGF_TYPES_HPP
