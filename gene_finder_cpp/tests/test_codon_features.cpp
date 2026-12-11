// Unit tests for dgf::codon_gc_features.
//
// Hand-computed cases (Python parity: test_cpp_python_comparison.py) for the
// port of gene_finder.preprocess.codon_features.orf_features: per-codon-phase
// GC fractions [GC1, GC2, GC3] + log(length), phased to the ORF reading frame,
// with the reverse strand read directly off the forward sequence (GC is
// complement-invariant).

#include "dgf/sequence_encoder.hpp"

#include <cmath>
#include <gtest/gtest.h>

using dgf::codon_gc_features;
using dgf::kNumCodonFeatures;

namespace {

constexpr float kTol = 1e-5f;

// Reference ORF: "ATGAAACCCGGGTAA" (len 15), start=0, stop=15.
//   phase0 bases A A C G T  -> GC 2/5 = 0.4   (forward GC1)
//   phase1 bases T A C G A  -> GC 2/5 = 0.4   (forward GC2)
//   phase2 bases G A C G A  -> GC 3/5 = 0.6   (forward GC3)
const std::string kSeq = "ATGAAACCCGGGTAA";

} // namespace

TEST(CodonFeatures, ForwardStrandMatchesReference) {
  float fv[kNumCodonFeatures] = {0};
  codon_gc_features(kSeq, /*orf_start=*/0, /*orf_stop=*/15, /*strand=*/1, fv);

  EXPECT_NEAR(fv[0], 0.4f, kTol);
  EXPECT_NEAR(fv[1], 0.4f, kTol);
  EXPECT_NEAR(fv[2], 0.6f, kTol);
  EXPECT_NEAR(fv[3], std::log(15.0f), kTol);
}

TEST(CodonFeatures, ReverseStrandPhaseIsMirrored) {
  // Reverse strand phase j = (stop - 1 - i) % 3, so the phase-0/2 groups swap
  // relative to the forward read: expected [0.6, 0.4, 0.4].
  float fv[kNumCodonFeatures] = {0};
  codon_gc_features(kSeq, /*orf_start=*/0, /*orf_stop=*/15, /*strand=*/-1, fv);

  EXPECT_NEAR(fv[0], 0.6f, kTol);
  EXPECT_NEAR(fv[1], 0.4f, kTol);
  EXPECT_NEAR(fv[2], 0.4f, kTol);
  EXPECT_NEAR(fv[3], std::log(15.0f), kTol);
}

TEST(CodonFeatures, LengthFeatureUsesUnclampedSpan) {
  // log(stop - start) even when the codon body is short.
  float fv[kNumCodonFeatures] = {0};
  codon_gc_features("ACGACG", 0, 6, 1, fv);
  EXPECT_NEAR(fv[3], std::log(6.0f), kTol);
}

TEST(CodonFeatures, GcIsCaseInsensitive) {
  // Lowercase C/G must count as GC; A/T/N must not.
  float fv[kNumCodonFeatures] = {0};
  // 3 bases, one per phase: c (GC), a (not), n (not).
  codon_gc_features("can", 0, 3, 1, fv);
  EXPECT_NEAR(fv[0], 1.0f, kTol); // phase0 = 'c'
  EXPECT_NEAR(fv[1], 0.0f, kTol); // phase1 = 'a'
  EXPECT_NEAR(fv[2], 0.0f, kTol); // phase2 = 'n'
}
