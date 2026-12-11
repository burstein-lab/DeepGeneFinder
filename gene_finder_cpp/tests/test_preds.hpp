// GenePrediction literals for the tests.
#ifndef DGF_TESTS_TEST_PREDS_HPP
#define DGF_TESTS_TEST_PREDS_HPP

#include <cstdint>

#include "dgf/types.hpp"

namespace dgf_test {

// A complete call [start, stop) on contig seq_id (the other fields default).
inline dgf::GenePrediction make_pred(int32_t start, int32_t stop, int8_t strand,
                                     float score = 0.9f, int32_t seq_id = 0,
                                     int8_t frame = 1) {
  dgf::GenePrediction p;
  p.sequence_id = seq_id;
  p.start = start;
  p.stop = stop;
  p.strand = strand;
  p.frame = frame;
  p.score = score;
  return p;
}

} // namespace dgf_test

#endif // DGF_TESTS_TEST_PREDS_HPP
