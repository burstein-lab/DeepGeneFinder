#ifndef DGF_LOGITS_TO_SCORES_HPP
#define DGF_LOGITS_TO_SCORES_HPP

#include <cuda_runtime.h>

namespace dgf {

/**
 * Convert logits to probability scores (src/logits_to_scores.cu).
 *
 * @param logits Raw logits [batch_size, 2]
 * @param scores Output probabilities [batch_size] (probability of class 1)
 * @param batch_size Number of samples
 * @param stream CUDA stream
 */
void logits_to_scores(const float *logits, float *scores, int batch_size,
                      cudaStream_t stream = nullptr);

} // namespace dgf

#endif // DGF_LOGITS_TO_SCORES_HPP
