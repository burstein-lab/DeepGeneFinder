#include "logits_to_scores.hpp"

#include <cuda_runtime.h>

#include "dgf/cuda_utils.hpp"

namespace dgf {

namespace {
// softmax over [l0, l1] -> P(class 1), one thread per sample
__global__ void softmax_score_kernel(const float *__restrict__ logits,
                                     float *__restrict__ scores,
                                     int batch_size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= batch_size)
    return;

  // Get logits for this sample
  float l0 = logits[idx * 2];
  float l1 = logits[idx * 2 + 1];

  // Softmax with numerical stability
  float max_l = fmaxf(l0, l1);
  float exp0 = expf(l0 - max_l);
  float exp1 = expf(l1 - max_l);
  float sum = exp0 + exp1;

  // Score = probability of class 1 (gene)
  scores[idx] = exp1 / sum;
}
} // namespace

void logits_to_scores(const float *logits, float *scores, int batch_size,
                      cudaStream_t stream) {
  softmax_score_kernel<<<grid_blocks(batch_size), kTpb, 0, stream>>>(
      logits, scores, batch_size);
  CHECK_CUDA_KERNEL();
}

} // namespace dgf
