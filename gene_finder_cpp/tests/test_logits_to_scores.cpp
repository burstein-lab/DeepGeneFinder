// logits_to_scores: the class-1 softmax probability of [n, 2] logits (the
// single-pass fusion engine's output). GPU cases; skipped without a device.
#include <cmath>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <vector>

#include "logits_to_scores.hpp"
#include "test_gpu.hpp"

using namespace dgf;

using LogitsTest = dgf_test::GpuTest;

// Test logits to scores conversion
TEST_F(LogitsTest, LogitsToScores) {
  const int batch_size = 4;

  // Allocate device memory
  float *d_logits;
  float *d_scores;
  CHECK_CUDA_TEST(cudaMalloc(&d_logits, batch_size * 2 * sizeof(float)));
  CHECK_CUDA_TEST(cudaMalloc(&d_scores, batch_size * sizeof(float)));

  // Host logits
  std::vector<float> h_logits = {
      0.0f,   0.0f,   // 50/50
      -10.0f, 10.0f,  // Strong positive
      10.0f,  -10.0f, // Strong negative
      1.0f,   2.0f,   // Slight positive
  };

  CHECK_CUDA_TEST(cudaMemcpy(d_logits, h_logits.data(),
                             h_logits.size() * sizeof(float),
                             cudaMemcpyHostToDevice));

  // Convert
  logits_to_scores(d_logits, d_scores, batch_size, nullptr);

  // Get results
  std::vector<float> h_scores(batch_size);
  CHECK_CUDA_TEST(cudaMemcpy(h_scores.data(), d_scores,
                             batch_size * sizeof(float),
                             cudaMemcpyDeviceToHost));

  // Verify
  EXPECT_NEAR(h_scores[0], 0.5f, 0.01f);  // 50/50
  EXPECT_NEAR(h_scores[1], 1.0f, 0.001f); // Strong positive
  EXPECT_NEAR(h_scores[2], 0.0f, 0.001f); // Strong negative
  EXPECT_GT(h_scores[3], 0.5f);           // Slight positive

  cudaFree(d_logits);
  cudaFree(d_scores);
}

// Test softmax numerical stability
TEST_F(LogitsTest, SoftmaxStability) {
  const int batch_size = 2;

  float *d_logits;
  float *d_scores;
  CHECK_CUDA_TEST(cudaMalloc(&d_logits, batch_size * 2 * sizeof(float)));
  CHECK_CUDA_TEST(cudaMalloc(&d_scores, batch_size * sizeof(float)));

  // Large logits that could cause overflow without numerical stability
  std::vector<float> h_logits = {
      1000.0f, 1000.0f, // Should still be 0.5
      -1000.0f, 0.0f,   // Should be ~1.0
  };

  CHECK_CUDA_TEST(cudaMemcpy(d_logits, h_logits.data(),
                             h_logits.size() * sizeof(float),
                             cudaMemcpyHostToDevice));

  logits_to_scores(d_logits, d_scores, batch_size, nullptr);

  std::vector<float> h_scores(batch_size);
  CHECK_CUDA_TEST(cudaMemcpy(h_scores.data(), d_scores,
                             batch_size * sizeof(float),
                             cudaMemcpyDeviceToHost));

  // Should not be NaN or Inf
  EXPECT_FALSE(std::isnan(h_scores[0]));
  EXPECT_FALSE(std::isinf(h_scores[0]));
  EXPECT_FALSE(std::isnan(h_scores[1]));
  EXPECT_FALSE(std::isinf(h_scores[1]));

  // Check values
  EXPECT_NEAR(h_scores[0], 0.5f, 0.01f);
  EXPECT_NEAR(h_scores[1], 1.0f, 0.001f);

  cudaFree(d_logits);
  cudaFree(d_scores);
}
