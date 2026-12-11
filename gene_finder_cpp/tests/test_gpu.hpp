// GPU availability for the tests: cases that need a CUDA device skip (ctest
// reports "skipped") instead of failing on a machine or run without one
// (e.g. CUDA_VISIBLE_DEVICES=).
#ifndef DGF_TESTS_TEST_GPU_HPP
#define DGF_TESTS_TEST_GPU_HPP

#include <cuda_runtime.h>
#include <gtest/gtest.h>

namespace dgf_test {

inline bool have_cuda_device() {
  int n = 0;
  const bool ok = cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
  (void)cudaGetLastError(); // a failed query must not leak into the test
  return ok;
}

} // namespace dgf_test

#define DGF_REQUIRE_GPU()                                                      \
  do {                                                                         \
    if (!dgf_test::have_cuda_device())                                         \
      GTEST_SKIP() << "no CUDA device";                                        \
  } while (0)

// Fails the current test (ASSERT) on a CUDA error.
#define CHECK_CUDA_TEST(call)                                                  \
  do {                                                                         \
    cudaError_t err = (call);                                                  \
    ASSERT_EQ(err, cudaSuccess) << "CUDA error: " << cudaGetErrorString(err);  \
  } while (0)

namespace dgf_test {

// Fixture of the GPU suites: skipped without a CUDA device, device 0, and the
// device synchronised after each test.
class GpuTest : public ::testing::Test {
protected:
  void SetUp() override {
    DGF_REQUIRE_GPU();
    cudaSetDevice(0);
  }

  void TearDown() override { cudaDeviceSynchronize(); }
};

} // namespace dgf_test

#endif // DGF_TESTS_TEST_GPU_HPP
